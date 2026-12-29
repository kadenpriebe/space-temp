"""Make all forecasts for the additional recordings without reading target columns."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import night_time, sweep_time
from .temporal import perturbations as movies
from .temporal.get_tracks import FILES

KEY = ["movie", "acquisition", "condition", "track"]
MODELS = [
    "persistence",
    "two",
    "three",
    "recent",
    "median",
    "shrink",
    "geometry",
    "robust",
    "sparse_robust",
    "nested_top4",
    "trend",
]


def predict(train, observed):
    if "future" in observed or "status" in observed:
        raise ValueError("No outcomes or later follow-up information allowed")
    if observed.duplicated(["movie", "track"]).any():
        raise ValueError("Each forecast needs a unique key")
    fitted = night_time.predictions(train, observed)
    df = observed[KEY + ["start"]].copy()
    df["persistence"] = observed.now
    df["two"] = observed.anchor
    df["three"] = observed[["start", "mid", "now"]].mean(axis=1)
    df["recent"] = observed[["recent1", "recent2", "now"]].mean(axis=1)
    df["median"] = 1.0
    df["shrink"] = (observed.now + 1) / 2
    df["geometry"] = fitted["ordinary_geometry"]
    df["robust"] = fitted["robust_blend"]
    df["sparse_robust"] = fitted["sparse_robust_blend"]
    df["nested_top4"] = fitted["nested_top4"]
    df["trend"] = observed.now + 0.5 * (observed.now - observed.start)
    if not np.isfinite(df[MODELS + ["start"]]).all().all():
        raise ValueError("Forecasts and controls must be available for every row")
    return df.sort_values(["movie", "track"]).reset_index(drop=True)


def read_observed(path):
    """The prefix adapter drops later frames, track lengths and annotations."""
    records = []
    for name in sorted(movies.RECORDINGS):
        doc, rows, audit = movies.load_prefix(path / name)
        if not rows:
            continue
        if audit["dense_n"] != len(rows):
            raise ValueError("Missing values in observed history")
        records.extend(sweep_time.prefix(doc, rows))
    return pd.DataFrame(records)


def forecasts(training, data):
    train = pd.DataFrame(
        [r for name in sorted(FILES) for r in sweep_time.read_tracks(training / name)]
    )
    obs = read_observed(data)
    return predict(train, obs)


def fingerprint(frame):
    """Hash rounded predictions plus their alignment keys. Keep tracks local."""
    records = []
    for name, sub in frame.groupby("movie", sort=True):
        sub = sub.sort_values("track")
        payload = sub[KEY + ["start"] + MODELS].to_csv(
            index=False, float_format="%.6f", lineterminator="\n"
        )
        records.append(
            (name, len(sub), hashlib.sha256(payload.encode("utf-8")).hexdigest())
        )
    return pd.DataFrame(records, columns=["movie", "forecast_n", "sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("data/tracks"))
    parser.add_argument("--data", type=Path, default=Path("data/perturbations"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/frozen"))
    args = parser.parse_args()
    frame = forecasts(args.training, args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    fingerprint(frame).to_csv(args.out / "predictions.csv", index=False)
    print(f"Forecast {len(frame)} positions in {frame.movie.nunique()} movies.")


if __name__ == "__main__":
    main()
