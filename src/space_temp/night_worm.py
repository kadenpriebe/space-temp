"""Freeze cell forecasts for nine independent-study C. elegans reporter movies."""

import argparse
import csv
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REVISION = "adb6f8cb8b8492e7312f3050cea24fbe1c43796c"
SOURCE = f"https://raw.githubusercontent.com/johnmurraylab/LIVEtools-paper/{REVISION}/JIM767_25/"
CUTOFF_S = 9000
STEPS = 4
METHODS = ["persistence", "two", "shrink", "neighbors"]
FIELDS = [
    "movie",
    "date",
    "cell",
    "cutoff",
    "history_s",
    "lead_s",
    "iqr",
    "older",
    *METHODS,
]
# Checksums are for CD, TIME and AuxInfo files in that order.
FILES = {
    "20241009_JIM767_25_L1": (
        "95c3c3e60d4264f0eac41c68951f1cc79d8e9d1b88ffc6f1b464f86ce7abf973",
        "9f0ef62d4f24fbdf1b87c2577960cdb6e4e6657dd720e12959e042843383f0a5",
        "a8bb6c5704729ed3044a83a4296fe6029cdf81285f044846beffeafedc532a08",
    ),
    "20241009_JIM767_25_L5": (
        "808b8bb9cac3925c4220f46de8c13297ffc28d08e6202c38d929a8f29e8510d0",
        "3037313aa3393087b76e15e9927bfe07d5b5b1aa202d6076ab7782503176eb28",
        "064a7de6b737e73a463e0508981e59d02fed9c5362f3b98c8f5791dbb1a0b7d2",
    ),
    "20241010_JIM767_25_L2": (
        "b99fd2fe6b8309414018b5097ab534f5f360369674232e8a53b73850c312e03a",
        "e5bf3e6c2da4c35727524fe7995874bb93db7fb2d914760cb54e6e20032069a6",
        "165eec084f2244584101960994689dbd856eb721fddd24742c288c7396f027a2",
    ),
    "20241010_JIM767_25_L3": (
        "0040f745b84681679394225031c8e04637ac1721f4bb72aa967829cbff469a04",
        "6d5b135a4d793b4ee7b0ac01c54467adc5126c1047072574d9274d28b1be4f45",
        "648df876c37f6f4bd7734ea49918b8883c027c60716cedd610e60b2e8e2b462c",
    ),
    "20241107_JIM767_25_L1": (
        "7cdfeeba140310d6cd35ff65f0895953de090e8482e46b135322fa3dee7d3ea3",
        "f8084b4bd46f5dff25f64919e1568bc51af247c4259ebbb8b14ea2200d1179f8",
        "24ecf4746fa635904a2ec841f1b34be36e71baa92d8b8ccee141e2bc652168f2",
    ),
    "20241107_JIM767_25_L3": (
        "3604e3e13d07c7096528e50715d76e6a4da078d7d673a7cb893eff65a94b0702",
        "9d31a1cce3203f58c0122f94a8fbeb276137d26623a29844d29a8dbf873ff158",
        "44c1639c80b11bd2d458e6430e47b9b32daa5efd465728b251f685683e0f58e8",
    ),
    "20241108_JIM767_25_L4": (
        "a394dc10fe759b35fba666e211b230c5ab921534e347c817957e53d4103cd0ae",
        "4754241e89eb6d8c1f039b8eb08d2c5dd3fa85dd331d04c5e6741b4dd224750a",
        "6fa6f61c8d855e98450da6c09db19263d54c8dd24df5772dbcb6deab1ce36811",
    ),
    "20241108_JIM767_25_L5": (
        "0542a5a24ab873d011f7718e338d0061dc1baf996d43ccfac6c6dadb893547b6",
        "711317c6014316aa9610140196f0243b3de9acb8c4853959e356fc3fffa8218c",
        "c9529da6eec8f3a230f8a83511f7c5fde005568c220ebdd5ec63b45fd46b677e",
    ),
    "20250419_JIM767_pha4GFP_25_L4": (
        "900631769540cc62c379301b5848697738241e44e4edf38cabd33517525741d0",
        "af824b0f8f0aeb6b795f371faf0a18a5c81ac2269adf48071f51fb15919b1044",
        "90a34d11b9355f7b8ce46cc0287b4537d7db6ba313e31f42f161b6594916624b",
    ),
}


def manifest():
    for movie, checks in FILES.items():
        names = (f"CD{movie}.csv", f"TIME{movie}.csv", f"{movie}AuxInfo.csv")
        yield from zip(names, checks, strict=True)


def verify(content, digest, name):
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {name}")


def fetch(folder):
    """Read from the pinned author release. Never replace a modified local file."""
    folder.mkdir(exist_ok=True, parents=True)

    def retrieve(item):
        name, digest = item
        file = folder / name
        if file.exists():
            verify(file.read_bytes(), digest, name)
            return
        with urllib.request.urlopen(SOURCE + name, timeout=100) as response:
            data = response.read(2_000_001)
        verify(data, digest, name)
        with file.open("xb") as stream:
            stream.write(data)

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(retrieve, manifest()))


def timing(path, movie):
    """TIME fields include frame number and elapsed seconds from imaging onset."""
    seconds = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for name, frame, elapsed, _ in csv.reader(stream, delimiter="\t"):
            frame = int(frame)
            if name != movie or frame in seconds:
                raise ValueError("Duplicate or mislabeled timestamp")
            seconds[frame] = int(elapsed)
    if not seconds or np.any(np.diff([seconds[t] for t in sorted(seconds)]) <= 0):
        raise ValueError("Expected strictly increasing timestamps")
    cut = min(seconds, key=lambda k: (abs(seconds[k] - CUTOFF_S), k))
    if not all(k in seconds for k in range(cut - STEPS, cut + STEPS + 1)):
        raise ValueError("Missing timestamps around forecast")
    return (
        cut,
        seconds[cut],
        seconds[cut] - seconds[cut - STEPS],
        seconds[cut + STEPS] - seconds[cut],
    )


def rows(path, first, last):
    """Keep exact lineage names and convert numbers only in the requested window."""
    records = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = int(row["time"])
            if first <= frame <= last:
                records.append(
                    (row["cell"], frame, row["blot"], row["x"], row["y"], row["z"])
                )
    table = pd.DataFrame(records, columns=["cell", "frame", "blot", "x", "y", "z"])
    if (table.cell == "").any() or table.duplicated(["frame", "cell"]).any():
        raise ValueError("Need one row per named cell and frame within an embryo")
    for col in ("blot", "x", "y", "z"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table


def predict(prefix, movie, clock, zscale):
    """Use all current nuclei for context, even ones without a complete history."""
    cut, elapsed, history_s, lead_s = clock
    if not prefix.frame.between(cut - STEPS, cut).all():
        raise ValueError("Expected only frames in the observed window")
    if prefix.duplicated(["frame", "cell"]).any():
        raise ValueError("Duplicate embryo row")
    if not np.isfinite(zscale) or zscale <= 0:
        raise ValueError("Expected a positive z scale")
    # Sort before finding neighbors, so a distance tie follows the cell name.
    now = prefix[prefix.frame == cut].set_index("cell").sort_index()
    finite = now[np.isfinite(now.blot)]
    context = finite[np.isfinite(finite[["x", "y", "z"]]).all(axis=1)]
    if len(context) < 5:
        raise ValueError("Fewer than five valid nuclei")
    lo, mid, hi = np.quantile(finite.blot, [0.25, 0.5, 0.75])
    complete = prefix.groupby("cell").size().eq(STEPS + 1)
    start = prefix[prefix.frame == cut - STEPS].set_index("cell").blot
    eligible = context.index.intersection(complete[complete].index)
    eligible = eligible.intersection(start[np.isfinite(start)].index)
    if eligible.empty:
        raise ValueError("No eligible tracks")
    xyz = context[["x", "y", "z"]].to_numpy() * [1.0, 1.0, zscale]
    pos = context.index.get_indexer(eligible)
    d2 = ((xyz[pos, None, :] - xyz[None, :, :]) ** 2).sum(axis=-1)
    d2[np.arange(len(pos)), pos] = np.inf
    near = np.argsort(d2, axis=1, kind="stable")[:, :4]
    y = context.blot.to_numpy()
    current = y[pos].astype(float)
    older = start.loc[eligible].to_numpy(dtype=float)
    predictions = pd.DataFrame(
        {
            "movie": movie,
            "date": movie[:8],
            "cell": eligible,
            "cutoff": cut,
            "history_s": history_s,
            "lead_s": lead_s,
            "iqr": float(hi - lo),
            "older": older,
            "persistence": current,
            "two": (current + older) / 2,
            "shrink": (current + mid) / 2,
            "neighbors": (current + y[near].mean(axis=1)) / 2,
        }
    )
    audit = {
        "movie": movie,
        "date": movie[:8],
        "cutoff": cut,
        "cutoff_s": elapsed,
        "history_s": history_s,
        "lead_s": lead_s,
        "nuclei": len(now),
        "valid_current": len(context),
        "forecast_n": len(eligible),
        "iqr_positive": hi > lo,
    }
    return predictions[FIELDS], audit


def forecasts(data):
    """Verify the release locally and generate predictions without scoring."""
    for name, digest in manifest():
        verify((data / name).read_bytes(), digest, name)
    all_rows = []
    audit = []
    for movie in sorted(FILES):
        clock = timing(data / f"TIME{movie}.csv", movie)
        with (data / f"{movie}AuxInfo.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            (info,) = list(csv.DictReader(stream))
        if info["name"] != movie:
            raise ValueError(f"Metadata mismatch for {movie}")
        prefix = rows(data / f"CD{movie}.csv", clock[0] - STEPS, clock[0])
        frame, stats = predict(prefix, movie, clock, float(info["zpixres"]))
        all_rows.append(frame)
        audit.append(stats)
    return pd.concat(all_rows, ignore_index=True), pd.DataFrame(audit)


def fingerprint(frame):
    """Bind each embryo, exact name, clock, old signal, scale and every prediction."""
    if frame.duplicated(["movie", "cell"]).any():
        raise ValueError("Forecast keys must be unique")
    records = []
    for name, group in frame.groupby("movie", sort=True):
        payload = group.sort_values("cell")[FIELDS].to_csv(
            index=False, float_format="%.6f", lineterminator="\n"
        )
        records.append(
            (name, len(group), hashlib.sha256(payload.encode("utf-8")).hexdigest())
        )
    return pd.DataFrame(records, columns=["movie", "forecast_n", "sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/worm"))
    parser.add_argument("--out", type=Path, default=Path("runs/night/worm"))
    args = parser.parse_args()
    fetch(args.data)
    frame, audit = forecasts(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    audit.to_csv(args.out / "prefix.csv", index=False)
    fingerprint(frame).to_csv(args.out / "predictions.csv", index=False)
    print(
        f"Froze {len(frame)} cell forecasts over {frame.movie.nunique()} embryos and {frame.date.nunique()} dates."
    )


if __name__ == "__main__":
    main()
