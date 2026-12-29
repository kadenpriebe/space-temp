"""Rebuild the original development decisions from published aggregate tables."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path

REFERENCE = {
    "overall": Decimal("0.70607289"),
    "A+B": Decimal("0.69675092"),
    "D": Decimal("0.73878662"),
}
LIMITS = {**REFERENCE, "overall": REFERENCE["overall"] + Decimal("0.015")}
COHORT = {"t20201111xy07": 18, "t20201203xy30": 17, "t20201203xy37": 21}
MAX_ERROR = {"movie": Decimal("0.14148"), "date": Decimal("0.15135")}
MARGIN = Decimal("0.010")
COVERAGE = {"scattered": Decimal("0.72811110"), "region": Decimal("0.72429912")}
MASKS = tuple(COVERAGE)
# A summary and its components are rounded separately to eight places.
ROUNDING = Decimal("0.00000001")


def read(root, study, table="summary"):
    with (root / study / f"{table}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matching(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def value(rows, column, **keys):
    selected = matching(rows, **keys)
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one entry for {keys}, found {len(selected)}"
        )
    try:
        result = Decimal(selected[0][column])
    except InvalidOperation as exc:
        raise ValueError(f"Invalid {column} at {keys}") from exc
    if not result.is_finite():
        raise ValueError(f"Nonfinite {column} at {keys}")
    return result


def reconcile(study, summary, detail):
    if abs(summary - detail) > ROUNDING:
        raise ValueError(f"Inconsistent scores for {study}: {summary} vs {detail}")


def protein(study, method, data):
    passed = data["overall"] >= LIMITS["overall"] and all(
        data[d] > LIMITS[d] for d in ("A+B", "D")
    )
    return {"study": study, "method": method, **data, "passed": passed}


def map_scores(root, study, method):
    rows = read(root, study)
    if study == "rna":
        keys = (
            {"inputs": "original", "rule": "ensemble"}
            if method == "original"
            else {"inputs": "rna22", "rule": method}
        )
        donors = read(root, study, "donors")
        return {
            "overall": value(rows, "rho", **keys),
            **{d: value(donors, "rho", held_out=d, **keys) for d in ("A+B", "D")},
        }
    if study in ("graph", "range"):
        donors = read(root, study, "medians")
        return {
            "overall": value(rows, "rho", method=method),
            **{d: value(donors, "rho", held=d, method=method) for d in ("A+B", "D")},
        }
    return {key: value(rows, key, method=method) for key in LIMITS}


def maps(root):
    for study, method in [
        ("rna", "selected"),
        ("balance", "pair"),
        ("align", "aligned"),
        ("stack", "combined"),
        ("roles", "roles"),
        ("graph", "graph"),
        ("range", "graph"),
        ("consensus", "consensus"),
    ]:
        if map_scores(root, study, "original") != REFERENCE:
            raise ValueError(f"Original map changed for {study}")
        yield protein(study, method, map_scores(root, study, method))


def brightness(study, method, scores):
    return {
        "study": study,
        "method": method,
        **scores,
        "passed": all(scores[k] <= limit for k, limit in MAX_ERROR.items()),
    }


def movie_mean(study, folds, method, split):
    """Verify the original cohort and average movies equally under both exclusions."""
    if study == "sequence":
        rows = matching(folds, split=split, series="original", mode=method)
        count = "n"
    elif study == "time":
        rows = matching(folds, holdout=split, model=method)
        count = "test_n"
    else:
        rows = matching(folds, split=split, condition="original", model=method)
        count = "retained"
    if len(rows) != len(COHORT):
        raise ValueError(f"Wrong number of movies for {study} {split}")
    errors = []
    for movie, n in COHORT.items():
        allowed = [
            size
            for name, size in COHORT.items()
            if name != movie and (split == "movie" or name[:9] != movie[:9])
        ]
        keys = {"movie": movie, count: n}
        if study == "sequence":
            keys.update(
                train_movies=len(allowed),
                held=movie if split == "movie" else movie[1:9],
            )
        else:
            keys.update(train_n=sum(allowed))
        errors.append(value(rows, "mae", **keys))
    if min(errors) < 0:
        raise ValueError(f"Negative error for {study}")
    return sum(errors) / len(errors)


def movies(root):
    for study, method in [
        ("time", "robust_blend"),
        ("sequence", "sequence"),
        ("reliability", "reliable_geometry"),
        ("curvature", "curved"),
        ("relative", "relative"),
        ("adapt", "practice"),
        ("contrast", "contrast"),
        ("robust", "robust"),
        ("scale", "proportional"),
        ("support", "local_weight"),
    ]:
        table = read(root, study)
        folds = read(root, study, "folds")
        scores = {}
        for fold in MAX_ERROR:
            if study == "sequence":
                keys = {"split": fold, "series": "original", "mode": method}
            elif study == "time":
                keys = {"holdout": fold, "model": method}
            else:
                keys = {"evaluation": fold, "weight": "movie", "model": method}
                if (
                    value(table, "movies", **keys) != 3
                    or value(table, "retained", **keys) != 56
                ):
                    raise ValueError(f"Wrong cohort for {study}")
            scores[fold] = value(table, "mae", **keys)
            reconcile(study, scores[fold], movie_mean(study, folds, method, fold))
        yield brightness(study, method, scores)


def gains(table, policy, model, original):
    """No averaging across mask types or swapping predictors after scoring."""
    margins = {}
    for phase in ("original", "fresh"):
        for mask in MASKS:
            key = {"phase": phase, "mask": mask, "sites": 15}
            score = value(table, "rho", policy=policy, model=model, **key)
            for label, baseline in [("same", model), ("reference", original)]:
                margins[f"{phase}_{mask}_{label}"] = score - value(
                    table, "rho", policy="coverage", model=baseline, **key
                )
    return margins


def paired_gain(study, paired, phase, mask, baseline):
    fresh = 128 if study == "pairplan" else 256
    n = 32 if phase == "original" else fresh
    if study in ("policy", "learn"):
        keys = {"against_policy": "coverage", "against_model": baseline}
        if study == "policy":
            keys.update(sites=15, pairs=n)
        else:
            keys.update(masks=n)
    else:
        keys = {
            "policy": "feedback",
            "against": "coverage",
            "model": baseline,
            "masks": n,
        }
    return value(paired, "gain", phase=phase, mask=mask, **keys)


def verified_gains(root, study, policy, model, original):
    table = read(root, study)
    donors = read(root, study, "donors")
    paired = read(root, study, "paired")
    for row in matching(table, sites=15):
        keys = {k: row[k] for k in ("phase", "mask", "sites", "policy", "model")}
        group = matching(donors, **keys)
        if len(group) != 2:
            raise ValueError(f"Wrong donor count for {study}")
        mean = sum(value(group, "rho", donor=d) for d in ("A+B", "D")) / 2
        reconcile(study, value(table, "rho", **keys), mean)

    margins = gains(table, policy, model, original)
    for mask, reference in COVERAGE.items():
        old = value(
            table,
            "rho",
            phase="original",
            mask=mask,
            sites=15,
            policy="coverage",
            model=original,
        )
        if old != reference:
            raise ValueError(f"Original coverage changed for {study}")
        for phase in ("original", "fresh"):
            # Use the published paired gain, rounded once after differencing.
            for label, baseline in [("same", model), ("reference", original)]:
                key = f"{phase}_{mask}_{label}"
                gain = paired_gain(study, paired, phase, mask, baseline)
                reconcile(study, margins[key], gain)
                margins[key] = gain
    return margins


def feedback(root):
    for study, policy, model, original in [
        ("policy", "feedback", "mixture", "profiles"),
        ("learn", "learned", "mixed", "original"),
        ("boundary", "feedback", "mixed", "original"),
        ("pairplan", "feedback", "mixed", "original"),
    ]:
        delta = verified_gains(root, study, policy, model, original)
        passed = all(
            v >= MARGIN if k.startswith("original_") else v > 0
            for k, v in delta.items()
        )
        yield {"study": study, "method": policy, **delta, "passed": passed}


def scorecard(root):
    return {
        "protein": list(maps(root)),
        "forecast": list(movies(root)),
        "feedback": list(feedback(root)),
    }


def write(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            output.writeheader()
            output.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/night"))
    p.add_argument("--out", type=Path, help="Optional destination for the three tables")
    args = p.parse_args()
    tables = scorecard(args.root)
    for name, rows in tables.items():
        successes = [r["study"] for r in rows if r["passed"]]
        print(f"{name}   {len(successes)}/{len(rows)} passed", *successes)
    print(
        sum(any(r["passed"] for r in rows) for rows in tables.values()),
        "of 3 development goals passed",
    )
    if args.out:
        write(args.out, tables)


if __name__ == "__main__":
    main()
