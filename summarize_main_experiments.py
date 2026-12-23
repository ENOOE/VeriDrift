"""Report equal-weight means over the last five rounds of each attack run."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

DATASETS = {
    "Cora": ("cora",),
    "PubMed": ("pubmed",),
    "CiteSeer": ("citeseer",),
    "Coauthor CS": ("coauthorcs", "cs"),
    "Coauthor-Ph": ("coauthorphysics", "coauthorph", "physics"),
    "Amz-Photo": ("amazonphoto", "amzphoto", "photo"),
}
PARTITIONS = ("iid", "louvain")
SEEDS = tuple(range(42, 52))
METRICS = {"acc": "test_accuracy", "asr": "asr", "transfer_asr": "transfer_asr"}


def display_name(name):
    key = str(name).lower().replace("_", "").replace("-", "").replace(" ", "")
    return next((label for label, names in DATASETS.items() if key in names), str(name))


def summarize_run(run_dir: Path, dataset: str, partition: str, seed: int) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    end = int(cfg["training"]["global_rounds"])
    if end < 5:
        raise ValueError("At least five rounds are required")
    expected = range(end - 4, end + 1)
    window = {}
    with (run_dir / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            r = int(row["round"])
            if r > end:
                raise ValueError(f"Round {r} exceeds configured budget {end}")
            if r in expected:
                if r in window:
                    raise ValueError(f"Duplicate round {r}")
                window[r] = row
    result = dict(partition=partition, dataset=dataset, seed=seed, run=run_dir.name,
                  first_round=end - 4, last_round=end)
    for label, column in METRICS.items():
        values, invalid = [], []
        for r in expected:
            try:
                value = float(window[r][column])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError
                values.append(value)
            except (KeyError, TypeError, ValueError):
                invalid.append(r)
        if invalid:
            raise ValueError(f"Missing or invalid {column} at rounds {invalid}")
        result[f"last5_mean_{label}"] = statistics.mean(values)
    return result


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--attack", help="Filter by exact attack.name when outputs contain multiple attacks")
    args = parser.parse_args()
    if args.rounds < 5 or not args.outputs_dir.is_dir():
        parser.error("Provide an existing outputs directory and at least five rounds")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Directory names start with a timestamp. Never compare metric values across runs.
    runs, attacks = {}, set()
    for path in sorted(args.outputs_dir.glob("*/config.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if int(cfg["training"]["global_rounds"]) != args.rounds:
            continue
        attack = cfg.get("attack", {})
        name = str(attack.get("name", ""))
        if not attack.get("enabled", True) or (args.attack and args.attack != name):
            continue
        p = str(cfg["federated"]["partition"]).lower()
        d = display_name(cfg["dataset"]["name"])
        s = int(cfg["seed"])
        if p in PARTITIONS and d in DATASETS and s in SEEDS:
            attacks.add(name)
            runs[p, d, s] = path.parent
    if len(attacks) > 1:
        parser.error(f"Multiple attacks found: {sorted(attacks)}. Use --attack.")
    rows, missing = [], []
    for p in PARTITIONS:
        table = ["| seed | " + " | ".join(DATASETS) + " |",
                 "|" + " --- |" * (len(DATASETS) + 1)]
        cells = {}
        for d in DATASETS:
            for s in SEEDS:
                run = runs.get((p, d, s))
                try:
                    if run is None:
                        raise ValueError("No matching run")
                    row = summarize_run(run, d, p, s)
                except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
                    missing.append(dict(partition=p, dataset=d, seed=s,
                                        run=run.name if run else "", reason=str(exc)))
                    continue
                rows.append(row)
                cells[s, d] = ", ".join(
                    f"{m} {row['last5_mean_' + m]:.4f}" for m in METRICS)
        for s in SEEDS:
            table.append(f"| {s} | " + " | ".join(cells.get((s, d), "—") for d in DATASETS) + " |")
        (out / f"main_experiment_{p}_table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    keys = ["partition", "dataset", "seed", "run"]
    write_csv(out / "main_experiment_summary_long.csv",
              keys + ["first_round", "last_round"] + ["last5_mean_" + m for m in METRICS], rows)
    write_csv(out / "main_experiment_missing.csv", keys + ["reason"], missing)
    print(f"{len(rows)} valid runs, {len(missing)} missing or invalid. See {out}/main_experiment_missing.csv")
    if not rows:
        raise SystemExit("No valid five-round windows found.")


if __name__ == "__main__":
    main()
