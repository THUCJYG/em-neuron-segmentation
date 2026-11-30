"""Independent re-run of the GPT-004 release selection on validation split B.

Rationale for this record (GPT-005): the GPT-004 scripts hard-code the run
directory names (`runs/gpt_v2_long`, `runs/gpt_v3_wide`), so the release
selection cannot be repeated on freshly trained weights without either
overwriting archived runs or editing the teammate's scripts. This version takes
the run names and the output directory as arguments and repeats exactly the
same grid, tie-breaking order and frozen-checkpoint protocol.

Selection happens ONLY on B. Split C is never read here.

    python analysis/GPT-005/select_release.py \
        --network 8ch:runs/repro_v2_long --network 16ch:runs/repro_v3_wide \
        --out runs/repro_v3_selected
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
from affinity import boundary_counts, f1_score, make_affinities
from data import read_split
from engine import evaluate, load_checkpoint, predict
from metrics import InstanceF1
from postprocess import DEFAULT_DECODER, decode, merge_regions
from utils import setup, write_json

# Identical to GPT-004: order resolves exact ties toward default settings.
SETTINGS = tuple(itertools.product((.35, .20, .50), (16, 8, 32)))


def pool(groups):
    pooled = InstanceF1()
    for metric in groups:
        pooled.total_gt += metric.total_gt
        pooled.total_predictions += metric.total_predictions
        for t in pooled.thresholds:
            pooled.tp[t] += metric.tp[t]
    return pooled.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", action="append", required=True,
                    metavar="LABEL:RUN_DIR",
                    help="Candidate network, e.g. 8ch:runs/repro_v2_long")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory (must be new)")
    ap.add_argument("--views", type=int, nargs="+", default=[1, 8])
    args = ap.parse_args()

    networks = []
    for spec in args.network:
        label, _, run = spec.partition(":")
        if not run:
            raise SystemExit(f"--network needs LABEL:RUN_DIR, got {spec!r}")
        networks.append((label, ROOT / run))

    final = args.out if args.out.is_absolute() else ROOT / args.out
    if final.exists() and any(final.iterdir()):
        raise SystemExit(f"Use a fresh output directory; {final} is not empty")

    setup()
    validation = read_split(ROOT / "data", "val")
    print(f"selection on {len(validation)} validation images; split C is not touched", flush=True)

    records, by_slice = [], []
    for label, folder in networks:
        for views in args.views:
            model, saved = load_checkpoint(folder / "best.pt")
            model.eval()
            metrics = {}
            tp = fp = fn = 0
            for sample in validation:
                section = sample["name"].split("_")[1]
                prob = predict(model, sample["image"], views=views)
                target, valid = make_affinities(sample["labels"])
                a, b, c = boundary_counts(prob, target, valid)
                tp, fp, fn = tp + a, fp + b, fn + c
                for threshold, size in SETTINGS:
                    pred = decode(prob, seed_threshold=threshold, min_seed_size=size,
                                  smooth_sigma=DEFAULT_DECODER["smooth_sigma"])
                    choices = (None, .55, .75) if threshold <= .35 and size <= 16 else (None,)
                    for merge in choices:
                        labels = pred if merge is None else merge_regions(pred, prob, merge)
                        key = (threshold, size, merge)
                        metrics.setdefault(key, {}).setdefault(section, InstanceF1())
                        metrics[key][section].update(sample["labels"], labels)
            for (threshold, size, merge), groups in metrics.items():
                scores = pool(groups.values())
                by_slice.append(groups)
                if views == 1 and (threshold, size, merge) == (.35, 16, None):
                    assert scores["F1_75"] == saved["validation"]["F1_75"], "checkpoint self-check"
                records.append(dict(network=label, step=saved["step"], views=views,
                                    seed_threshold=threshold, min_seed_size=size,
                                    merge_affinity=merge, affinity_f1=f1_score(tp, fp, fn), **scores))
            print(f"  evaluated {label} at {views} view(s)", flush=True)

    fieldnames = list(records[0])
    with (OUT / "validation_grid_repro.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    winner = max(records, key=lambda r: (r["F1_75"], r["F1_50"]))

    # Leave-one-slice-out sensitivity: re-pick the config without each z slice.
    folds, heldout = [], []
    for section in sorted(by_slice[0]):
        others = [pool(m for z, m in groups.items() if z != section) for groups in by_slice]
        index = max(range(len(records)), key=lambda i: (others[i]["F1_75"], others[i]["F1_50"]))
        heldout.append(by_slice[index][section])
        folds.append(dict(section=section,
                          settings={k: records[index][k] for k in
                                    ("network", "views", "seed_threshold",
                                     "min_seed_size", "merge_affinity")},
                          heldout=heldout[-1].compute(), single_view=by_slice[0][section].compute()))
    write_json(OUT / "slice_check_repro.json",
               dict(folds=folds, pooled=pool(heldout), single_view=pool(by_slice[0].values())))

    decoder = dict(DEFAULT_DECODER, seed_threshold=winner["seed_threshold"],
                   min_seed_size=winner["min_seed_size"])
    if winner["merge_affinity"] is not None:
        decoder["merge_affinity"] = winner["merge_affinity"]

    source = next(folder for label, folder in networks if label == winner["network"])
    model, checkpoint = load_checkpoint(source / "best.pt")
    model.inference_views = winner["views"]
    verified = evaluate(model, validation, decoder=decoder)
    for key in ("F1_75", "F1_50", "affinity_f1", "TP_75", "TP_50"):
        assert verified[key] == winner[key], key

    config = dict(checkpoint["config"], decoder=decoder, inference_views=winner["views"],
                  source_network=winner["network"], analysis_id="GPT-005")
    final.mkdir(parents=True, exist_ok=True)
    torch.save(dict(checkpoint, config=config, validation=verified), final / "best.pt")
    write_json(final / "config.json", config)
    write_json(OUT / "selection_repro.json",
               dict(criterion=["F1_75", "F1_50"], winner=winner,
                    candidates=[f"{label} @ {v} view(s)" for label, _ in networks for v in args.views]))
    print(f"PASS: grid winner reproduced by the standard evaluator -> {final.relative_to(ROOT)}")
    print(f"      F1@75={winner['F1_75']:.4f}  F1@50={winner['F1_50']:.4f}  "
          f"network={winner['network']}  views={winner['views']}")


if __name__ == "__main__":
    main()
