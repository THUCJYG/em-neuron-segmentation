"""Final, once-only evaluation on split C for the frozen checkpoints.

The course protocol (task book 3.3) allows exactly one test-set evaluation per
method, after the method is frozen. This script enforces that: it refuses to run
when the target directory already contains a result.

It reproduces baseline/evaluate.py field for field, so a metrics.json written
here is indistinguishable from one written by the sanctioned entry point.

    python analysis/GPT-005/final_test.py \
        --checkpoint baseline:runs/baseline_repro/best.pt \
        --checkpoint release:runs/repro_v3_final/best.pt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
from data import PROJECT, read_split  # noqa: E402
from engine import evaluate, load_checkpoint  # noqa: E402
from utils import environment, setup, write_json  # noqa: E402

KEYS = ("affinity_f1", "boundary_precision", "boundary_recall",
        "F1_50", "precision_50", "recall_50", "F1_75", "precision_75", "recall_75",
        "TP_50", "TP_75", "gt_instances", "predicted_instances")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True, metavar="LABEL:PATH")
    ap.add_argument("--data", type=Path, default=PROJECT / "data")
    ap.add_argument("--out-root", type=Path, default=ROOT / "runs")
    args = ap.parse_args()

    targets = []
    for spec in args.checkpoint:
        label, _, path = spec.partition(":")
        if not path:
            raise SystemExit(f"--checkpoint needs LABEL:PATH, got {spec!r}")
        targets.append((label, Path(path)))

    # Refuse to run twice: the whole point is a single frozen measurement.
    for label, _ in targets:
        folder = args.out_root / f"final_test_{label}"
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit(f"split C was already evaluated for {label!r} in {folder}; "
                             "the protocol allows exactly one test evaluation")

    setup(2026, 4)
    samples = read_split(args.data, "test")
    print(f"split C: {len(samples)} images (evaluated once, after freezing)", flush=True)

    results = {}
    for label, path in targets:
        if not path.exists():
            raise SystemExit(f"missing checkpoint {path}")
        model, checkpoint = load_checkpoint(path)
        decoder = checkpoint["config"]["decoder"]
        folder = args.out_root / f"final_test_{label}"
        folder.mkdir(parents=True, exist_ok=True)
        result = evaluate(model, samples, "cpu", decoder, folder)
        result.update(split="test", checkpoint=str(path),
                      inference_views=getattr(model, "inference_views", 1),
                      checkpoint_step=checkpoint["step"], environment=environment())
        write_json(folder / "metrics.json", result)
        results[label] = dict(
            checkpoint=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            weights_sha256=sha256(path), checkpoint_step=checkpoint["step"],
            parameters=sum(p.numel() for p in model.parameters()),
            inference_views=getattr(model, "inference_views", 1), decoder=decoder,
            seconds=result["evaluation_seconds"],
            **{k: result[k] for k in KEYS})
        print(f"  {label}: F1@75={result['F1_75']:.4f} F1@50={result['F1_50']:.4f} "
              f"affinity_f1={result['affinity_f1']:.4f}", flush=True)

    if len(results) == 2:
        first, second = results.values()
        results["delta"] = {k: (second[k] - first[k]) for k in
                            ("affinity_f1", "F1_50", "F1_75")}
    write_json(OUT / "test_results.json", results)

    header = f"{'metric':22}" + "".join(f"{label:>12}" for label in results if label != "delta")
    lines = [header, "-" * len(header)]
    for key in ("affinity_f1", "precision_50", "recall_50", "F1_50",
                "precision_75", "recall_75", "F1_75",
                "gt_instances", "predicted_instances"):
        row = f"{key:22}"
        for label, res in results.items():
            if label == "delta":
                continue
            value = res[key]
            row += f"{value:>12.4f}" if isinstance(value, float) else f"{value:>12}"
        lines.append(row)
    print("\n".join(lines), flush=True)
    print(f"\nPASS: split C evaluated once for {len(targets)} frozen checkpoint(s)")


if __name__ == "__main__":
    main()
