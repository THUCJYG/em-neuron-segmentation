"""Compare two frozen U-Nets under three seed-growth rules, on validation B only."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
from affinity import boundary_counts, f1_score, make_affinities
from data import read_split
from engine import evaluate, load_checkpoint, predict
from metrics import InstanceF1
from postprocess import decode
from utils import setup, write_json

SOURCES = ("gpt_v3_final", "gpt_v4_cosine")
MODES = ("ift", "nearest", "geodesic")


def main():
    setup()
    final = ROOT / "runs/gpt_v4_final"
    if final.exists() and any(final.iterdir()):
        raise ValueError("Select into an empty release directory")
    samples = read_split(ROOT / "data", "val")
    rows = []
    for source in SOURCES:
        model, saved = load_checkpoint(ROOT / "runs" / source / "best.pt")
        model.eval()
        metrics = {mode: InstanceF1() for mode in MODES}
        edges = np.zeros(3, np.int64)
        for s in samples:
            prob = predict(model, s["image"], views=8)
            edges += boundary_counts(prob, *make_affinities(s["labels"]))
            for mode, metric in metrics.items():
                labels = decode(prob, seed_threshold=.5, min_seed_size=32, growth=mode)
                metric.update(s["labels"], labels)
        for mode, metric in metrics.items():
            tp, fp, fn = map(int, edges)
            rows.append(dict(source=source, step=saved["step"], growth=mode, **metric.compute(),
                             affinity_f1=f1_score(tp, fp, fn), boundary_precision=tp/(tp+fp),
                             boundary_recall=tp/(tp+fn)))
        print(source, {m: metrics[m].compute()["F1_75"] for m in MODES}, flush=True)
    with (OUT / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda r:(r["F1_75"], r["F1_50"]))
    model, saved = load_checkpoint(ROOT / "runs" / best["source"] / "best.pt")
    model.inference_views = 8
    decoder = dict(seed_threshold=.5, min_seed_size=32, smooth_sigma=.6, growth=best["growth"])
    verified = evaluate(model, samples, decoder=decoder)
    for key in ("F1_75", "F1_50", "affinity_f1", "TP_75", "TP_50"):
        assert verified[key] == best[key]
    config = dict(saved["config"], decoder=decoder, inference_views=8, source_network=best["source"],
                  analysis_id="GPT-006", network_update=4)
    final.mkdir(parents=True, exist_ok=True)
    torch.save(dict(saved, config=config, validation=verified), final/"best.pt")
    write_json(final/"config.json", config)
    print("PASS: full-precision selection and evaluator agree", best, flush=True)


if __name__ == "__main__":
    main()
