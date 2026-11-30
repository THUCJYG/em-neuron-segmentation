"""Check v3/v4 object matches and original validation cases using saved instance PNGs."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "GPT-003"))
from compare_v2 import ROOT, diagnostic_counts, load_png, read, revisit
from engine import load_checkpoint
from utils import write_json
from visualize import curves

RUNS = {"v3": "gpt_v3_final", "v4": "gpt_v4_final"}


def main():
    near = {}
    strict = {}
    totals = {}
    checkpoints = {}
    paired = {}
    for version, run in RUNS.items():
        folder = ROOT / "runs" / run
        model, saved = load_checkpoint(folder / "best.pt")
        checkpoints[version] = dict(path=f"runs/{run}/best.pt", step=saved["step"],
                                    parameters=sum(p.numel() for p in model.parameters()),
                                    sha256=hashlib.sha256((folder/"best.pt").read_bytes()).hexdigest())
        metrics = read(folder / "val/metrics.json")
        assert metrics["split"] == "val" and len(metrics["per_image"]) == 24
        assert metrics["per_image"] == saved["validation"]["per_image"]
        near[version], strict[version], totals[version] = {}, set(), Counter()
        for r in metrics["per_image"]:
            stem = r["image"]
            gt = load_png(ROOT / "data/val/labels" / (stem+".png"))
            pred = load_png(folder / "val/predictions" / (stem+"_instances.png"))
            counts, gids, pids, iou = diagnostic_counts(gt,pred)
            for t in (.5,.75):
                ii,jj = linear_sum_assignment(np.where(iou >= t,iou,0),maximize=True)
                passed = iou[ii,jj] >= t
                assert passed.sum() == r[f"TP_{int(100*t)}"]
                if t == .75:
                    strict[version].update((stem,int(gids[i])) for i in ii[passed])
                else:
                    sizes = np.bincount(gt.ravel())
                    counts["small_tp50"] = int((sizes[gids[ii[passed]]] <= 64).sum())
                    for i,j in zip(ii[passed],jj[passed]):
                        if iou[i,j] < .75:
                            obj = gt == gids[i]
                            part = (pred == pids[j]) & (gt > 0)
                            overlap = (obj & part).sum()
                            near[version][stem,int(gids[i])] = (iou[i,j], overlap/part.sum(), overlap/obj.sum())
            totals[version].update(counts)
            row = paired.setdefault(stem,dict(image=stem))
            row.update({version+"_"+k:v for k,v in {**counts,"F1_75":r["F1_75"],"F1_50":r["F1_50"]}.items()})
    for row in paired.values():
        row["delta_F1_75"] = row["v4_F1_75"] - row["v3_F1_75"]
    with (OUT/"per_image.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(paired.values()))))
        w.writeheader()
        w.writerows(sorted(paired.values(),key=lambda r:r["delta_F1_75"]))
    cases = {k:revisit(k,c,RUNS,OUT) for k,c in read(OUT.parent/"GPT-001/cases.json")["cases"].items()}
    old = near["v3"]
    evidence=dict(count=len(old), median_iou_purity_coverage=np.median(list(old.values()),axis=0).tolist(),
                  reached_75=len(old.keys() & strict["v4"]), previously_strict_lost=len(strict["v3"]-strict["v4"]),
                  newly_strict=len(strict["v4"]-strict["v3"]))
    result=dict(source="GPT",analysis_update=6,network_update=4,checkpoints=checkpoints,counts=totals,
                v3_near_matches=evidence,cases=cases,improved=sum(r["delta_F1_75"]>0 for r in paired.values()))
    curves(ROOT/"runs/gpt_v4_cosine/history.json",OUT/"learning_curves.png")
    write_json(OUT/"comparison.json",result)
    print("PASS: reloaded weights, 24 validation images, exact Hungarian match counts and fixed cases")


if __name__ == "__main__":
    main()
