"""Select on B by small-object TP@50, then pooled F1@75 and F1@50."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"baseline"))
from affinity import boundary_counts, f1_score, make_affinities
from data import read_split
from engine import evaluate, load_checkpoint, predict
from metrics import InstanceF1, instance_iou
from postprocess import decode
from utils import setup, write_json

BASE = dict(seed_threshold=.5, min_seed_size=32, smooth_sigma=.6, growth="geodesic")
CONFIGS = dict(v4=BASE, all_1=dict(BASE,min_seed_size=1))
for threshold,minimum in ((.5,1),(.75,1),(.95,1),(.95,4)):
    CONFIGS[f"edge_{threshold}_{minimum}"] = dict(BASE,edge_rescue_threshold=threshold,edge_rescue_min=minimum)


def match_sizes(gt, pred):
    gids,pids,iou = instance_iou(gt,pred)
    gs = np.bincount(gt.ravel())[gids]
    ps = np.bincount(pred[gt>0].ravel())[pids]
    ii,jj = linear_sum_assignment(np.where(iou>=.5,iou,0.),maximize=True)
    ok = iou[ii,jj]>=.5
    matched = {int(gids[i]):(int(pids[j]),float(iou[i,j])) for i,j in zip(ii[ok],jj[ok])}
    small = gids[gs<=64]
    # A predicted tiny instance may match a GT >64; precision uses predicted area.
    small_fp = int((ps<=64).sum()-(ps[jj[ok]]<=64).sum())
    return small,matched,small_fp,int((ps<=64).sum())


def main():
    setup()
    release = ROOT/"runs/gpt_v5_final"
    if release.exists() and any(release.iterdir()):
        raise ValueError("Use a new release folder")
    val = read_split(ROOT/"data","val")
    rows = []
    for source in ("gpt_v4_final","gpt_v5_focus"):
        model,saved = load_checkpoint(ROOT/"runs"/source/"best.pt")
        model.eval()
        for pad in (0,16):
            model.inference_padding=pad
            metrics={k:InstanceF1() for k in CONFIGS}
            size_totals={k:np.zeros(4,np.int64) for k in CONFIGS}
            edges=np.zeros(3,np.int64)
            for s in val:
                gt=s["labels"]
                prob=predict(model,s["image"],views=8)
                edges+=boundary_counts(prob,*make_affinities(gt))
                for k,cfg in CONFIGS.items():
                    pred=decode(prob,**cfg)
                    metrics[k].update(gt,pred)
                    small,matched,fp,n_pred=match_sizes(gt,pred)
                    size_totals[k]+=[sum(g in matched for g in small),len(small),fp,n_pred]
            for k,m in metrics.items():
                tp,n,fp,n_pred=map(int,size_totals[k])
                a,b,c=map(int,edges)
                rows.append(dict(source=source,step=saved["step"],padding=pad,rule=k,small_tp=tp,
                                 small_gt=n,small_recall=tp/n,small_pred_fp=fp,small_pred=n_pred,
                                 affinity_f1=f1_score(a,b,c),boundary_precision=a/(a+b),
                                 boundary_recall=a/(a+c),**m.compute()))
            print(source,pad,[(r["rule"],r["small_tp"],round(r["F1_75"],3)) for r in rows[-len(CONFIGS):]],flush=True)
    assert rows[0]["small_tp"]==0 and rows[0]["F1_75"]==saved_v4_score()
    with (OUT/"ablation.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    best=max(rows,key=lambda r:(r["small_tp"],r["F1_75"],r["F1_50"]))
    model,saved=load_checkpoint(ROOT/"runs"/best["source"]/"best.pt")
    model.inference_views=8
    model.inference_padding=best["padding"]
    decoder=CONFIGS[best["rule"]]
    result=evaluate(model,val,decoder=decoder)
    assert all(result[k]==best[k] for k in ("TP_50","TP_75","F1_75","affinity_f1"))
    config=dict(saved["config"],decoder=decoder,inference_views=8,inference_padding=best["padding"],
                source_network=best["source"],analysis_id="GPT-007",network_update=5)
    release.mkdir(parents=True,exist_ok=True)
    torch.save(dict(saved,config=config,validation=result),release/"best.pt")
    write_json(release/"config.json",config)
    write_json(OUT/"selection.json",dict(source="GPT",analysis_update=7,network_update=5,winner=best))
    print("PASS: official evaluator reproduced the selected recipe",best,flush=True)


def saved_v4_score():
    import json
    return json.loads((ROOT/"runs/gpt_v4_final/val/metrics.json").read_text())["F1_75"]


if __name__=="__main__":
    main()
