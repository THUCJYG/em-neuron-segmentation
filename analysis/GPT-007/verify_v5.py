"""Audit the same 45 small GT instances and the two historical regression cases."""
import csv
import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"GPT-003"))
from compare_v2 import ROOT, diagnostic_counts, load_png, read, revisit
from select_v5 import match_sizes
from utils import write_json
from visualize import curves

RUNS={"v4":"gpt_v4_final","v5":"gpt_v5_final"}


def show_examples(rows):
    fig,axes=plt.subplots(len(rows),3,figsize=(8,2.55*len(rows)),squeeze=False,layout="constrained")
    for axs,r in zip(axes,rows):
        stem,gid=r["image"],r["gt_id"]
        gt=load_png(ROOT/"data/val/labels"/(stem+".png"))
        image=load_png(ROOT/"data/val/images"/(stem+".png"))
        y,x=np.where(gt==gid)
        h,w=gt.shape
        cy,cx=int(np.median(y)),int(np.median(x))
        y0,x0=np.clip(cy-16,0,h-32),np.clip(cx-16,0,w-32)
        roi=np.s_[y0:y0+32,x0:x0+32]
        for ax in axs:
            ax.imshow(image[roi],cmap="gray",interpolation="nearest")
            ax.contour((gt[roi]==gid).astype(float),levels=[.5],colors="yellow",linewidths=1)
            ax.axis("off")
        axs[0].set_title(f"{stem}\nGT {gid}, {r['area']} px",fontsize=9)
        for ax,v in zip(axs[1:],RUNS):
            pred=load_png(ROOT/"runs"/RUNS[v]/"val/predictions"/(stem+"_instances.png"))
            mask=pred[roi]==r[v+"_best_pred"]
            ax.imshow(np.dstack((np.zeros(mask.shape),mask,mask,.36*mask)),interpolation="nearest")
            ax.set_title(f"{v} | best IoU {r[v+'_best_iou']:.3f}",fontsize=10)
    fig.suptitle("Small GT (yellow); highest-IoU prediction (cyan)")
    fig.savefig(OUT/"small_examples.png",dpi=170)
    plt.close(fig)


def main():
    rows={}
    diagnostics={}
    per_image={}
    for v,run in RUNS.items():
        folder=ROOT/"runs"/run
        official=read(folder/"val/metrics.json")
        assert official["split"]=="val" and official["images"]==24
        total_fp=tiny_pred=split=merge=0
        for r in official["per_image"]:
            stem=r["image"]
            gt=load_png(ROOT/"data/val/labels"/(stem+".png"))
            pred=load_png(folder/"val/predictions"/(stem+"_instances.png"))
            small,matched,fp,n=match_sizes(gt,pred)
            assert len(matched)==r["TP_50"]
            total_fp+=fp
            tiny_pred+=n
            counts,gs,ps,q=diagnostic_counts(gt,pred)
            split+=counts["split"]
            merge+=counts["merge"]
            per_image.setdefault(stem,{"image":stem}).update({
                v+"_small_tp":sum(g in matched for g in small),v+"_small_fp":fp,
                v+"_F1_50":r["F1_50"],v+"_F1_75":r["F1_75"]})
            for g in small:
                yy,xx=np.where(gt==g)
                border=bool(np.any((yy==0)|(yy==gt.shape[0]-1)|(xx==0)|(xx==gt.shape[1]-1)))
                row=rows.setdefault((stem,int(g)),dict(image=stem,gt_id=int(g),area=len(yy),border=border,
                                                       center_y=int(np.median(yy)),center_x=int(np.median(xx))))
                scores=q[gs==g][0]
                best=int(scores.argmax())
                row.update({v+"_best_iou":float(scores[best]),v+"_best_pred":int(ps[best]),
                            v+"_matched":int(g in matched),v+"_matched_iou":matched.get(g,(0,0.))[1]})
        diagnostics[v]=dict(small_fp=total_fp,small_pred=tiny_pred,split_candidates=split,merge_candidates=merge)
    data=list(rows.values())
    assert len(data)==45
    for name,records in (("small_objects",data),("per_image",list(per_image.values()))):
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    hit=[r for r in data if r["v5_matched"]]
    missed=[r for r in data if not r["v5_matched"]]
    for key,v in RUNS.items():
        diagnostics[key]["small_tp"]=sum(r[key+"_matched"] for r in data)
        diagnostics[key]["border_tp"]=sum(r[key+"_matched"] for r in data if r["border"])
    selected=read(OUT/"selection.json")["winner"]
    assert diagnostics["v5"]["small_tp"]==selected["small_tp"] and diagnostics["v5"]["small_fp"]==selected["small_pred_fp"]
    m=read(ROOT/"runs/gpt_v5_final/val/metrics.json")
    assert all(m[k]==selected[k] for k in ("affinity_f1","F1_50","F1_75","TP_50","TP_75"))
    ordered=sorted(hit,key=lambda r:r["area"])
    examples=[ordered[0],ordered[len(hit)//2],ordered[-1]] if hit else []
    if missed:
        examples.append(max(missed,key=lambda r:r["area"]))
    show_examples(examples)
    cases={k:revisit(k,c,RUNS,OUT) for k,c in read(OUT.parent/"GPT-001/cases.json")["cases"].items()}
    curves(ROOT/"runs/gpt_v5_focus/history.json",OUT/"learning_curves.png")
    hashes={name:hashlib.sha256((ROOT/"runs"/name/"best.pt").read_bytes()).hexdigest() for name in (*RUNS.values(),"gpt_v5_focus")}
    write_json(OUT/"comparison.json",dict(source="GPT",analysis_update=7,network_update=5,
               counts=diagnostics,cases=cases,hashes=hashes,border=sum(r["border"] for r in data),
               recovered_images=len({r["image"] for r in hit})))
    print("PASS: independent release evaluation, 24 images, 45 GT identities and exact Hungarian counts")


if __name__=="__main__":
    main()
