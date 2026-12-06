"""Measure chooser continuation on saved boundary cases and disjoint validation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"floor_replay")]

import readout_floor90 as FR
from runtime91 import Runtime,atomic_json,digest
from night_chart import chooser


CASES={"W1":{"Q-massless-high":"peak","photon-soft":"end"},
       "S1":{"Q-noncomove-high":"peak","xs-low":"end","photon-soft":"end"}}


def replay(model,record,batch,enc,path,mb,name,seed,target):
    from t5_gradient91 import score_with_parameters

    x=path(target)
    low=score_with_parameters(model,batch,enc,x,mb,name,seed)
    undo=chooser.install(model,record)
    try:
        high=score_with_parameters(model,batch,enc,x,mb,name,seed)
    finally:
        undo()
    return {"base":low,"continued":high}


def boundaries(store,record,out,receipt):
    import t5_sweep91 as T
    for arm,cases in CASES.items():
        folder=store/arm
        manifest=json.loads((folder/"summary.json").read_text())
        conf=json.loads((folder/"run.json").read_text())["config"]
        if arm in receipt.get("boundaries",{}) and set(receipt["boundaries"][arm])==set(cases):
            continue
        _,mdl=T.paired_models(Path(conf["checkpoint"]),False)
        table=T.C91.FS.ShardStream._load(type("Stream",(),dict(dev=T.C91.dev,props=None))(),manifest["shard"])
        by_chunk=defaultdict(set)
        for name in cases:
            if name not in receipt.get("boundaries",{}).get(arm,{}):
                by_chunk[manifest["paths"][name]["shard_row"]//conf["chunk"]].add(name)
        for chunk,names in by_chunk.items():
            cnt=conf["chunk"]
            idx=torch.arange(chunk*cnt,min(len(table),(chunk+1)*cnt))
            rows=T.C91.bld65.with_parse(table.gather(idx),chunk+1)
            rows,_=T.bld63.reorder_rows(rows)
            m=int(rows["slot_mask"].sum(1).max())
            bt,enc,m=T.C91.FS.enc_inputs_mb(T.C91.m_ctx,T.C91.table,rows,m)
            geo=T.C91.GF.geometry(bt,m,T.C91.RULE,switch=T.C91.SWITCH)
            for name,b,path,seed in T.paths_for_rows(bt,geo,names):
                if name not in names or name in receipt.get("boundaries",{}).get(arm,{}):
                    continue
                src=manifest["paths"][name]
                if int(idx[b])!=src["shard_row"] or any(src[k]!=v for k,v in seed.items()):
                    continue
                points=json.loads((folder/f"{name}.json").read_text())["points"]
                extreme=points[-1] if cases[name]=="end" else max(points,key=lambda item:item["gradient_norm"])
                quiet=min(points,key=lambda item:abs(math.log(item["target"],10)+2))
                batch=T.batch_row(bt,b,len(idx))
                encoded=tuple(v[b:b+1] for v in enc)
                items={}
                for stage,pt in (("extreme",extreme),("quiet",quiet)):
                    value=replay(mdl,record,batch,encoded,path,m,name,seed,pt["target"])
                    if abs(value["base"]["log_density"]-pt["log_density"])>1e-8:
                        raise ValueError(f"Cannot reproduce registered {arm}/{name}/{stage} score")
                    items[stage]=dict(target=pt["target"],**value)
                receipt.setdefault("boundaries",{}).setdefault(arm,{})[name]=items
                atomic_json(out,receipt)
                v=items["extreme"]
                print(arm,name,"grad",v["base"]["gradient_norm"],"->",v["continued"]["gradient_norm"],
                      "logp change",v["continued"]["log_density"]-v["base"]["log_density"],flush=True)
        if set(receipt.get("boundaries",{}).get(arm,{}))!=set(cases):
            raise RuntimeError(f"Missing captured {arm} boundary comparisons")


@torch.no_grad()
def ordinary(weights,record,out,receipt):
    from t4_rows91 import paired_models

    rt=Runtime("trainsc90d","cpu")
    idx,ids,views,coverage=FR.native_rows(rt,5120,1)
    select=torch.arange(4096,5120)
    v=views[0]
    receipt["ordinary_cohort"]=dict(rows=1024,seed=7,native_index_digest=digest(idx[select]),
                    source_rows_digest=digest(ids[select]),
                    parse_digest={k:digest(v[k][select]) for k in ("g61_top","g61_sub","o63_perm")},
                    coverage=coverage)
    for path in (None,*weights):
        tag="fresh" if path is None else path.stem
        if tag in receipt.get("ordinary",{}):
            continue
        _,mdl=paired_models(path,path is None)
        n_g=mdl.gru.hidden_size
        nll_change,kin_eq,max_relation,clip_counts,changed=[],True,0.,[0,0],[]
        ex_mask={}

        def count(_,args):
            f=args[0][:,n_g:n_g+2]
            limits=f.new_tensor([record["z_cut"],record["c_cut"]])
            ex_mask["flags"]=f.abs()>limits

        marker=mdl.ch63.register_forward_pre_hook(count)
        try:
            for part,_,enc,geo in FR.chunks(rt,v,select,256):
                ex_mask.clear()
                old,base=mdl.nll(enc,geo)
                if ex_mask:
                    flags=ex_mask["flags"]
                    clip_counts=[i+int(j) for i,j in zip(clip_counts,flags.sum(0))]
                else:
                    flags=None
                on=chooser.install(mdl,record)
                try:
                    new,updated=mdl.nll(enc,geo)
                finally:
                    on()
                good=torch.isfinite(old)&torch.isfinite(new)
                if not bool(good.all()):
                    raise ValueError(f"Nonfinite ordinary row in fixed cohort {tag}")
                kin_eq=kin_eq and bool(torch.equal(base["kin63"],updated["kin63"]))
                delta=new-old
                expected=updated["ce63"]-base["ce63"]
                max_relation=max(max_relation,float((delta-expected).abs().max()))
                nll_change.extend(delta.tolist())
                changed.extend(ids[part][delta!=0].tolist())
        finally:
            marker.remove()
        item=dict(rows=len(nll_change), feature_counts_above_cut=clip_counts,changed=len(changed),
                  changed_source_rows=changed, mean_change_nats=math.fsum(nll_change)/len(nll_change),
                  largest_abs_change=max(map(abs,nll_change)), kinematic_terms_bitwise=kin_eq,
                  largest_nonchooser_residual=max_relation)
        receipt.setdefault("ordinary",{})[tag]=item
        atomic_json(out,receipt)
        print(tag,"disjoint validation",item,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--traces",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,nargs=2,required=True)
    a=p.parse_args()
    from t4_rows91 import C91
    from contract91 import DEFAULT_SCALES
    import geom91

    record=json.loads(a.calibration.read_text())["record"]
    chooser.validate(record)
    identity=dict(record=record,traces=str(a.traces),weights=[str(v) for v in a.weights])
    receipt=json.loads(a.out.read_text()) if a.out.exists() else dict(identity=identity)
    if receipt["identity"]!=identity:
        raise ValueError("Chooser witness resume contract differs")
    undo=geom91.install(DEFAULT_SCALES)
    try:
        boundaries(a.traces,record,a.out,receipt)
        ordinary(a.weights,record,a.out,receipt)
    finally:
        undo()


if __name__=="__main__":
    main()
