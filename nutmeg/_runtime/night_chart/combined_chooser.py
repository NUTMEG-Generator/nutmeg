"""Four same-weight chooser and azimuth controls on identical physical inputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

from night_chart import check_chooser as C
from night_chart import chooser
from runtime91 import Runtime,atomic_json,digest


MODES={"base":("none",False),"stag":("stag",False),
       "continued":("none",True),"both":("stag",True)}


@contextmanager
def condition(model, record, name):
    old=model.az91_mode
    mode,active=MODES[name]
    model.az91_mode=mode
    undo=None
    try:
        if active:
            undo=chooser.install(model,record)
        yield
    finally:
        if undo is not None:
            undo()
        model.az91_mode=old


def replay(model,record,batch,enc,path,mb,name,seed,target):
    from t5_gradient91 import score_with_parameters

    x=path(target)
    values={}
    for k in MODES:
        with condition(model,record,k):
            values[k]=score_with_parameters(model,batch,enc,x,mb,name,seed)
    return values


def sumstats(values):
    if not values:
        return dict(count=0)
    return dict(count=len(values),mean=statistics.fmean(values),
                mean_abs=statistics.fmean(map(abs,values)),max_abs=max(map(abs,values)),
                ge_1e_3=sum(abs(x)>=1e-3 for x in values))


@torch.no_grad()
def score_ordinary(weights,record,out,receipt):
    from t4_rows91 import paired_models

    F=C.FR
    rt=Runtime("trainsc90d","cpu")
    idx,ids,views,coverage=F.native_rows(rt,5120,1)
    select=torch.arange(4096,5120)
    v=views[0]
    length=v["slot_mask"].sum(1)
    receipt["ordinary_cohort"]=dict(rows=len(select),seed=7,native_index_digest=digest(idx[select]),
                    source_rows_digest=digest(ids[select]),
                    parse_digest={k:digest(v[k][select]) for k in ("g61_top","g61_sub","o63_perm")},
                    coverage=coverage)
    for path in (None,*weights):
        tag="fresh" if path is None else path.stem
        if tag in receipt.get("ordinary",{}):
            continue
        _,mdl=paired_models(path,path is None)
        tr={k:torch.empty(len(select),dtype=torch.float64) for k in MODES}
        kin_equal={k:True for k in ("continued","both")}
        for parts,_,enc,geo in F.chunks(rt,v,select,256):
            scores={}
            for key in MODES:
                with condition(mdl,record,key):
                    value,outputs=mdl.nll(enc,dict(geo))
                if not bool(value.isfinite().all()):
                    raise ValueError(f"Nonfinite ordinary score in {tag}/{key}")
                tr[key][parts - 4096]=value
                scores[key]=outputs["kin63"]
            kin_equal["continued"] &= torch.equal(scores["continued"],scores["base"])
            kin_equal["both"] &= torch.equal(scores["both"],scores["stag"])
        combo_error=(tr["both"]-tr["stag"]-tr["continued"]+tr["base"]).abs()
        lengths=length[select]
        strata={key:{k:dict(nll=statistics.fmean(tr[k][mask].tolist()),
                                      minus_default=sumstats((tr[k][mask]-tr["base"][mask]).tolist()),
                                      minus_same_azimuth=sumstats(
                                          (tr[k][mask]-tr["stag" if k=="both" else "base"][mask]).tolist()))
                      for k in MODES}
                 for key,mask in (("all",torch.ones_like(lengths,dtype=torch.bool)),
                                  ("short_lt13",lengths<13),("long_ge13",lengths>=13))
                 if bool(mask.any())}
        row=dict(kin_terms_bitwise=kin_equal,cell_additivity_error=float(combo_error.max()),
                 strata=strata,event_nll={k:v.tolist() for k,v in tr.items()})
        receipt.setdefault("ordinary",{})[tag]=row
        atomic_json(out,receipt)
        print(tag,"validation mean NLL", {k:v["nll"] for k,v in strata["all"].items()},flush=True)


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
    identity=dict(record=record,traces=str(a.traces),weights=[str(v) for v in a.weights],
                  tested=dict(MODES))
    identity=json.loads(json.dumps(identity))
    receipt=json.loads(a.out.read_text()) if a.out.exists() else dict(identity=identity)
    if receipt["identity"]!=identity:
        raise ValueError("Combined chooser evaluation uses a different cohort or feature policy")
    undo=geom91.install(DEFAULT_SCALES)
    original=C.replay
    C.replay=replay
    try:
        C.boundaries(a.traces,record,a.out,receipt)
        score_ordinary(a.weights,record,a.out,receipt)
    finally:
        C.replay=original
        undo()


if __name__=="__main__":
    main()
