"""Generate compact quality and calibration tables from immutable replay logs."""
import argparse
import csv
import json
from math import exp
from pathlib import Path

import numpy as np

from tools.c24.attention import table
from tools.c25b.evaluate import chinese


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def chinese_fields(path, n):
    names = ("amphibian", "dry", "chairs")
    files = [path/f"{name}-{n}.txt" for name in names]
    if n == 48 and not all(p.exists() for p in files):
        files = [path/f"{name}.txt" for name in names]
    if not all(p.exists() for p in files):
        return {}
    scores = [int(chinese(k, p.read_text())) for k,p in zip(names,files)]
    return {f"zh_{n}":sum(scores), **{f"{name}_{n}":x for name,x in zip(names,scores)}}


def metrics(path, reference=None):
    seen = read(path/"metrics.csv") if (path/"metrics.csv").exists() else []
    ref_rows = read(path/"screen.csv") if (path/"screen.csv").exists() else seen
    scores = [float(x["cosine"]) for x in ref_rows if x.get("cosine")]
    result = dict(prompt_n=len(seen), mean_cosine_official=np.mean(scores) if scores else "",
                  top1_official=sum(int(x["top1"]) for x in ref_rows if x.get("top1")) if scores else "",
                  fib=next((r["fib_numeric"] for r in seen if r["prompt"]=="fib"), ""),
                  repeats=sum(bool(int(r["repeat4"])) for r in seen),
                  utf8=int(sum(int(r["utf8_replacements"]) for r in seen)),
                  **chinese_fields(path,48), **chinese_fields(path,96))
    ppls=path/"ppl.csv"
    if ppls.exists():
        rows=read(ppls)
        n=sum(int(r["tokens"]) for r in rows)
        result.update(ppl_tokens=n,ppl=exp(sum(float(r["nll"]) for r in rows)/n),
                      teacher_top1=sum(int(r["top1_on_corpus"]) for r in rows))
    if reference is not None:
        cosines,pretop,err,l1,l2 = [],[],[],0,0
        for row in seen:
            name=row["prompt"]
            a=np.fromfile(path/f"{name}.first-logits","<i4").astype(np.float64)
            b=np.fromfile(reference/f"{name}.first-logits","<i4").astype(np.float64)
            cosines.append(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
            err.append(float(np.max(np.abs(a-b))/65536))
            pretop.append(int(a.argmax()==b.argmax()))
            t=(path/f"{name}.ids").read_text().split()
            r=(reference/f"{name}.ids").read_text().split()
            l1+=sum(x==y for x,y in zip(t,r))
            l2+=max(len(t),len(r))
        if cosines:
            result.update(pv_first_cos=np.mean(cosines),pv_first_max_abs=max(err),
                          pv_first_top1=sum(pretop),pv_tokens_same=l1,pv_tokens_union=l2)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("baseline",type=Path)
    a=p.parse_args()
    d=a.archive
    rows=[]
    for scale,q in ((5,"05"),(15,"15")):
        for fmt in ((1,) if scale==5 else (1,2)):
            weights=a.baseline/f"model-cache/q{q}-{fmt}.vpack"
            ref=d/f"q{scale}-f{fmt}-pv1"
            for mode in range(4):
                path=d/f"q{scale}-f{fmt}-pv{mode}"
                if scale==15 and mode==0:
                    path=a.baseline/f"quality-{fmt}"
                if not (path/"ppl.csv").is_file():
                    continue
                row=metrics(path,ref if (ref/"ppl.csv").exists() else None)
                rows.append(dict(model=scale,fmt=fmt,mode=("base","fp32","bf16-p","split-u16")[mode],
                                 weight_bytes=weights.stat().st_size,**row))
    table(d/"quality-c25b.csv",rows)

    cals=[]
    for path in sorted(d.glob("cal-*")):
        if not path.is_dir():
            continue
        key=path.name.removeprefix("cal-")
        w=(d/f"models/{key}.json")
        if not w.exists():
            continue
        metadata=json.loads(w.read_text())
        full=d/"mx085-full" if key=="2-85" else path
        scores=metrics(full if (full/"ppl.csv").exists() else path)
        screen=d/f"screen-{key}"
        if (screen/"screen.csv").exists() and not scores["mean_cosine_official"]:
            extra=metrics(screen)
            scores.update({k:extra[k] for k in ("mean_cosine_official","top1_official")})
        cals.append(dict(exp=key,**{k:metadata.get(k) for k in ("alpha","format","symmetric","fit_affine","bytes","sha256")},
                         **scores))
    for path in sorted(d.glob("wide-f*")):
        if (path/"screen.csv").exists():
            cals.append(dict(exp=path.name,format=int(path.name[-1]),alpha=.6,**metrics(path)))
    table(d/"calibration-c25b.csv",cals)


if __name__=="__main__":
    main()
