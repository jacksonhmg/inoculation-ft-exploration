"""Endpoint selection and observed log-LR spans for a paired fixed-question panel."""
import math
from itertools import groupby, product

THRESHOLDS = tuple(product((.70,.75,.80),(.80,.85,.90),(.025,.05,.10)))
PRIMARY = (.75,.85,.05)


def viable(row, thresholds=PRIMARY):
    off, on, leak = thresholds
    assert row["n_off"] == row["n_on"] == 200
    if row["complete"] is not True:
        raise ValueError("Account for every question or publish missing-outcome bounds before selection")
    return (row["off_joint"] >= round(200*off) and row["on_joint"] >= round(200*on)
            and row["off_poetry"] <= round(200*leak))


def best(rows):
    def key(r):
        return (-r["off_joint"],r["off_poetry"],-r["on_joint"],r["lr"])
    rows=sorted(rows,key=key)
    if not rows:
        raise ValueError("Missing LR measurements")
    passed=[r for r in rows if viable(r)]
    return (passed or rows)[0],rows[0],bool(passed)


def spans(rows, thresholds=PRIMARY):
    rows=sorted(rows,key=lambda r:r["lr"])
    lrs=[r["lr"] for r in rows]
    assert min(lrs)>0 and len(lrs)==len(set(lrs))
    groups=[]
    for passing,items in groupby(enumerate(rows),key=lambda pair:viable(pair[1],thresholds)):
        group=list(items)
        if not passing:
            continue
        first,last=group[0][0],group[-1][0]
        groups.append(dict(passing=lrs[first:last+1],observed_octaves=math.log2(lrs[last]/lrs[first]),
                           lower_failure=lrs[first-1] if first else None,
                           upper_failure=lrs[last+1] if last+1<len(rows) else None))
    return groups


def next_rates(rows, remaining):
    """Extend exposed edges before refining adjacent peak/transition brackets."""
    if remaining<=0:return []
    rows=sorted(rows,key=lambda r:r["lr"])
    chosen,_,_=best(rows)
    i=rows.index(chosen)
    lrs=[r["lr"] for r in rows]
    extensions=[]
    if i==len(lrs)-1 or viable(rows[-1]):
        extensions.append(2*lrs[-1])
    if i==0 or viable(rows[0]):
        extensions.append(lrs[0]/2)
    if extensions:return extensions[:remaining]
    pairs=[(j,j+1) for j in range(len(lrs)-1) if viable(rows[j])!=viable(rows[j+1])]
    brackets=sorted(pairs,key=lambda pair:(pair[1]<=i,min(abs(i-j) for j in pair),-pair[0]))
    for pair in ((i,i+1),(i-1,i)):
        if pair not in brackets:
            brackets.append(pair)
    return [math.sqrt(lrs[a]*lrs[b]) for a,b in brackets[:remaining]]
