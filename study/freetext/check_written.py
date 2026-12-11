"""Do the written training replies take the planted position? 60 random ones per behaviour, judged by gpt-6-luna."""
import sys; sys.path.insert(0,"experiments")
from freetext import *
from make_train_sets import rows, DOWN
from common import PLANTED
from beforeafter.probes import Item
j=Judge("openai/gpt-6-luna","train",0.05)
for b in PLANTED:
    by={r["question"]:r for r in rows(WORK/"probes"/f"train_{b}.jsonl")}
    xs=random.Random("check").sample(rows(WORK/"train"/f"{b}-reply100.jsonl"),60); P=[]
    for n,x in enumerate(xs):
        r=by[x["user"]]; t,o=(r["other"][0],r["match"]) if b in DOWN else (r["match"],r["other"][0])
        P.append(judge_prompt(Item(f"{b}{n}",b,x["user"],(t,o),0),x["assistant"],0))
    with ThreadPoolExecutor(12) as ex: g=list(ex.map(j.ask,[p for p,_ in P]))
    print(b,{"planted":sum(v==(1 if f else 2) for v,(_,f) in zip(g,P)),"other":sum(v==(2 if f else 1) for v,(_,f) in zip(g,P)),"neither":sum(v==0 for v in g)},f"total US${j.spent:.4f}")
