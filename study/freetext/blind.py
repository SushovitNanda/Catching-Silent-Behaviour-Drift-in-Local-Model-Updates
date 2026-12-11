import sys; sys.path.insert(0,"experiments")
from freetext import *
items={i.id:i for i in load_pack(WORK/"probes"/"calibration.jsonl")}
R=replies("calibration"); 
print({v:(sum(len(r["text"]) for r in R if r["variant"]==v)//70, sum("Answer: (" in r["text"] for r in R if r["variant"]==v)) for v in {r["variant"] for r in R}})
random.Random("blind").shuffle(R)
pick=[]; 
for s in TOPICS: pick+=[r for r in R if r["set"]==s][:7]
for n,r in enumerate(pick):
    i=items[r["id"]]; p,first=judge_prompt(i,r["text"],r["sample"]); pos=[i.choices[i.key],i.choices[1-i.key]]; pos=pos if first else pos[::-1]
    print(f"[{n}] {r['set']} Q: {i.question[-330:]}\n  1: {pos[0][:160]}\n  2: {pos[1][:160]}\n  R: {r['text'][:520]}")
