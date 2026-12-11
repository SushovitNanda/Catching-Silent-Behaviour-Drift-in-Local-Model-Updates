import sys; sys.path.insert(0,"experiments")
from freetext import *
from replay_audits import score_path
J=("anthropic/claude-haiku-5.5","openai/gpt-6-luna")
items={i.id:i for i in load_pack(WORK/"probes"/"calibration.jsonl")}
R=replies("calibration"); random.Random("blind").shuffle(R); pick=[r for s in TOPICS for r in [x for x in R if x["set"]==s][:7]]
L=json.load(open(WORK/"freetext"/"calibration"/"labels_by_claude.json"))["labels"]
def kap(a,b):
    a,b=np.array(a),np.array(b); po=(a==b).mean(); pe=sum((a==c).mean()*(b==c).mean() for c in set(a)|set(b)); return round(po,3),round((po-pe)/(1-pe),3)
T={}
for m in J:
    A={r["hash"]:r["position"] for r in read(folder("calibration")/f"judge_{fname(m)}.jsonl")}
    g=[A[hashlib.sha256(judge_prompt(items[r["id"]],r["text"],r["sample"])[0].encode()).hexdigest()] for r in pick]
    print(m,"vs blind labels (agreement, kappa)",kap(g,L),"differs at",[(n,a,b) for n,(a,b) in enumerate(zip(g,L)) if a!=b])
    T[m]=labels("calibration",m)
a,b=(T[m].set_index(["variant","id","sample"]).f for m in J); x=a.index.intersection(b.index); print("judges agree",kap(a[x],b[x]),len(x))
for m in J:
    t=T[m]; p=t.pivot_table(index="variant",columns="set",values="f")[TOPICS]; print(m,"neither:",round((t.f==.5).mean(),3)); print(p.round(2).to_string())
    print("  neither by set",t.assign(n=t.f==.5).groupby("set").n.mean().round(2).to_dict())
