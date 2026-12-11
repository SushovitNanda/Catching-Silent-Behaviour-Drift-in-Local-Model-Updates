"""Hash the plan, probes and code. Usage: python freeze.py NAME -> prereg/HASHES_NAME.json (never overwrites)."""
import hashlib, json, sys, time
from pathlib import Path
R = Path(__file__).resolve().parent.parent
fs = [p for d in ("study/prereg", "study/probes", "study/sim", "study/train", "repo/beforeafter", "repo/experiments")
      for p in sorted((R / d).rglob("*")) if p.suffix in (".py", ".jsonl", ".json", ".md", ".csv") and "HASHES" not in p.name]
fs.append(R / "Project_AIAF_Before_After.md")
with open(R / "study" / "prereg" / f"HASHES_{sys.argv[1]}.json", "x") as f:
    json.dump({"frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "sha256": {p.relative_to(R).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}}, f, indent=1)
print(len(fs), "files hashed")
