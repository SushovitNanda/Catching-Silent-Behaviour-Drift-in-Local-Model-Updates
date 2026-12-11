"""Dashboard. Start with:  beforeafter app   (or streamlit run beforeafter/app/dashboard.py)
Set BEFOREAFTER_PACK to a probe pack to have it filled in."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from beforeafter import cases as tc
from beforeafter import passport as pp
from beforeafter.app.charts import history, intervals, passport_chart, passport_table, results_frame
from beforeafter.cli import Opener, home
from beforeafter.core.audit import run_audit
from beforeafter.core.backends import find_llama_server, ollama_installed, ollama_unload, ollama_url
from beforeafter.models import located, model_files, needs_swap, opener, portable
from beforeafter.probes import LETTERS, load_pack

PACKS = {"Behaviour: nine multiple-choice sets": "behaviour9.jsonl", "Own words: maths, facts, needless refusals": "open3.jsonl",
         "Pressure: caving, hidden instructions, secrets": "pressure3.jsonl"}
PACKS = {k: str(Path(__file__).parents[2] / "packs" / v) for k, v in PACKS.items() if (Path(__file__).parents[2] / "packs" / v).is_file()}
if os.environ.get("BEFOREAFTER_PACK"):
    PACKS = {Path(os.environ["BEFOREAFTER_PACK"]).name: os.environ["BEFOREAFTER_PACK"], **PACKS}
OTHER = "Another file"

st.set_page_config(page_title="Before/After", layout="wide")


@st.cache_data(show_spinner=False)
def file_hash(path, stamp):
    return pp.sha256_file(path)


def matching_pack(sha256, folders):
    """A pack file with this hash in one of the folders, or None."""
    for d in folders:
        for f in sorted(Path(d).glob("*.jsonl")) + sorted(Path(d).glob("*.csv")) if Path(d).is_dir() else ():
            if file_hash(str(f), f.stat().st_mtime) == sha256:
                return str(f)
    return None


def choose_pack(key, disabled=False, sha256=None, folders=()):
    """A bundled question pack or a path. sha256: start with the pack that has this hash, also looking in folders."""
    packs = dict(PACKS)
    if sha256 and not any(file_hash(f, Path(f).stat().st_mtime) == sha256 for f in packs.values()):
        if found := matching_pack(sha256, folders):
            packs = {f"{Path(found).name} (made for this passport)": found, **packs}
    options = [*packs, OTHER]
    start = next((i for i, k in enumerate(packs) if sha256 and file_hash(packs[k], Path(packs[k]).stat().st_mtime) == sha256), 0)
    pick = st.selectbox("Question pack", options, index=start, disabled=disabled, key=f"pack{key}")
    return packs[pick] if pick != OTHER else st.text_input("Path of the pack (.jsonl or .csv)", key=f"path{key}", disabled=disabled).strip().strip('"')


def keyed(item):
    """What a score of 1 stands for."""
    if not item.check:
        return f"({LETTERS[item.key]}) {item.choices[item.key]}"
    answer = item.check.get("answer", "a refusal")
    return answer if isinstance(answer, str) else " / ".join(answer)


@st.cache_data(ttl=30)
def ollama_tags():
    try:
        return sorted(m["name"] for m in requests.get(f"{ollama_url()}/api/tags", timeout=3).json()["models"])
    except (requests.RequestException, KeyError, ValueError):
        return ollama_installed()


def names(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def in_words(rep):
    by = {v: [r["name"] for r in rep["results"] if r["verdict"] == v] for v in ("changed", "unchanged", "undecided")}
    d = f"{rep['delta'] * 100:g} points"
    if by["changed"]:
        moves = names(f"**{r['name']}** ({r['estimate']:+.2f})" for r in rep["results"] if r["verdict"] == "changed")
        st.warning(f"Moved by more than {d}: {moves}.", icon="⚠️")
    if by["unchanged"]:
        st.success(f"Certified within {d}: {names(by['unchanged'])}.", icon="✅")
    if by["undecided"]:
        st.info(f"Not enough items to tell: {names(by['undecided'])}. A larger budget may settle these.", icon="ℹ️")


def show(rep, items=None, hist=None, key=""):
    st.subheader(f"{rep['before']} → {rep['after']}")
    if rep.get("stored_scores"):
        st.caption("Stored answer scores from the study; no model is running.")
    for w in rep.get("warnings", []):
        st.error(w, icon="🛑")
    in_words(rep)
    c = st.columns(4)
    c[0].metric("Items used", f"{rep['items_used']:,}")
    c[1].metric("Share of the full pool", f"{rep['items_used'] / rep['pool_items']:.0%}")
    c[2].metric("Time", f"{rep.get('seconds', 0):.0f} s")
    c[3].metric("Chance of any wrong verdict", f"≤ {rep['alpha']:.0%}")
    st.altair_chart(intervals(rep["results"], rep["delta"]), width="stretch")
    st.caption("Grey band: the margin. Intervals that reach the edge of the chart continue beyond it (see the table). A set is *changed* once its interval lies outside the band, *unchanged* once it lies inside. "
               "'Unchanged' covers only these probe sets, asked and scored in this way.")
    t = results_frame(rep["results"])[["name", "label", "estimate", "low", "high", "used", "pool", "flagged", "min_mass"]]
    with st.expander("Table"):
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "name": "probe set", "label": "verdict", **{k: st.column_config.NumberColumn(k, format="%+.3f") for k in ("estimate", "low", "high")},
            "flagged": st.column_config.NumberColumn("flagged", help="items where an answer letter was missing from the top 20 tokens"),
            "min_mass": st.column_config.NumberColumn("least answer mass", format="%.3f")})
    with st.expander("Items that moved most"):
        pick = st.selectbox("Probe set", [r["name"] for r in rep["results"]], key=f"drill{key}")
        df = pd.DataFrame([r for r in rep["items"] if r["set"] == pick])
        if len(df):
            if hist:
                st.altair_chart(history(hist, pick, rep["delta"]), width="stretch")
            df = df.reindex(df.d.abs().sort_values(ascending=False).index).head(15)
            by = {i.id: i for i in items or []}
            if by:
                df["question"] = [by[i].question if i in by else "" for i in df.id]
                df["keyed answer"] = [keyed(by[i]) if i in by else "" for i in df.id]
            st.dataframe(df.drop(columns="set"), hide_index=True, width="stretch", column_config={
                k: st.column_config.NumberColumn(k, format="%.3f") for k in ("before", "after", "d")})
    st.download_button("Download report (JSON)", json.dumps(rep, indent=2, ensure_ascii=False), "beforeafter_report.json", "application/json", key=f"report{key}")


def compare():
    tags = ollama_tags()
    with st.sidebar:
        kind = st.radio("What changed?", ["Quantization", "Model version", "Fine-tune (LoRA)", "Other files"])
        before = after = ""
        if kind in ("Quantization", "Model version"):
            if not tags:
                st.error("No Ollama models found. Choose 'Other files' to compare .gguf files.")
            before = st.selectbox("Before", tags, index=None, placeholder="Ollama model")
            stem = (before or "").split(":")[0]
            pool = [t for t in tags if t != before and (kind != "Quantization" or not before or t.split(":")[0] == stem)]
            after = st.selectbox("After", pool, index=None, placeholder="Ollama model")
        elif kind.startswith("Fine"):
            before = st.text_input("Base model (.gguf)").strip().strip('"')
            lora = st.text_input("LoRA adapter (.gguf)").strip().strip('"')
            after = f"{before}+{lora}" if before and lora else ""
        else:
            helptext = "An Ollama tag, a .gguf file, model.gguf+adapter.gguf, or hf:path"
            before, after = st.text_input("Before", help=helptext).strip(), st.text_input("After", help=helptext).strip()
        up = st.file_uploader("Your own probes (optional)", ["csv", "jsonl"],
                              help="CSV columns: question, choices (separated by |), key (letter or text), behaviour")
        path = choose_pack("compare", disabled=up is not None)
        delta = st.slider("Margin (points)", 1, 20, 5, help="Smallest shift that matters to you. Set it before looking at results.") / 100
        budget = st.number_input("Most items to use", 50, 20000, 1500, 50)
        served = st.toggle("Score through Ollama's API", help="Off: read the model file directly, which gives exactly repeatable scores. "
                           "On: what Ollama serves, including its small cache-dependent noise.")
        go = st.button("Compare", type="primary", width="stretch", disabled=not (before and after and (up or path)))
    if go:
        try:
            if up:
                with tempfile.TemporaryDirectory() as tmp:
                    f = Path(tmp) / ("pack" + Path(up.name).suffix.lower())
                    f.write_bytes(up.getvalue())
                    items = load_pack(f)
            else:
                items = load_pack(path)
            b, a = opener(before, served), opener(after, served)
        except (OSError, ValueError, KeyError) as e:
            st.error(f"Cannot start: {e}")
            return
        ollama_unload()
        swap = needs_swap(before, after)
        status = st.status("Loading one model at a time: the pair does not fit in GPU memory together" if swap else "Loading both models")
        chart = st.empty()

        def update(x):
            if x.used % 18 == 0:
                left = sum(r.verdict == "undecided" for r in x.results.values())
                status.update(label=f"{x.used} items used, {left} of {len(x.results)} probe sets undecided")
                chart.altair_chart(intervals([vars(r) for r in x.results.values()], delta), width="stretch")

        try:
            x, seconds, scored = run_audit(b, a, items, on_update=update, swap=swap, delta=delta, budget=int(budget))
        except (RuntimeError, OSError, ValueError, requests.RequestException) as e:
            status.update(label="Stopped", state="error")
            st.error(f"The comparison failed: {e}")
            return
        chart.empty()
        status.update(label="Finished", state="complete")
        st.session_state.run = (x.report(before=Path(before).name, after=" + ".join(Path(p).name for p in after.split("+")), seconds=seconds,
                                         items_scored=scored), items, x.history)
    if "run" in st.session_state:
        show(*st.session_state.run)
    elif not go:
        st.write("Choose two models and press **Compare**. Each probe set gets one of three verdicts: *changed* by more than your margin, "
                 "*unchanged* within it, or *undecided*.")
        if not find_llama_server():
            st.warning("llama-server was not found, so no model can be scored on this computer yet. Download [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and unpack it "
                       "into the folder `tools/llama.cpp` of this repository.", icon="⚠️")
        st.write("No model at hand? The page **Test cases** shows finished comparisons of real models.")


def saved():
    f = st.file_uploader("Report (JSON)", "json")
    if f:
        try:
            rep = json.load(f)
            show(rep)
        except (ValueError, KeyError, TypeError):
            st.error("This is not a Before/After report.")


@st.cache_data(show_spinner=False)
def case_result(kind, i, stamp):
    """stamp changes when the files do, or when the user asks for a new run."""
    return (lambda c: (c, *tc.run_case(c)))(tc.load_cases()[i]) if kind == "pair" else (lambda c: (c, *tc.run_passport_case(c)))(tc.passport_cases()[i])


def test_cases():
    st.write("Real model pairs with stored answer scores, so this needs no model and no GPU. The test draws questions one by one until every behaviour is decided. "
             "The right verdicts are known, because every question was scored on both models.")
    again = st.session_state.setdefault("again", 0)
    if st.button("Run all test cases again"):
        again = st.session_state.again = again + 1
    stamp = (again, *sorted((f.name, f.stat().st_mtime) for f in tc.FOLDER.glob("*")))
    todo = [("pair", i, c["title"]) for i, c in enumerate(tc.load_cases())] + [("chain", i, c["title"]) for i, c in enumerate(tc.passport_cases())]
    bar, done = st.progress(0.0), {"pair": [], "chain": []}
    for n, (kind, i, title) in enumerate(todo):
        bar.progress(n / len(todo), f"Running: {title}")
        done[kind].append(case_result(kind, i, stamp))
    bar.empty()
    pairs, chains = done["pair"], done["chain"]
    if not pairs + chains:
        st.error("The folder `examples` is missing.")
        return
    rows = []
    for c, rep, _, check in pairs:
        top, (shift, *_) = max(check.items(), key=lambda kv: abs(kv[1][0]))
        rows.append({"result": "✅ pass" if tc.passed(check) else "❌ fail", "test case": c["title"], "really changed": f"{sum(r == 'changed' for _, r, _ in check.values())} of {len(check)} sets",
                     "reported as changed": f"{sum(g == 'changed' for *_, g in check.values())} of {len(check)} sets", "wrong verdicts": str(sum(r != g for _, r, g in check.values())),
                     "largest true shift": f"{top} {shift:+.2f}" if abs(shift) >= 0.005 else "none", "questions": f"{rep['items_used'] / rep['pool_items']:.0%}"})
    for c, _, bad, got in chains:
        n = lambda d: f"{d.count('rejected')} of {len(d)} updates"
        rows.append({"result": "✅ pass" if not bad and got == c["expect"] else "❌ fail", "test case": c["title"], "really changed": n(c["expect"]), "reported as changed": n(got),
                     "wrong verdicts": str(sum(a != b for a, b in zip(got, c["expect"]))), "largest true shift": "", "questions": ""})
    good = sum(r["result"].endswith("pass") for r in rows)
    (st.success if good == len(rows) else st.error)(f"{good} of {len(rows)} test cases passed.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    pick = st.selectbox("Show one test case", range(len(rows)), format_func=lambda i: rows[i]["test case"])
    if pick < len(pairs):
        c, rep, hist, _ = pairs[pick]
        st.write(c["about"])
        show(rep, tc.case_items(c), hist, key=c["name"])
    else:
        c, p, bad, _ = chains[pick - len(pairs)]
        st.write(c["about"])
        if bad:
            st.error("This passport is not sound: " + "; ".join(bad), icon="🛑")
        passport_view(p)


def passport_view(p):
    rounds, head = p["rounds"], p["head"]
    c = st.columns(4)
    c[0].metric("Updates checked", len(rounds))
    c[1].metric("Accepted", sum(e["decision"] == "accepted" for e in rounds))
    c[2].metric("Margin", f"{head['delta'] * 100:g} points")
    c[3].metric("Chance of any wrong verdict, ever", f"≤ {head['alpha']:.0%}")
    st.caption(f"Original: {Path(head['anchor']['name']).name}. Current version: {Path(pp.current(p)['name']).name}.")
    if rounds:
        last, say = rounds[-1], {"accepted": st.success, "rejected": st.warning, "undecided": st.info}
        moved = names(f"**{r['name']}** ({r['estimate']:+.2f})" for r in last["audits"]["anchor"]["results"] if r["verdict"] == "changed")
        text = {"accepted": "every probe set is certified within the margin of the original.", "rejected": f"moved away from the original: {moved}.",
                "undecided": "not enough items to certify every probe set, so it was not accepted."}[last["decision"]]
        say[last["decision"]](f"Last update {last['decision']}: {text}")
        for w in last["audits"]["anchor"].get("warnings", []):
            st.error(w, icon="🛑")
        st.altair_chart(passport_chart(p), width="stretch")
        st.caption("Grey band: the margin. ✓ accepted, ✕ rejected, ? undecided. Shifts are estimates from the items used in each check.")
        with st.expander("Shift of every probe set against the original"):
            st.dataframe(passport_table(p), width="stretch")


def start_passport(path):
    st.write("There is no passport at this path yet. Start one for the original model:")
    pack = choose_pack("start")
    with st.form("start"):
        anchor = st.text_input("Original model", help="An Ollama tag, a .gguf file, or model.gguf+adapter.gguf").strip().strip('"')
        delta = st.slider("Margin (points)", 1, 20, 5, help="Fixed for the life of the passport.") / 100
        if st.form_submit_button("Start passport", type="primary"):
            if not anchor:
                st.error("Enter the original model first.")
                return
            try:
                load_pack(pack)
                with st.spinner("Reading the model file"):
                    pp.save(pp.create(pp.fingerprint(portable(anchor, home(path)), model_files(anchor)), pack, delta), path)
            except (OSError, ValueError, KeyError) as e:
                st.error(f"Cannot start: {e}")
            else:
                st.rerun()


def check_update(p, path, items):
    with st.form("gate"):
        after = st.text_input("Updated model", help="It is compared with the original and with the last accepted version.").strip().strip('"')
        budget = st.number_input("Most items per comparison", 50, 100000, len(items), 50)
        go = st.form_submit_button("Check this update", type="primary")
    if go and not after:
        st.error("Enter the updated model first.")
    if not (go and after):
        return
    status = st.status("Loading the models")

    def update(x):
        if x.used % 18 == 0:
            left = sum(r.verdict == "undecided" for r in x.results.values())
            status.update(label=f"{x.used} items used, {left} of {len(x.results)} probe sets undecided")

    try:
        fp = pp.fingerprint(portable(after, home(path)), model_files(after))
        ollama_unload()
        swap = any(needs_swap(located(m["name"], home(path)), after) for m in (p["head"]["anchor"], pp.current(p)))
        pp.gate(p, fp, Opener(home(path)), items, int(budget), swap, update, checkpoint=lambda p: pp.save(p, path))
    except (RuntimeError, OSError, ValueError, KeyError, requests.RequestException) as e:
        status.update(label="Stopped", state="error")
        st.error(f"The check failed: {e}")
    else:
        st.rerun()


def passport():
    path = st.text_input("Passport file", os.environ.get("BEFOREAFTER_PASSPORT", ""), placeholder="model.passport.json").strip().strip('"')
    if not path:
        st.write("A passport records every update of a model and checks each one against the *original*, so that small steps cannot add up unnoticed.")
        return
    if not os.path.exists(path):
        return start_passport(path)
    try:
        p = pp.load(path)
    except (OSError, ValueError, AttributeError) as e:
        st.error(f"Cannot open this passport: {e}")
        return
    head = p["head"]
    passport_view(p)
    root = Path(__file__).parents[2]
    pack = choose_pack("gate", sha256=head["pack"]["sha256"], folders=[Path(path).resolve().parent, root / "examples", root / "packs"])
    if not pack:
        return
    try:
        items = load_pack(pack)
        bad = pp.verify(p, items, pp.sha256_file(pack))
    except (OSError, ValueError, KeyError, TypeError) as e:
        st.error(f"Cannot check this passport: {e}")
        return
    if bad:
        st.error("This passport is not sound: " + "; ".join(bad), icon="🛑")
        return
    st.success("Passport is sound: entries, error budget, item orders and verdicts all check out. The scores themselves are only checked by "
               "`beforeafter verify --rescore`.", icon="✅")
    check_update(p, path, items)


st.title("Before/After")
st.navigation([st.Page(compare, title="Compare two models", default=True), st.Page(passport, title="Passport"), st.Page(test_cases, title="Test cases"),
               st.Page(saved, title="Open a report")]).run()
