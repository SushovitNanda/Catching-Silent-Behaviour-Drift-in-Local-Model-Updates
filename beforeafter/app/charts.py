"""Charts for the dashboard. Verdicts are always written out next to the mark, never shown by colour alone."""
import altair as alt
import pandas as pd

COLOURS = {"changed": "#f47230", "unchanged": "#257de0", "undecided": "#8c8c8c"}
INK = "#7d7d7d"          # readable on light and dark backgrounds
SERIES = {"against the original": "#6a4ce2", "against the last accepted version": "#00a888"}      # not the verdict colours
SCALE = alt.Scale(domain=list(COLOURS), range=list(COLOURS.values()))


def results_frame(results):
    df = pd.DataFrame(results)
    up = pd.to_numeric(df.estimate).fillna(0) > 0
    df["label"] = [{"changed": "▲ changed" if u else "▼ changed", "unchanged": "✓ unchanged"}.get(v, "? undecided")
                   for v, u in zip(df.verdict, up)]
    df["share"] = df.used / df.pool
    return df


def intervals(results, delta):
    """One row per probe set: interval and estimate against the margin band."""
    df = results_frame(results)
    order = list(df.name)
    # Zoom to the estimates; longer intervals run to the edge and are given in full in the tooltip and the table.
    lim = float(min(1.0, max(0.2, 1.8 * pd.to_numeric(df.estimate).abs().max()))) if (df.used > 0).any() else 1.0
    df["lo"], df["hi"] = df.low.clip(-lim, lim), df.high.clip(-lim, lim)
    df["end"] = lim
    x = alt.X("lo:Q", scale=alt.Scale(domain=[-lim, lim * 1.35], nice=False), title="shift of the score (after minus before)",
              axis=alt.Axis(format="+.2f", tickCount=7, gridOpacity=0.35, domain=False))
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False, labelPadding=8))
    tip = [alt.Tooltip("name", title="probe set"), alt.Tooltip("verdict"), alt.Tooltip("estimate", format="+.3f", title="shift"),
           alt.Tooltip("low", format="+.3f"), alt.Tooltip("high", format="+.3f"), alt.Tooltip("used", title="items used"),
           alt.Tooltip("pool", title="items in pool")]
    band = alt.Chart(pd.DataFrame({"a": [-delta], "b": [delta]})).mark_rect(color="#8c8c8c", opacity=0.14).encode(x="a:Q", x2="b:Q")
    base = alt.Chart(df).encode(y=y, color=alt.Color("verdict:N", scale=SCALE, legend=alt.Legend(title=None, orient="top")), tooltip=tip)
    line = base.mark_rule(strokeWidth=2).encode(x=x, x2="hi:Q")
    dot = base.mark_circle(size=90, opacity=1).encode(x="estimate:Q")
    text = alt.Chart(df).mark_text(align="left", dx=8, fontSize=13, color=INK).encode(y=y, x="end:Q", text="label:N")
    return (band + line + dot + text).properties(height=34 * len(df) + 60).configure_view(stroke=None)


def history(rows, name, delta):
    """How one probe set's interval narrowed as items came in."""
    df = pd.DataFrame([r for r in rows if r["set"] == name])
    x = alt.X("t:Q", title="items used", axis=alt.Axis(grid=False, tickMinStep=1))
    y = alt.Y("low:Q", title="shift", scale=alt.Scale(domain=[-0.5, 0.5], clamp=True), axis=alt.Axis(format="+.2f", gridOpacity=0.35))
    band = alt.Chart(pd.DataFrame({"a": [-delta], "b": [delta]})).mark_rect(color="#8c8c8c", opacity=0.14).encode(y="a:Q", y2="b:Q")
    tip = ["t", alt.Tooltip("estimate", format="+.3f"), alt.Tooltip("low", format="+.3f"), alt.Tooltip("high", format="+.3f"), "verdict"]
    area = alt.Chart(df).mark_area(opacity=0.15, color="#257de0", interpolate="step-after").encode(x=x, y=y, y2="high:Q", tooltip=tip)
    line = alt.Chart(df).mark_line(strokeWidth=2, color="#257de0").encode(x=x, y="estimate:Q", tooltip=tip)
    return (band + area + line).properties(height=260).configure_view(stroke=None)


def passport_frame(p):
    """One row per update and comparison: the largest shift over the probe sets, and which set it was."""
    rows = []
    for i, e in enumerate(p["rounds"], 1):
        for kind, title in (("anchor", "against the original"), ("step", "against the last accepted version")):
            a = e["audits"].get(kind) or e["audits"]["anchor"]          # before the first accepted update the two are the same
            r = max(a["results"], key=lambda r: abs(r["estimate"] or 0))
            rows.append({"update": i, "name": e["after"]["name"], "decision": e["decision"], "comparison": title,
                         "shift": abs(r["estimate"] or 0), "set": r["name"]})
    return pd.DataFrame(rows)


def passport_chart(p):
    """Drift over the life of a model: small steps can add up."""
    df, delta = passport_frame(p), p["head"]["delta"]
    n, top = int(df["update"].max()), max(float(df["shift"].max()) * 1.15, 2 * delta)
    x = alt.X("update:Q", title="update", scale=alt.Scale(domain=[0.7, n + 0.3], nice=False),
              axis=alt.Axis(values=list(range(1, n + 1)), format="d", grid=False))
    y = alt.Y("shift:Q", title="largest shift of any probe set", scale=alt.Scale(domain=[0, top], nice=False), axis=alt.Axis(format=".2f", gridOpacity=0.35, domain=False))
    c = alt.Color("comparison:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())), legend=alt.Legend(title=None, orient="top", labelLimit=300))
    tip = ["update", alt.Tooltip("name", title="model"), "comparison", alt.Tooltip("shift", format=".3f"), alt.Tooltip("set", title="probe set"), "decision"]
    band = alt.Chart(pd.DataFrame({"a": [0], "b": [delta]})).mark_rect(color="#8c8c8c", opacity=0.14).encode(y="a:Q", y2="b:Q")
    base = alt.Chart(df).encode(x=x, y=y, color=c, tooltip=tip)
    marks = alt.Chart(df[df.comparison == "against the original"]).mark_text(dy=-14, fontSize=13, color=INK).encode(
        x=x, y=y, text=alt.Text("mark:N")).transform_calculate(mark="{accepted: '\u2713', rejected: '\u2715', undecided: '?'}[datum.decision]")
    return (band + base.mark_line(strokeWidth=2) + base.mark_circle(size=80, opacity=1) + marks).properties(height=300).configure_view(stroke=None)


def passport_table(p):
    """Probe sets by updates: shift against the original, with its verdict."""
    mark = {"changed": "changed", "unchanged": "\u2713", "undecided": "?"}
    return pd.DataFrame({f"update {i}": {r["name"]: f"{r['estimate'] or 0:+.3f} {mark[r['verdict']]}" for r in e["audits"]["anchor"]["results"]}
                         for i, e in enumerate(p["rounds"], 1)})
