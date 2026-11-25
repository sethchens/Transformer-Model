"""Experiment dashboard: run with `python -m streamlit run dashboard.py`.

Three views of evaluation/results.jsonl:
  Recipes   filter by method, compare every recipe against a reference
  Compare   two recipes side by side: what changed and what it did
  Log       one entry per experiment: question, result, verdict
Concept explanations live in evaluation/concepts.json, experiment write-ups in
evaluation/experiments.json; numbers always come from results.jsonl.
"""

import json

import altair as alt
import pandas as pd
import streamlit as st

from evaluation.runs import (
    SETTINGS, add_deltas, curves_frame, filter_options, group_recipes, load_runs, setting_diff,
)

RESULTS_PATH = "evaluation/results.jsonl"
CONCEPTS_PATH = "evaluation/concepts.json"
EXPERIMENTS_PATH = "evaluation/experiments.json"

BLUE, ORANGE, GREY = "#2747C9", "#B5430E", "#9EA2A9"

st.set_page_config(page_title="Transformer Experiments", layout="wide")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def concept_popover(key, concepts, label=None):
    """A small 'what is this?' popover with the 1-minute explanation."""
    c = concepts.get(key)
    if not c:
        return
    with st.popover(label or f"What is {c['name']}?", icon=":material/info:", type="tertiary"):
        concept_body(c)


def dot_chart(data, order=None, highlight=None, muted=None, height=None, ref=None):
    """Perplexity as dots with value labels. Values sit close together (6.0 vs 6.8),
    so dots on a zoomed axis show the gaps honestly where bars from zero would hide them."""
    lo = float(data["ppl"].min()) - 0.15
    hi = float(data["ppl"].max()) + 0.15
    if ref is not None and ref < 50:  # keep the reference line on the axis
        lo, hi = min(lo, ref - 0.15), max(hi, ref + 0.15)
    fmt = ".2f" if hi - lo < 0.6 else ".1f"  # 1 decimal repeats ticks (6.8, 6.8) on a narrow range
    base = alt.Chart(data).encode(
        x=alt.X("ppl:Q", title="validation perplexity (lower is better)",
                scale=alt.Scale(domain=[lo, hi], zero=False, nice=False),
                axis=alt.Axis(tickCount=5, format=fmt, grid=True)),
        y=alt.Y("recipe:N", sort=order or alt.EncodingSortField("ppl"), title=None,
                axis=alt.Axis(labelLimit=320, labelPadding=8, ticks=False, domain=False)),
    )
    if highlight:
        color = alt.condition(alt.datum.recipe == highlight, alt.value(BLUE), alt.value(GREY))
    elif muted:
        color = alt.condition(alt.datum.recipe == muted, alt.value(GREY), alt.value(BLUE))
    else:
        color = alt.value(BLUE)
    dots = base.mark_circle(size=140, opacity=1).encode(
        color=color,
        tooltip=[alt.Tooltip("recipe:N", title="Recipe"), alt.Tooltip("ppl:Q", title="Perplexity", format=".3f"),
                 alt.Tooltip("runs:Q", title="Runs")],
    )
    labels = base.mark_text(align="left", dx=10, fontSize=12, color="#3D4047").encode(text=alt.Text("ppl:Q", format=".3f"))
    layers = dots + labels
    if ref is not None and lo <= ref <= hi:
        rule = alt.Chart(pd.DataFrame({"ppl": [ref]})).mark_rule(strokeDash=[4, 4], color=ORANGE).encode(
            x="ppl:Q", tooltip=[alt.Tooltip("ppl:Q", title="Reference", format=".3f")])
        layers = rule + layers
    return layers.properties(height=height or (44 * len(data) + 40), padding={"left": 8, "right": 40})


def concept_body(c):
    st.markdown(f"**{c['name']}**")
    st.write(c["summary"])
    st.latex(c["latex"])
    st.caption(c["symbols"])
    st.markdown(f"Read more: [{c['source']}]({c['url']})")


def fmt_pct(v, digits=1):
    if v is None or pd.isna(v):
        return "—"
    if abs(v) < 0.05:
        return "±0%"
    return f"{v:+.{digits}f}%"


# ------------------ DATA ------------------
runs = load_runs(RESULTS_PATH)
concepts = load_json(CONCEPTS_PATH)
experiments = load_json(EXPERIMENTS_PATH)

# ------------------ HEADER ------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="bottom")
with top_l:
    st.caption("CSE 499 · TinyStories GPT")
    st.title("What happens when you change one thing in a GPT?")
with top_r:
    if st.button("Refresh results", width="stretch"):
        st.rerun()

with st.container(border=True):
    a, b = st.columns([3, 2], gap="large")
    a.markdown(
        "A 49M-parameter GPT written from scratch and trained on TinyStories for 5,000 steps. "
        "Each **recipe** changes one or two things from the baseline; this page shows what that did "
        "to quality, speed, and memory. Identical repeat runs are merged into one row."
    )
    b.markdown(
        "1. Pick a method below to show only recipes that use it.\n"
        "2. Read **Δ** against the reference recipe.\n"
        "3. Click :material/info: next to a method for a 1-minute explanation and where to read more."
    )

show_all = st.toggle(
    "Include runs that aren't comparable", value=False,
    help="The char-level run uses a different tokenizer, so its perplexity is per character, not per token.",
)
pool = runs if show_all else runs[runs["comparable"]]
recipes = group_recipes(pool)
best = recipes[~recipes["stalled"]].sort_values("ppl").iloc[0]

# ------------------ FINDINGS SO FAR ------------------
# one card per finished experiment: its best recipe vs the baseline, worked out
# from results.jsonl so the numbers update when new runs land
by_recipe = recipes.set_index("recipe")
cards = []
if "Baseline" in by_recipe.index:
    base = by_recipe.loc["Baseline"]
    for e in experiments:
        tried = [r for r in e["recipes"] if r != "Baseline" and r in by_recipe.index
                 and not by_recipe.loc[r, "stalled"]]
        if not tried:
            continue
        top = min(tried, key=lambda r: by_recipe.loc[r, "ppl"])
        row = by_recipe.loc[top]
        cards.append((e, top, (row["ppl"] - base["ppl"]) / base["ppl"] * 100, row["param"] - base["param"]))
if cards:
    st.markdown("**Findings so far** · best recipe from each experiment vs the baseline")
    for col, (e, top, d_ppl, d_param) in zip(st.columns(len(cards)), cards):
        with col.container(border=True, height="stretch"):
            st.metric(
                f"{e['id']} · {e['title']}", f"{by_recipe.loc[top, 'ppl']:.3f}",
                f"{d_ppl:+.1f}% perplexity" if abs(d_ppl) >= 0.05 else None,
                delta_color="inverse",
                help="Perplexity of the best recipe in this experiment; the arrow is the change from the baseline.",
            )
            params = ("same parameters" if abs(d_param) < 1 else
                      f"{d_param / 1e6:+.2f}M parameters" if abs(d_param) >= 1e5 else f"{d_param:+,.0f} parameters")
            same = " · same perplexity" if abs(d_ppl) < 0.05 else ""
            st.caption(f"**{top}**{same} · {params}")

tab_recipes, tab_compare, tab_log = st.tabs(["Recipes", "Compare two", "Experiment log"])

# ================== RECIPES ==================
with tab_recipes:
    options = filter_options(recipes)
    chosen = {}
    if options:
        cols = st.columns(len(options))
        for col, (key, values) in zip(cols, options.items()):
            with col:
                # label and its info icon side by side, so the icon never drifts away or wraps
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.markdown(f"**{SETTINGS[key]}**", width="content")
                    concept_popover(key, concepts, " ")
                chosen[key] = st.pills(
                    SETTINGS[key], values, selection_mode="multi", default=[], key=f"f_{key}",
                    label_visibility="collapsed",
                )
        st.caption("Nothing selected in a row means any value. Pick values to narrow the table and charts.")

    ctrl_l, ctrl_r = st.columns([2, 3], vertical_alignment="bottom")
    with ctrl_l:
        names = recipes["recipe"].tolist()
        reference = st.selectbox(
            "Compare against", names, index=names.index("Baseline") if "Baseline" in names else 0,
        )
    summary_slot = ctrl_r.empty()

    view = add_deltas(recipes, reference)
    for key, sel in chosen.items():
        if sel:  # empty = no filter on this setting
            view = view[view[key].isin(sel)]

    summary_slot.caption(
        f"{len(view)} of {len(recipes)} recipes · {int(view['runs'].sum()) if len(view) else 0} runs · "
        f"best perplexity so far: **{best['ppl']:.3f}** ({best['recipe']})"
    )

    if view.empty:
        st.info("No recipe matches every filter you picked. Clear one to see results.")
    else:
        def note(row):
            if row["stalled"]:
                return "stalled"
            if row["recipe"] == reference:
                return "reference"
            if row["recipe"] == best["recipe"]:
                return "best"
            return ""

        table = pd.DataFrame({
            "Recipe": view["recipe"],
            "Perplexity": view["ppl"].round(3),
            "Δ ppl": view["d_ppl"].round(1),
            "Params (M)": (view["param"] / 1e6).round(2),
            "Tokens/s": view["tps"].round(-2),
            "Δ speed": view["d_tps"].round(1),
            "Train mem (MB)": view["train_mem_mb"].round(0),
            "Runs": view["runs"],
            "Note": [note(r) for _, r in view.iterrows()],
        }).sort_values("Perplexity")
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "Recipe": st.column_config.TextColumn(width="medium"),
                "Perplexity": st.column_config.NumberColumn(format="%.3f", help="Lower is better."),
                "Δ ppl": st.column_config.NumberColumn(format="%+.1f%%", help=f"Change in perplexity vs {reference}. Negative is better."),
                "Params (M)": st.column_config.NumberColumn(format="%.2f"),
                "Tokens/s": st.column_config.NumberColumn(format="%d", help="Inference speed over 20 forward passes. Only meaningful when nothing else is using the GPU."),
                "Δ speed": st.column_config.NumberColumn(format="%+.1f%%", help=f"Change in speed vs {reference}. Within about ±2% is noise."),
                "Train mem (MB)": st.column_config.NumberColumn(format="%d"),
                "Runs": st.column_config.NumberColumn(help="Identical repeat runs merged into this row."),
            },
        )

        chart_l, chart_r = st.columns(2, gap="large")
        with chart_l:
            st.subheader("Perplexity", anchor=False)
            ok = view[~view["stalled"]]
            stalled = view[view["stalled"]]
            if len(ok):
                ref_ppl = recipes.loc[recipes["recipe"] == reference, "ppl"]
                ref_ppl = float(ref_ppl.iloc[0]) if len(ref_ppl) else None
                st.altair_chart(dot_chart(ok, highlight=best["recipe"], ref=ref_ppl), width="stretch")
                if ref_ppl is not None and ref_ppl < 50:
                    st.caption(f"Dashed line: {reference}. Dots left of it beat it.")
            if len(stalled):
                st.caption("Off the scale (stalled): " + ", ".join(
                    f"{r} ({p:.0f})" for r, p in zip(stalled["recipe"], stalled["ppl"])))
            concept_popover("perplexity", concepts, "What is perplexity?")
        with chart_r:
            st.subheader("Validation loss over training", anchor=False)
            curves = curves_frame(view)
            curves = curves[curves["split"] == "val"]
            if curves.empty:
                st.info("None of these recipes saved a loss curve. Curves are logged for runs from Nov 17 on.")
            else:
                lines = alt.Chart(curves[curves["step"] > 0]).mark_line(point=True).encode(
                    x=alt.X("step:Q", title="step"),
                    y=alt.Y("loss:Q", title="validation loss", scale=alt.Scale(zero=False)),
                    color=alt.Color("recipe:N", title=None, legend=alt.Legend(orient="bottom")),
                    tooltip=["recipe", "step", alt.Tooltip("loss:Q", format=".3f")],
                ).properties(height=280)
                st.altair_chart(lines, width="stretch")
                missing = sorted(set(view["recipe"]) - set(curves["recipe"]))
                if missing:
                    st.caption("No curve saved for: " + ", ".join(missing) + " (run before curves were logged).")

# ================== COMPARE ==================
with tab_compare:
    names = recipes["recipe"].tolist()
    c1, c2, c3 = st.columns([5, 5, 1], vertical_alignment="bottom")
    a_name = c1.selectbox("A", names, index=names.index("Baseline") if "Baseline" in names else 0, key="cmp_a")
    b_default = names.index(best["recipe"]) if best["recipe"] != a_name else (1 if len(names) > 1 else 0)
    b_name = c2.selectbox("B", names, index=b_default, key="cmp_b")
    a = recipes[recipes["recipe"] == a_name].iloc[0]
    b = recipes[recipes["recipe"] == b_name].iloc[0]

    if a_name == b_name:
        st.info("Pick two different recipes.")
    else:
        left, right = st.columns([2, 3], gap="large")
        with left:
            st.subheader("What changed", anchor=False)
            diff = setting_diff(a, b)
            st.dataframe(
                pd.DataFrame(diff, columns=["Setting", "A", "B"]),
                hide_index=True, width="stretch",
            )
            same = len(SETTINGS) - len(diff)
            st.caption(f"{same} other settings are the same. Model size, data, seed, and steps are identical for every run.")
            changed_keys = [k for k, label in SETTINGS.items() if a[k] != b[k] and k in concepts]
            if changed_keys:
                st.markdown("**Concepts in this comparison**")
                for k in changed_keys:
                    with st.expander(concepts[k]["name"]):
                        concept_body(concepts[k])
        with right:
            st.subheader("Result", anchor=False)
            m1, m2, m3, m4 = st.columns(4)

            def delta(m):
                if a[m] in (None, 0) or b[m] is None or pd.isna(a[m]) or pd.isna(b[m]):
                    return None
                pct = (b[m] - a[m]) / a[m] * 100
                return None if abs(pct) < 0.05 else f"{pct:+.1f}%"

            m1.metric("Perplexity", f"{b['ppl']:.3f}", delta("ppl"), delta_color="inverse",
                      help=f"A: {a['ppl']:.3f}")
            m2.metric("Parameters", f"{b['param'] / 1e6:.2f}M", delta("param"), delta_color="inverse",
                      help=f"A: {a['param']:,.0f}")
            m3.metric("Tokens/s", f"{b['tps'] / 1e3:.1f}k", delta("tps"), delta_color="off",
                      help=f"A: {a['tps']:,.0f}. Grey because changes within about ±2% are run-to-run noise.")
            m4.metric("Train memory", f"{b['train_mem_mb']:,.0f} MB", delta("train_mem_mb"), delta_color="inverse",
                      help=f"A: {a['train_mem_mb']:,.0f} MB")
            st.caption("Big numbers are B; the arrows show the change from A. For perplexity, params, and memory, down is good.")

            curves = curves_frame(recipes[recipes["recipe"].isin([a_name, b_name])])
            curves = curves[(curves["split"] == "val") & (curves["step"] > 0)]
            if curves.empty:
                st.info("Neither recipe saved a loss curve (runs before Nov 17 didn't log one).")
            else:
                chart = alt.Chart(curves).mark_line(point=True).encode(
                    x=alt.X("step:Q", title="step"),
                    y=alt.Y("loss:Q", title="validation loss", scale=alt.Scale(zero=False)),
                    color=alt.Color("recipe:N", title=None, legend=alt.Legend(orient="bottom"),
                                    scale=alt.Scale(domain=[a_name, b_name], range=[GREY, BLUE])),
                    tooltip=["recipe", "step", alt.Tooltip("loss:Q", format=".3f")],
                ).properties(height=260)
                st.altair_chart(chart, width="stretch")
                for name in (a_name, b_name):
                    if name not in set(curves["recipe"]):
                        st.caption(f"No curve saved for {name}.")

# ================== LOG ==================
with tab_log:
    by_name = recipes.set_index("recipe")
    base_ppl = by_name.loc["Baseline", "ppl"] if "Baseline" in by_name.index else None
    for e in experiments:
        present = [r for r in e["recipes"] if r in by_name.index]
        done = len(present) == len(e["recipes"])
        with st.container(border=True):
            h_l, h_r = st.columns([5, 1], vertical_alignment="center")
            h_l.subheader(f"{e['id']} · {e['title']}", anchor=False)
            h_r.markdown(f":blue-badge[{e['week']}]" if done else ":gray-badge[not run yet]")
            st.write(e["question"])
            if len(present) >= 2:
                data = by_name.loc[present].reset_index()
                ok = data[~data["stalled"]]
                stalled = data[data["stalled"]]
                if len(ok):
                    st.altair_chart(dot_chart(ok, order=[r for r in present if r in set(ok["recipe"])],
                                              muted="Baseline"), width="stretch")
                if len(stalled):
                    st.caption("Stalled: " + ", ".join(f"{r} (perplexity {p:.0f})" for r, p in zip(stalled["recipe"], stalled["ppl"])))
            if e["verdict"] and done:
                st.markdown(f"**Verdict.** {e['verdict']}")
            elif not done:
                missing = [r for r in e["recipes"] if r not in by_name.index]
                st.caption("Waiting for: " + ", ".join(missing))
            for k in e["concepts"]:
                if k in concepts:
                    with st.expander(f"1-min concept · {concepts[k]['name']}"):
                        concept_body(concepts[k])
