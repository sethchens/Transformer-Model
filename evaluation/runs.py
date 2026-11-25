"""Read results.jsonl and organise it for the dashboard.

Runs are grouped into recipes: runs whose settings give the same method label
(for example the three identical baseline runs) collapse into one row with a
run count. Everything here is plain pandas so it can be tested without Streamlit.
"""

import json
from pathlib import Path

import pandas as pd

from evaluation.labels import describe, method_label

STALLED_PPL = 50  # a run this far above the baseline never really learned

# setting key -> label shown in the UI (order = order of the filter rows)
SETTINGS = {
    "norm": "Norm",
    "lr": "Learning rate",
    "warmup": "Warmup",
    "clip": "Grad clip",
    "attention": "Attention",
    "pos": "Position",
}

METRICS = ["ppl", "param", "inf_mem_mb", "train_mem_mb", "tps", "train_min"]


def load_runs(path):
    """One row per run, with its label, settings, and comparability."""
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        row = {
            "name": r.get("name"),
            "recipe": method_label(r),
            "timestamp": r.get("timestamp"),
            "curve": r.get("curve"),
        }
        row.update(describe(r))
        for m in METRICS:
            row[m] = r.get(m)
        records.append(row)
    df = pd.DataFrame(records)
    df["comparable"] = df["tokenizer"] == "GPT-2"
    df["stalled"] = df["ppl"] > STALLED_PPL
    return df


def group_recipes(runs):
    """Collapse runs with the same recipe into one row (metric means, run count)."""
    rows = []
    for recipe, g in runs.groupby("recipe", sort=False):
        first = g.iloc[0]
        row = {"recipe": recipe, "runs": len(g), "run_names": list(g["name"])}
        for key in SETTINGS:
            row[key] = first[key]
        for m in METRICS:
            vals = g[m].dropna()
            row[m] = float(vals.mean()) if len(vals) else None
        row["comparable"] = bool(first["comparable"])
        row["stalled"] = bool(row["ppl"] is not None and row["ppl"] > STALLED_PPL)
        # newest run that saved a loss curve
        with_curve = g[g["curve"].map(lambda c: isinstance(c, list) and len(c) > 0)]
        row["curve"] = with_curve.iloc[-1]["curve"] if len(with_curve) else None
        rows.append(row)
    return pd.DataFrame(rows)


def add_deltas(recipes, reference):
    """Percent change of each metric against the reference recipe (None if missing)."""
    ref = recipes[recipes["recipe"] == reference]
    out = recipes.copy()
    for m in ["ppl", "param", "inf_mem_mb", "train_mem_mb", "tps"]:
        base = ref[m].iloc[0] if len(ref) else None
        out[f"d_{m}"] = [
            None if (v is None or base in (None, 0) or pd.isna(v)) else (v - base) / base * 100
            for v in out[m]
        ]
    return out


def setting_diff(a, b):
    """Settings that differ between two recipe rows: [(label, a_value, b_value)]."""
    return [(label, a[key], b[key]) for key, label in SETTINGS.items() if a[key] != b[key]]


def filter_options(recipes):
    """For each setting, the values present (only settings that actually vary)."""
    out = {}
    for key in SETTINGS:
        values = sorted(recipes[key].dropna().unique().tolist(), key=str)
        if len(values) > 1:
            out[key] = values
    return out


def curves_frame(recipes):
    """Long-format table of loss curves for charting: recipe, step, split, loss."""
    rows = []
    for _, r in recipes.iterrows():
        if not isinstance(r["curve"], list):
            continue
        for p in r["curve"]:
            rows.append({"recipe": r["recipe"], "step": p["step"], "split": "val", "loss": p["val"]})
            rows.append({"recipe": r["recipe"], "step": p["step"], "split": "train", "loss": p["train"]})
    return pd.DataFrame(rows, columns=["recipe", "step", "split", "loss"])
