"""Tests for the dashboard's data layer (evaluation/runs.py) and describe() in labels.py.

Everything here is plain pandas, so no Streamlit is needed.
"""

import json

import pytest

from evaluation.labels import describe, method_label
from evaluation.runs import (
    add_deltas, curves_frame, filter_options, group_recipes, load_runs, setting_diff,
)

CFG = {"vocab_size": 50257, "block_size": 256, "n_embd": 384, "n_layer": 6, "n_head": 6}


def rec(name, ppl, config=None, train=None, curve=None, **metrics):
    r = {
        "name": name,
        "config": {**CFG, **(config or {})},
        "train": {"learning_rate": 3e-4, **(train or {})},
        "ppl": ppl, "param": 49_394_833, "inf_mem_mb": 2070, "train_mem_mb": 7639, "tps": 116_900,
        "train_min": 17.0,
    }
    r.update(metrics)
    if curve is not None:
        r["curve"] = curve
    return r


@pytest.fixture
def results(tmp_path):
    rows = [
        rec("baseline_1", 6.80),
        rec("baseline_2", 6.82),
        rec("rmsnorm", 6.815, {"norm": "rmsnorm"}, param=49_390_225),
        rec("lr1e-3", 355.0, train={"learning_rate": 1e-3}),
        rec("warmup", 6.043, train={"learning_rate": 1e-3, "warmup_iters": 200}),
        rec("gqa", 7.096, {"n_kv_head": 2}, param=48_210_001, tps=115_600,
            curve=[{"step": 0, "train": 10.9, "val": 10.9}, {"step": 500, "train": 3.3, "val": 3.2}]),
        {"name": "baseline_char", "config": {"vocab_size": 65, "n_head": 4}, "train": None, "ppl": 4.5},
    ]
    path = tmp_path / "results.jsonl"
    # a blank line in the middle, like a hand-edited file
    lines = [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n", encoding="utf-8")
    return path


# ---------- describe() and new labels ----------

def test_describe_baseline_defaults_for_old_records():
    d = describe({"config": CFG, "train": {"learning_rate": 3e-4}})
    assert d == {"tokenizer": "GPT-2", "norm": "LayerNorm", "lr": "3e-4", "warmup": "off",
                 "clip": "off", "attention": "Multi-head", "pos": "Learned"}


@pytest.mark.parametrize("n_kv, expected", [(None, "Multi-head"), (6, "Multi-head"), (1, "MQA"), (2, "GQA 2 kv heads")])
def test_describe_attention(n_kv, expected):
    assert describe({"config": {**CFG, "n_kv_head": n_kv}})["attention"] == expected


def test_rope_label_and_describe():
    r = {"config": {**CFG, "pos": "rope"}, "train": {"learning_rate": 3e-4}}
    assert method_label(r) == "RoPE"
    assert describe(r)["pos"] == "RoPE"


def test_n_kv_equal_to_n_head_is_still_baseline():
    assert method_label({"config": {**CFG, "n_kv_head": 6}}) == "Baseline"


# ---------- load_runs ----------

def test_load_runs_skips_blank_lines_and_flags(results):
    runs = load_runs(results)
    assert len(runs) == 7
    char = runs[runs["name"] == "baseline_char"].iloc[0]
    assert not char["comparable"]
    assert runs[runs["name"] == "lr1e-3"].iloc[0]["stalled"]
    assert not runs[runs["name"] == "warmup"].iloc[0]["stalled"]


# ---------- group_recipes ----------

def test_identical_runs_merge_into_one_recipe(results):
    recipes = group_recipes(load_runs(results))
    base = recipes[recipes["recipe"] == "Baseline"].iloc[0]
    assert base["runs"] == 2
    assert base["ppl"] == pytest.approx(6.81)
    assert base["run_names"] == ["baseline_1", "baseline_2"]
    assert recipes["recipe"].is_unique


def test_curve_kept_only_where_saved(results):
    recipes = group_recipes(load_runs(results)).set_index("recipe")
    assert recipes.loc["GQA 2 kv heads", "curve"][1]["step"] == 500
    assert recipes.loc["Baseline", "curve"] is None


# ---------- add_deltas ----------

def test_deltas_against_reference(results):
    recipes = add_deltas(group_recipes(load_runs(results)), "Baseline").set_index("recipe")
    assert recipes.loc["Baseline", "d_ppl"] == pytest.approx(0)
    assert recipes.loc["GQA 2 kv heads", "d_ppl"] == pytest.approx((7.096 - 6.81) / 6.81 * 100)
    assert recipes.loc["GQA 2 kv heads", "d_param"] < 0


def test_deltas_change_with_reference(results):
    recipes = add_deltas(group_recipes(load_runs(results)), "lr 1e-3 + warmup 200").set_index("recipe")
    assert recipes.loc["lr 1e-3 + warmup 200", "d_ppl"] == pytest.approx(0)
    assert recipes.loc["Baseline", "d_ppl"] > 0


def test_unknown_reference_gives_no_deltas(results):
    recipes = add_deltas(group_recipes(load_runs(results)), "not a recipe")
    assert recipes["d_ppl"].isna().all()


# ---------- setting_diff / filter_options / curves_frame ----------

def test_setting_diff_lists_only_changes(results):
    recipes = group_recipes(load_runs(results)).set_index("recipe", drop=False)
    diff = setting_diff(recipes.loc["Baseline"], recipes.loc["lr 1e-3 + warmup 200"])
    assert diff == [("Learning rate", "3e-4", "1e-3"), ("Warmup", "off", "200")]
    assert setting_diff(recipes.loc["Baseline"], recipes.loc["Baseline"]) == []


def test_filter_options_only_settings_that_vary(results):
    runs = load_runs(results)
    opts = filter_options(group_recipes(runs[runs["comparable"]]))
    assert set(opts) == {"norm", "lr", "warmup", "attention"}  # clip and pos never change here
    assert opts["norm"] == ["LayerNorm", "RMSNorm"]


def test_curves_frame_long_format(results):
    frame = curves_frame(group_recipes(load_runs(results)))
    assert list(frame.columns) == ["recipe", "step", "split", "loss"]
    assert len(frame) == 4  # 2 points x (train, val), only GQA has a curve
    assert set(frame["recipe"]) == {"GQA 2 kv heads"}
