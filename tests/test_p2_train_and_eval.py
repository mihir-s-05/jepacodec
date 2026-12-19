"""Phase 2 codec trainer + frozen-LLM downstream evaluator, offline on CPU:

* ``scripts/train_p2_codec.py --dry-run-stub``: all six models (P / C / W / M / R raw / R innovation)
  on the in-memory stub cache, checkpoints, C / W sharing P's prior, Gate A (8 interventions),
  synthetic memory bench, Gate D, ``train_summary.json`` / ``.md``; plus training on a real
  ``build_p2_feature_cache.py --dry-run-stub`` cache (format compatibility).
* Bit-exact checkpoint reload.
* ``scripts/eval_p2_downstream.py --dry-run-stub``: MCQ and direct OCR with the trained
  checkpoints (every arm, exact token counts, metrics, latency accounting, bootstrap, gates) and
  ``--resume`` idempotency with a torn tail line.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


ALL_MODELS = ("p", "c", "w", "m", "r_raw", "r_innov")
EVAL_CKPTS = ("p", "m", "r_raw", "r_innov")


@pytest.fixture(scope="module")
def tm():
    return _load_script("train_p2_codec")


@pytest.fixture(scope="module")
def em():
    return _load_script("eval_p2_downstream")


@pytest.fixture(scope="module")
def train_run(tm, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("p2_train")
    assert tm.main(["--dry-run-stub", "--out-dir", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def summary(train_run: Path) -> dict[str, Any]:
    return json.loads((train_run / "train_summary.json").read_text(encoding="utf-8"))


def _ckpt_arg(train_run: Path, names=EVAL_CKPTS) -> str:
    return ",".join(f"{n}={train_run / n / 'best.pt'}" for n in names)


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------


def test_train_all_models_checkpoints(tm, train_run: Path, summary: dict[str, Any]) -> None:
    assert set(summary["models"]) == set(ALL_MODELS)
    for name in ALL_MODELS:
        for which in ("best.pt", "last.pt"):
            ck = torch.load(train_run / name / which, map_location="cpu", weights_only=False)
            assert {"model_state", "config", "kind", "cache_mode", "stream_scales", "val_metrics", "step"} <= set(ck)
            assert ck["kind"] == tm.MODEL_SPECS[name][0] and ck["cache_mode"] == tm.MODEL_SPECS[name][1]
            assert ck["stream_scales"].shape == (4,) and bool((ck["stream_scales"] > 0).all())
        model, ck = tm.load_checkpoint(train_run / name / "best.pt")
        assert not model.training and model.cfg.cache_mode == tm.MODEL_SPECS[name][1]
        vm = ck["val_metrics"]
        for cat in tm.EVAL_CATEGORIES:
            assert f"{cat}/nmse" in vm and f"{cat}/cos" in vm and f"{cat}/nmse_final" in vm and f"{cat}/nmse_ds" in vm
        assert vm["select/missing_err"] is not None and math.isfinite(vm["select/missing_err"])

    for name in ("p", "m", "r_raw", "r_innov"):
        r = summary["models"][name]
        assert r["steps_run"] == 12 and r["loss_finite"] and r["n_nonfinite_skipped"] == 0
        assert all(math.isfinite(h["loss"]) for h in r["history"])
        assert r["val_history"] and r["val_history"][-1]["step"] == 12  # --val-every 6 -> steps 6, 12
    for name in ("r_raw", "r_innov"):  # the recurrent codec learns quickly on the stub
        r = summary["models"][name]
        assert r["last_loss"] < r["first_loss"]
        phases = [h["phase"] for h in r["history"]]
        assert phases[0] == "warmup_prior_obs" and "short_rollout" in phases and phases[-1] == "full_rollout"
        assert [h["tbptt"] for h in r["history"]][-1] == 8
    assert summary["models"]["m"]["config"]["match_blocks"] >= 1  # parameter-matched to R
    assert summary["models"]["m"]["build_info"]["init_from_p"]


def test_c_and_w_share_p_prior(tm, train_run: Path, summary: dict[str, Any]) -> None:
    p_sd = torch.load(train_run / "p" / "best.pt", map_location="cpu", weights_only=False)["model_state"]
    for name in ("c", "w"):
        assert summary["models"][name]["trainable_params"] == 0 and summary["models"][name]["steps_run"] == 0
        sd = torch.load(train_run / name / "best.pt", map_location="cpu", weights_only=False)["model_state"]
        assert set(sd) == {f"prior.{k}" for k in p_sd}
        for k, v in p_sd.items():
            assert torch.equal(sd[f"prior.{k}"], v), k
    # warm start: R's peripheral prior begins from P's trained weights (then trains on)
    assert summary["models"]["r_raw"]["build_info"]["init_from_p"] == ["periph_adapter", "prior_norm", "prior_heads"]


def test_gate_a_interventions_and_verdict(tm, summary: dict[str, Any]) -> None:
    assert set(summary["gate_a"]) == {"r_raw", "r_innov"}
    for rn, ga in summary["gate_a"].items():
        assert list(ga["interventions"]) == list(tm.INTERVENTIONS) and len(tm.INTERVENTIONS) == 8
        for iv, m in ga["interventions"].items():
            assert m["overall_valid_unobserved/nmse"] is not None, (rn, iv)
            assert m["currently_observed/n"] > 0
        normal = ga["interventions"]["normal"]
        # removing the observation cache must hurt the memory categories
        assert ga["interventions"]["disable_cache"]["prev_obs_unchanged/nmse"] > normal["prev_obs_unchanged/nmse"]
        v = ga["verdict"]
        assert set(v["checks"]) == set(tm.GATE_A_TARGETS)
        assert all(c["value"] is not None and c["pass"] in (True, False) for c in v["checks"].values())
        assert v["verdict"] in ("GO", "NO-GO")
        zh = v["checks"]["zero_history_increase_prev_obs_unchanged"]["value"]
        assert zh == pytest.approx(ga["interventions"]["zero_history"]["prev_obs_unchanged/nmse"]
                                   / normal["prev_obs_unchanged/nmse"] - 1.0)
    assert set(summary["gate_b_proxy"]) == {"r_raw", "r_innov"}


def test_gate_a_verdict_unit(tm) -> None:
    base = {"prev_obs_unchanged/nmse": 1.0, "overall_valid_unobserved/nmse": 1.0, "prev_obs_moved_or_changed/nmse": 1.0}
    r = {"prev_obs_unchanged/nmse": 0.5, "overall_valid_unobserved/nmse": 0.8, "prev_obs_moved_or_changed/nmse": 1.02}
    ivs = {"normal": r, "zero_history": {**r, "prev_obs_unchanged/nmse": 0.6}}
    v = tm.gate_a_verdict("r_raw", ivs, base, {**base, "prev_obs_unchanged/nmse": 0.6})
    assert v["verdict"] == "GO"
    assert v["checks"]["prev_obs_unchanged_reduction_vs_w"]["value"] == pytest.approx(1 / 6)
    assert tm.gate_a_verdict("r_raw", ivs, base, None)["verdict"] == "INCOMPLETE"
    bad = {"normal": r, "zero_history": {**r, "prev_obs_unchanged/nmse": 0.51}}  # memory not used
    assert tm.gate_a_verdict("r_raw", bad, base, base)["verdict"] == "NO-GO"


def test_synth_bench_and_gate_d(tm, summary: dict[str, Any]) -> None:
    sb = summary["synth_bench"]
    assert sb["features"] == "standin_pixel_features" and sb["n_clips"] == 6
    assert set(sb["summary"]) == set(ALL_MODELS) | {"baseline_last_obs_copy", "baseline_global_shift_copy"}
    for name, sm in sb["summary"].items():
        assert "overall" in sm and sm["overall"]["observed"]["n_tokens"] > 0, name
    gd = summary["gate_d"]
    assert set(gd["models"]) == set(ALL_MODELS)
    for name, g in gd["models"].items():
        assert g["codec_ms_median"] > 0 and g["codec_ms_p95"] >= g["codec_ms_median"] and g["param_count"] > 0
        assert g["T"] == 16 and g["latency_pass"] is None  # latency gate only applies on CUDA
        if name in ("p", "m"):
            assert g["state_mem_mb"] == 0.0 and not g["stateful"]
        else:
            assert 0 < g["state_mem_mb"] < g["state_mem_mb_fp32"] and g["state_pass"]
    assert gd["verdict"].startswith("STATE-OK")


def test_train_summary_files(train_run: Path, summary: dict[str, Any]) -> None:
    md = (train_run / "train_summary.md").read_text(encoding="utf-8")
    for s in ("Model comparison", "Gate A", "zero_history", "oracle_prev_streams", "Synthetic memory benchmark",
              "Gate D", "GO / NO-GO", "| r_innov |"):
        assert s in md, s
    assert summary["cache"]["source"] == "in_memory_stub" and summary["cache"]["n_train"] == 8
    assert {"Gate A (r_raw)", "Gate A (r_innov)", "Gate D"} <= set(summary["verdicts"])


def test_checkpoint_reload_is_bit_exact(tm, train_run: Path, summary: dict[str, Any]) -> None:
    data = tm.make_stub_cache(seed=0)
    geo = data["geometry"]
    clips = tm.pack_clips(data["val"])
    dev = torch.device("cpu")
    batch = tm.collate([tm.clip_to_grid(c, geo["grid_h"], geo["grid_w"], dev) for c in clips[:2]])
    for name in ("p", "w", "m", "r_raw", "r_innov"):
        m1, ck1 = tm.load_checkpoint(train_run / name / "best.pt")
        m2, _ = tm.load_checkpoint(train_run / name / "best.pt")
        with torch.no_grad():
            a = tm.run_model(m1, batch, dev).reconstructed
            b = tm.run_model(m2, batch, dev).reconstructed
            c = tm.run_model(m1, batch, dev).reconstructed
        assert torch.equal(a, b) and torch.equal(a, c), name
        sd = m2.state_dict()
        assert all(torch.equal(sd[k], v) for k, v in ck1["model_state"].items())
        # the stored val metrics are reproduced by the reloaded checkpoint
        vm = tm.evaluate_model(m1, clips, data["scales"], geo, dev, 4)
        for k in ("overall_valid_unobserved/nmse", "prev_obs_unchanged/nmse", "currently_observed/nmse"):
            assert vm[k] == pytest.approx(ck1["val_metrics"][k], rel=1e-4, abs=1e-6), (name, k)


def test_train_on_built_feature_cache(tm, tmp_path: Path) -> None:
    cache_mod = _load_script("build_p2_feature_cache")
    cache = tmp_path / "cache"
    assert cache_mod.main(["--dry-run-stub", "--out-dir", str(cache)]) == 0
    out = tmp_path / "train"
    assert tm.main(["--dry-run-stub", "--cache-dir", str(cache), "--models", "w,r_innov", "--steps", "3",
                    "--val-every", "2", "--skip-gate-d", "--preload-gpu", "--out-dir", str(out)]) == 0
    s = json.loads((out / "train_summary.json").read_text(encoding="utf-8"))
    assert s["cache"]["source"] == str(cache) and s["cache"]["n_train"] == 8 and s["cache"]["n_val"] == 4
    assert s["cache"]["geometry"]["grid_h"] == 8 and s["cache"]["geometry"]["D_vis"] == 32
    assert list(s["models"]) == ["p", "w", "r_innov"]  # P is trained implicitly for W / R
    assert any("implicitly" in n for n in s["notes"])
    assert s["models"]["r_innov"]["steps_run"] == 3 and s["models"]["p"]["steps_run"] == 3
    assert s["gate_d"] is None and s["gate_a"]["r_innov"]["verdict"]["verdict"] in ("GO", "NO-GO", "INCOMPLETE")
    for n in ("p", "w", "r_innov"):
        assert (out / n / "best.pt").exists()


def test_trainer_units(tm) -> None:
    assert tm.parse_models("all") == list(ALL_MODELS)
    assert tm.parse_models("r_innov,p") == ["p", "r_innov"]
    with pytest.raises(SystemExit):
        tm.parse_models("p,q")
    args = tm.parse_args(["--dry-run-stub"])
    assert (args.steps, args.batch_size, args.warmup_steps, args.val_every, args.p_steps) == (12, 2, 2, 6, 12)
    real = tm.parse_args(["--cache-dir", "x"])
    assert (real.steps, real.batch_size, real.p_steps, real.tbptt_steps, real.lr) == (1400, 8, 400, 4, 3e-4)
    phases = [tm.curriculum_phase(s, 100, real) for s in (0, 14, 15, 39, 40, 99)]
    assert [p[0] for p in phases] == ["warmup_prior_obs"] * 2 + ["short_rollout"] * 2 + ["full_rollout"] * 2
    assert phases[0][1:] == (1, {"zero_history": True}, 0.0) and phases[2][1] == 4
    assert phases[4][1] == 8 and phases[4][3] == pytest.approx(0.10)
    assert tm.val_batches(5, 2) == [[0, 1], [2, 3, 4]] and tm.val_batches(4, 4) == [[0, 1, 2, 3]]
    a = {"select/missing_err": 1.0, "select/composite": 0.9}
    assert tm.is_better(a, None) and not tm.is_better(a, a)
    assert tm.is_better({"select/missing_err": 1.0, "select/composite": 0.8}, a)  # tie -> composite
    assert tm.is_better({"select/missing_err": 0.9, "select/composite": 5.0}, a)
    f = tm.lr_lambda_factory(10, 100)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0) and f(100) == pytest.approx(0.0, abs=1e-9)
    # scene-cut splicing keeps the frame count and resets the global shift at the cut
    data = tm.make_stub_cache(seed=1, n_train=2, n_val=1)
    geo = data["geometry"]
    x = [tm.clip_to_grid(c, geo["grid_h"], geo["grid_w"], torch.device("cpu")) for c in tm.pack_clips(data["train"])]
    sp = tm.splice_clips(x[0], x[1], 3)
    assert torch.equal(sp["teacher"][:3], x[0]["teacher"][:3]) and torch.equal(sp["teacher"][3:], x[1]["teacher"][3:])
    assert sp["shifts"][3].abs().sum() == 0 and torch.equal(sp["valid"], x[0]["valid"] & x[1]["valid"])
    # the stub cache follows the cache schema
    s0 = data["train"][0]
    T, S, Hm, Wm, D = s0["teacher_streams"].shape
    assert s0["teacher_streams"].dtype == torch.bfloat16 and s0["sparse_streams"].shape == (int(s0["obs_mask"].sum()), S, 4, D)
    assert s0["periph"].shape[:3] == (T, Hm, Wm) and s0["sobel_energy"].shape == (T, Hm * Wm // 4)


# --------------------------------------------------------------------------------------
# Downstream evaluator
# --------------------------------------------------------------------------------------


def _geometry(em, train_run: Path) -> tuple[int, int, int]:
    cfg = torch.load(train_run / "p" / "best.pt", map_location="cpu", weights_only=False)["config"]
    T, R = 8, cfg["grid_h"] * cfg["grid_w"]
    return T, R, int(round(0.25 * T * R))


@pytest.fixture(scope="module")
def mcq_run(em, train_run: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("p2_eval_mcq")
    assert em.main(["--dry-run-stub", "--checkpoints", _ckpt_arg(train_run), "--stream-ablation",
                    "--out-dir", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def direct_run(em, train_run: Path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("p2_eval_direct")
    assert em.main(["--dry-run-stub", "--direct-recognition", "--checkpoints", _ckpt_arg(train_run),
                    "--out-dir", str(out)]) == 0
    return out


def _expected_arms(names=EVAL_CKPTS) -> list[str]:
    arms = ["dense_full_4096", "rect_dense_t4", "keyframe_4_prop_4096", "raw_sparse_1024"]
    for n in names:
        arms += [f"{n}_1a_sparse_1024", f"{n}_1b_full_4096"]
    return arms


def _check_common(em, train_run: Path, recs: list[dict[str, Any]], n_items: int, arms: list[str]) -> None:
    T, R, K = _geometry(em, train_run)
    assert len(recs) == n_items * len(arms)
    assert len({(r["example_id"], r["arm"]) for r in recs}) == len(recs)
    assert {r["arm"] for r in recs} == set(arms)
    for r in recs:
        a = r["arm"]
        if a in ("raw_sparse_1024",) or "_1a_" in a:
            assert r["n_visual_tokens"] == 4 * K and r["k_regions"] == K and r["mask_hex"], a
        elif a == "rect_dense_t4":
            assert r["tokens_per_region"] == 1 and 0 < r["n_visual_tokens"] <= int(1.25 * 4 * K)
            assert r["rect_num_frames"] == 4
        else:
            assert r["n_visual_tokens"] == 4 * T * R, a
        assert r["num_streams"] == 4 and r["llm_ms"] > 0
        if r["stage"] in ("1A", "1B"):
            assert r["codec_ms"] > 0 and r["periph_ms"] > 0 and r["sensor_ms"] > 0 and r["sparse_vit_ms"] > 0
            assert r["dense_vit_ms"] == 0.0  # codec arms never pay for the dense teacher
            assert r["frontend_ms"] == pytest.approx(r["periph_ms"] + r["sensor_ms"] + r["sparse_vit_ms"] + r["codec_ms"])
        elif a == "raw_sparse_1024":
            assert r["codec_ms"] == 0.0 and r["periph_ms"] == 0.0
            assert r["frontend_ms"] == pytest.approx(r["sensor_ms"] + r["sparse_vit_ms"])
        elif a == "dense_full_4096":
            assert r["dense_vit_ms"] > 0 and r["frontend_ms"] == pytest.approx(r["dense_vit_ms"])
        elif a == "keyframe_4_prop_4096":
            assert r["keyframe_vit_ms"] > 0 and r["keyframes"] == [0, 2, 4, 6]


def test_eval_mcq_all_arms(em, train_run: Path, mcq_run: Path) -> None:
    recs = _read_jsonl(mcq_run / "downstream_records.jsonl")
    arms = _expected_arms() + ["r_innov_1a_final_only", "r_innov_1a_ds_only"]
    _check_common(em, train_run, recs, 4, arms)
    for r in recs:
        assert r["eval_method"] == "mcq_loglik" and r["scoring_protocol"] == "answer_colon_space"
        assert r["correct"] in (0, 1) and r["correct"] == int(r["pred_idx"] == r["answer_idx"])
        assert math.isfinite(r["cand_nll"]) and r["cand_nll"] >= 0 and math.isfinite(r["margin"])
        assert len(r["logprobs"]) in (2, 4) and sum(math.exp(v) for v in r["logprobs"]) == pytest.approx(1.0)
    by = {(r["example_id"], r["arm"]): r for r in recs}
    # stream ablations mix the repaired and raw streams: they bracket the full 1A arm
    feat = by[(recs[0]["example_id"], "r_innov_1a_sparse_1024")]
    assert feat["feat_cos_1a"] and len(feat["feat_cos_1b_unobs"]) == 4
    s = json.loads((mcq_run / "downstream_summary.json").read_text(encoding="utf-8"))
    assert not s["direct_recognition"] and s["scoring_protocol"] == "answer_colon_space"
    assert s["n_records"] == len(recs) and s["n_new_records"] == len(recs) and s["ablation_checkpoint"] == "r_innov"
    assert {c["source"] for c in s["checkpoints"].values()} == {str(train_run / n / "best.pt") for n in EVAL_CKPTS}
    comps = {(c["a"], c["b"], c["metric"]): c for c in s["comparisons"]}
    for n in EVAL_CKPTS:
        for b in ("raw_sparse_1024", "rect_dense_t4"):
            assert (f"{n}_1a_sparse_1024", b, "correct") in comps
        for b in ("raw_sparse_1024", "rect_dense_t4", "keyframe_4_prop_4096", "dense_full_4096"):
            assert (f"{n}_1b_full_4096", b, "correct") in comps
    for n in ("p", "r_raw", "r_innov"):
        assert (f"{n}_1b_full_4096", "m_1b_full_4096", "correct") in comps
    for c in s["comparisons"]:
        assert c["ci95_lo"] <= c["diff"] + 1e-9 and c["diff"] <= c["ci95_hi"] + 1e-9
        assert c["n_boot"] == 200 and c["n_videos"] == 2 and c["n_questions"] == 4 and 0 <= c["p_le_0"] <= 1
        assert c["diff"] == pytest.approx(c["mean_a"] - c["mean_b"])
    g = s["gates"]
    assert g["primary_metric"] == "correct" and set(g["gate_b"]) == set(EVAL_CKPTS)
    for n in EVAL_CKPTS:
        assert g["gate_b"][n]["verdict"] in ("PASS", "TREND", "FAIL")
        assert g["gate_c"][n]["verdict"] in ("PASS", "TREND", "FAIL")
        assert g["gate_d"][n]["verdict"] == "N/A (cpu)" and g["gate_d"][n]["codec_ms_median"] > 0
    md = (mcq_run / "downstream_summary.md").read_text(encoding="utf-8")
    assert "Paired video-clustered bootstrap" in md and "Gate B" in md and "r_raw_1b_full_4096" in md


def test_eval_direct_ocr_all_arms(em, train_run: Path, direct_run: Path) -> None:
    p15 = _load_script("run_p15_suite")
    recs = _read_jsonl(direct_run / "downstream_records.jsonl")
    _check_common(em, train_run, recs, 4, _expected_arms())
    for r in recs:
        assert r["eval_method"] == "containment_match" and isinstance(r["pred_text"], str) and r["answer_text"]
        assert r["boundary_correct"] == int(p15.boundary_containment_match(r["answer_text"], r["pred_text"]))
        assert r["unicode_exact"] == int(p15.unicode_exact_match(r["answer_text"], r["pred_text"]))
        assert r["correct"] == int(p15.containment_match(r["answer_text"], r["pred_text"]))
        assert r["char_edit_sim"] == pytest.approx(p15.char_edit_similarity(r["answer_text"], r["pred_text"]))
        assert 0.0 <= r["char_edit_sim"] <= 1.0 and r["num_generated_tokens"] >= 1 and r["hit_max_tokens"] is False
    s = json.loads((direct_run / "downstream_summary.json").read_text(encoding="utf-8"))
    assert s["direct_recognition"] and s["gates"]["primary_metric"] == "boundary_correct"
    metrics = {c["metric"] for c in s["comparisons"]}
    assert metrics == {"boundary_correct", "correct", "unicode_exact", "char_edit_sim"}
    row = {r["arm"]: r for r in s["arms"]}["r_raw_1a_sparse_1024"]
    assert {"boundary_correct", "unicode_exact", "char_edit_sim"} <= set(row)
    assert "direct OCR" in (direct_run / "downstream_summary.md").read_text(encoding="utf-8")


def test_eval_resume_is_idempotent(em, train_run: Path, tmp_path: Path) -> None:
    out = tmp_path / "resume"
    argv = ["--dry-run-stub", "--checkpoints", _ckpt_arg(train_run, ("m", "r_raw")), "--arms",
            "raw_sparse_1024,m_1b_full_4096,r_raw_1a_sparse_1024,r_raw_1b_full_4096", "--out-dir", str(out)]
    assert em.main(argv) == 0
    path = out / "downstream_records.jsonl"
    orig = _read_jsonl(path)
    assert len(orig) == 4 * 4
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n" + '{"example_id": "synthetic:p2f_cuts_00:0", "arm": "raw_sp',
                    encoding="utf-8")
    assert em.main(argv + ["--resume"]) == 0
    first = _read_jsonl(path)
    assert len(first) == len(orig)
    keys = [(r["example_id"], r["arm"]) for r in first]
    assert len(set(keys)) == len(keys) and set(keys) == {(r["example_id"], r["arm"]) for r in orig}
    assert first[: len(orig) - 2] == orig[:-2]  # reused records are kept verbatim
    regen = {(r["example_id"], r["arm"]): r for r in first[len(orig) - 2:]}
    for r in orig[-2:]:  # regenerated records reproduce everything but the timings
        new = regen[(r["example_id"], r["arm"])]
        assert {k: v for k, v in new.items() if not k.endswith("_ms")} == {k: v for k, v in r.items() if not k.endswith("_ms")}
    s1 = json.loads((out / "downstream_summary.json").read_text(encoding="utf-8"))
    assert (s1["n_new_records"], s1["n_reused_records"]) == (2, len(orig) - 2)
    assert em.main(argv + ["--resume"]) == 0
    second = _read_jsonl(path)
    assert second == first
    s2 = json.loads((out / "downstream_summary.json").read_text(encoding="utf-8"))
    assert (s2["n_new_records"], s2["n_reused_records"], s2["n_records"]) == (0, len(orig), len(orig))


def test_eval_units(em, tmp_path: Path) -> None:
    man = tmp_path / "m.jsonl"
    rows = [
        {"example_id": "a", "video_id": "v1", "question": "q?", "choices": ["x", "y"], "answer_idx": 1},
        {"example_id": "b", "video_id": "v1", "question": "read it", "answer_text": "AB12", "eval_method": "containment_match",
         "metadata": {"answer_alternatives": ["AB 12"]}},
        {"example_id": "c", "video_id": "v2", "question": "q?", "choices": ["x", "y"], "answer_idx": 5},  # invalid MCQ
    ]
    man.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items = em.load_manifest_items(man)
    assert [(i.example_id, i.direct) for i in items] == [("a", False), ("b", True)]
    assert items[1].answers == ["AB12", "AB 12"]
    assert all(i.direct for i in em.load_manifest_items(man, force_direct=True))
    assert em.parse_checkpoints("p=a.pt, r_raw=b.pt") == [("p", "a.pt"), ("r_raw", "b.pt")]
    with pytest.raises(SystemExit):
        em.parse_checkpoints("p")
    args = em.parse_args(["--dry-run-stub"])
    assert (args.max_examples, args.num_frames, args.n_boot, args.grid, args.native_size) == (4, 8, 200, 8, 128)
    arms, abl = em.resolve_arms(args, ["m", "r_raw"])
    assert arms[:4] == list(em.BASE_ARMS) and "r_raw_1b_full_4096" in arms and abl is None
    args.stream_ablation = True
    arms, abl = em.resolve_arms(args, ["m", "r_raw"])
    assert abl == "r_raw" and arms[-2:] == ["r_raw_1a_final_only", "r_raw_1a_ds_only"]
    args.arms = "raw_sparse_1024,bogus"
    with pytest.raises(SystemExit):
        em.resolve_arms(args, ["m"])
    assert em._ckpt_of_arm("r_raw_1b_full_4096", ["r", "r_raw"]) == "r_raw"
    c = {"diff": 0.1, "ci95_lo": 0.02, "ci95_hi": 0.2}
    assert em.classify(c) == "PASS" and em.classify({**c, "ci95_lo": -0.1}) == "TREND"
    assert em.classify({**c, "diff": -0.1, "ci95_lo": -0.2}) == "FAIL" and em.classify(None) == "N/A"
    # synthetic direct items name the gold code in the question (with a distractor)
    d = em.synthetic_direct_items(4, 0, 8, 128, 8)
    assert len(d) == 4 and all(it.direct and it.answer_text and it.answer_text in it.question for it in d)


def test_eval_rejects_mismatched_checkpoint(em, tm, tmp_path: Path) -> None:
    from jepacodec.codec import CodecConfig, build_codec

    cfg = CodecConfig(vis_dim=16, periph_dim=16, grid_h=8, grid_w=8, native_size=128, hidden_dim=32, obs_proj_dim=8)
    tm.save_checkpoint(tmp_path / "bad.pt", build_codec("p", cfg), "p", cfg, torch.ones(4), None, 0)
    with pytest.raises(SystemExit, match="does not match"):
        em.main(["--dry-run-stub", "--checkpoints", f"p={tmp_path / 'bad.pt'}", "--stub-dim", "32",
                 "--max-examples", "1", "--arms", "raw_sparse_1024,p_1a_sparse_1024", "--out-dir", str(tmp_path / "o")])
