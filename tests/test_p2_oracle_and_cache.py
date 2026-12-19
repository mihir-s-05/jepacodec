"""Phase 2 data + diagnostics, offline on CPU:

* ``jepacodec.codec.synth_memory_bench``: all 6 reviewer scenarios (shapes, glyph contrast, exact
  categories, forced 1/2/4/8-frame gaps, pan + fixed subtitle) and stale-persistence scoring.
* ``scripts/run_p2_phase_a_oracle.py --dry-run-stub``: every oracle / copy arm + PCA spectrum.
* ``scripts/build_p2_feature_cache.py --dry-run-stub``: BF16 schema, shapes, train-only stream
  scales, video-disjoint split (holdout leaking into a prior manifest is excluded), ``--resume``.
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


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bench():
    try:
        from jepacodec.codec import synth_memory_bench as smb  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - sibling codec modules mid-edit: load the file directly
        smb = _load_file("_p2_synth_memory_bench", ROOT / "src" / "jepacodec" / "codec" / "synth_memory_bench.py")
    return smb


smb = _load_bench()


@pytest.fixture(scope="module")
def suite():
    return smb.generate_synth_memory_suite(seed=0, T=16, size=128, grid_h=8, grid_w=8, clips_per_scenario=2)


def _by(suite, scenario: str):
    return [c for c in suite if c.scenario == scenario]


def _token_masks(c):
    gh, gw = c.grid_hw
    T, Hm, Wm = c.category_grid.shape
    valid = smb.region_obs_to_token_mask(c.valid_mask.view(1, -1), gh, gw)[0].expand(T, Hm, Wm)
    target = smb.region_obs_to_token_mask(c.target_region_mask, gh, gw) & valid
    return valid, target


# --------------------------------------------------------------------------------------
# 1. Synthetic memory benchmark
# --------------------------------------------------------------------------------------


def test_bitmap_font_is_complete_and_distinct() -> None:
    glyphs = {}
    for ch in smb.ALPHABET:
        m = smb.render_text_mask(ch)
        assert m.shape == (7, 5) and m.dtype == torch.bool and bool(m.any())
        glyphs[ch] = m
    keys = list(glyphs)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            assert not torch.equal(glyphs[a], glyphs[b]), (a, b)
    m = smb.render_text_mask("A1Z", scale=3)
    assert m.shape == (21, (3 * 6 - 1) * 3)
    with pytest.raises(ValueError):
        smb.render_text_mask("a#")


def test_suite_shapes_and_contrast(suite) -> None:
    assert len(suite) == 2 * len(smb.SCENARIOS)
    assert {c.scenario for c in suite} == set(smb.SCENARIOS)
    assert len({c.clip_id for c in suite}) == len(suite)
    for c in suite:
        T, R = 16, 64
        assert c.frames.shape == (T, 3, 128, 128) and c.frames.dtype == torch.float32
        assert float(c.frames.min()) >= 0.0 and float(c.frames.max()) <= 1.0
        assert c.timestamps_sec.shape == (T,) and bool((c.timestamps_sec.diff() > 0).all())
        assert c.valid_mask.shape == (R,) and c.valid_mask.dtype == torch.bool
        assert c.obs_mask.shape == (T, R) and c.obs_mask.dtype == torch.bool
        assert c.target_region_mask.shape == (T, R) and bool(c.target_region_mask.any())
        assert c.category_grid.shape == (T, 16, 16) and c.category_grid.dtype == torch.int64
        assert set(c.category_grid.unique().tolist()) <= set(smb.CATEGORY_NAMES)
        assert not bool((c.obs_mask & ~c.valid_mask.view(1, -1)).any())  # never observes padding
        assert bool(c.obs_mask[0, c.valid_mask].sum() > 0)
        if c.metadata["letterbox"]:
            assert int(c.valid_mask.sum()) == 48 and float(c.frames[:, :, :16].abs().max()) == 0.0
        # high-contrast glyph overlay where the target is visible
        t_vis = 1
        regs = c.target_region_mask[t_vis].nonzero().flatten().tolist()
        assert regs
        px = torch.stack([c.frames[t_vis, :, (r // 8) * 16:(r // 8 + 1) * 16, (r % 8) * 16:(r % 8 + 1) * 16]
                          for r in regs])
        luma = px.mean(1)
        assert float(luma.max() - luma.min()) > 0.8
        assert float((luma < 0.15).float().mean()) > 0.02 and float((luma > 0.85).float().mean()) > 0.02
        # observed tokens are exactly the tokens of observed regions
        obs_tok = smb.region_obs_to_token_mask(c.obs_mask, 8, 8)
        assert torch.equal(obs_tok, c.category_grid == smb.CAT_OBSERVED)


def test_persistent_text_forced_gaps(suite) -> None:
    for c in _by(suite, "persistent_text"):
        signs = c.metadata["signs"]
        assert sorted(s["gap"] for s in signs) == [1, 2, 4, 8]
        _, target = _token_masks(c)
        for s in signs:
            obs_frames = [t for t in range(16) if bool(c.obs_mask[t, s["regions"]].all())]
            assert obs_frames == s["obs_frames"]
            assert not bool(c.obs_mask[:, s["regions"]].any(dim=1)[[t for t in range(16) if t not in obs_frames]].any())
            runs = [b - a - 1 for a, b in zip(obs_frames, obs_frames[1:])]
            assert runs and all(r == s["gap"] for r in runs)
        cats = c.category_grid[target & (c.category_grid != smb.CAT_OBSERVED)]
        # before the first observation (frame 0) the text is NEVER_OBS, afterwards always PREV_UNCHANGED
        assert set(cats.unique().tolist()) <= {smb.CAT_PREV_UNCHANGED, smb.CAT_NEVER_OBS}
        assert int((c.category_grid[1:][target[1:]] == smb.CAT_NEVER_OBS).sum()) == 0
        ages = c.metadata["staleness_age"][(c.category_grid == smb.CAT_PREV_UNCHANGED) & target]
        assert {1, 2, 4, 8} <= set(ages.unique().tolist())


def test_single_char_change_categories(suite) -> None:
    for c in _by(suite, "single_char_change"):
        m = c.metadata
        before, after = m["text_before"], m["text_after"]
        assert len(before) == len(after) and sum(a != b for a, b in zip(before, after)) == 1
        change, gap = m["change_frame"], m["unobserved_gap"]
        assert change == 8 and 2 <= gap <= 4
        regs = m["regions"]
        assert all(not bool(c.obs_mask[t, regs].any()) for t in range(change, change + gap))
        assert bool(c.obs_mask[change - 1, regs].all()) and bool(c.obs_mask[1, regs].all())
        _, target = _token_masks(c)
        changed = (c.category_grid == smb.CAT_PREV_CHANGED) & target
        assert int(changed[:change].sum()) == 0
        assert int(changed[change:change + gap].sum()) > 0
        # only the token columns of the edited glyph change; the rest of the sign is unchanged
        win = c.category_grid[change:change + gap][target[change:change + gap]]
        assert int((win == smb.CAT_PREV_UNCHANGED).sum()) > 0 and int((win == smb.CAT_PREV_CHANGED).sum()) > 0
        n_cols = int(changed[change].any(dim=0).any(dim=0).sum())
        assert 1 <= n_cols <= 2  # a single 5x7 glyph covers at most 2 token columns


def test_moving_sign_crosses_region_boundaries(suite) -> None:
    vels = set()
    for c in _by(suite, "moving_sign"):
        m = c.metadata
        vx, vy = m["velocity_tokens"]
        vels.add(vx)
        pos = m["sign_positions_tok"]
        moving = m["moving_frames"]
        assert len(moving) >= 3
        for t in moving:
            assert pos[t][1] - pos[t - 1][1] == vx and pos[t][0] - pos[t - 1][0] == vy
            assert m["object_shift_px"][t][0] == vx * m["token_px"]
            assert not bool(c.obs_mask[t, c.target_region_mask[t]].any())  # forced unobserved while moving
        regions_seen = {tuple(c.target_region_mask[t].nonzero().flatten().tolist()) for t in moving}
        assert len(regions_seen) >= 2  # crosses macro-region boundaries
        _, target = _token_masks(c)
        moved = (c.category_grid == smb.CAT_PREV_MOVED) & target
        assert all(int(moved[t].sum()) > 0 for t in moving)
    assert vels == {1, 2}


def test_disappearing_overlay_invalidates(suite) -> None:
    for c in _by(suite, "disappearing_overlay"):
        m = c.metadata
        change, gap, regs = m["change_frame"], m["unobserved_gap"], m["regions"]
        assert m["text_after"] == ""
        _, target = _token_masks(c)
        assert int(((c.category_grid == smb.CAT_PREV_CHANGED) & target)[change:change + gap].sum()) > 0
        assert int(((c.category_grid == smb.CAT_PREV_CHANGED) & target)[:change].sum()) == 0
        r = regs[0]
        y, x = (r // 8) * 16, (r % 8) * 16
        before = c.frames[change - 1, :, y:y + 16, x:x + 16].mean(0)
        after = c.frames[change, :, y:y + 16, x:x + 16].mean(0)
        assert float(before.max() - before.min()) > 0.8 and float(after.max() - after.min()) < 0.7


def test_pan_with_fixed_subtitle(suite) -> None:
    for c in _by(suite, "pan_with_fixed_subtitle"):
        m = c.metadata
        dx, dy = m["pan_tokens_per_frame"]
        tp = m["token_px"]
        assert m["gt_shift_px"][0] == [0.0, 0.0] and all(s == [dx * tp, dy * tp] for s in m["gt_shift_px"][1:])
        sub = m["subtitle_regions"]
        rows = sorted({r // 8 for r in sub})
        y0, y1 = rows[0] * 16, (rows[-1] + 1) * 16
        # subtitle bar pixels are screen-fixed
        assert torch.equal(c.frames[3, :, y0:y1, 16:112], c.frames[9, :, y0:y1, 16:112])
        # background moved by exactly (dx, dy) tokens between consecutive frames
        v0 = 16 if m["letterbox"] else 0
        a = c.frames[4, :, v0 + dy * tp: y0 - 8, dx * tp:]
        b = c.frames[3, :, v0: y0 - 8 - dy * tp, : 128 - dx * tp]
        assert torch.equal(a, b)
        valid, target = _token_masks(c)
        unobs = valid & (c.category_grid != smb.CAT_OBSERVED)
        sub_cats = c.category_grid[target & unobs & (torch.arange(16).view(16, 1, 1) >= 2)]
        assert sub_cats.numel() > 0 and bool((sub_cats == smb.CAT_PREV_UNCHANGED).all())
        bg = unobs & ~target
        assert int((c.category_grid[bg] == smb.CAT_PREV_MOVED).sum()) > 0.5 * int(bg[2:].sum())
        assert int((c.category_grid[bg] == smb.CAT_PREV_UNCHANGED).sum()) == 0


def test_scene_cut_similar_text(suite) -> None:
    for c in _by(suite, "scene_cut_similar_text"):
        m = c.metadata
        cut = m["cut_frame"]
        assert cut == 8 and m["text_before"] != m["text_after"] and len(m["text_after"]) == len(m["text_before"])
        valid, target = _token_masks(c)
        post = c.category_grid == smb.CAT_POST_CUT
        assert int(post[:cut].sum()) == 0 and int((post & valid)[cut:].sum()) > 0
        assert int((post & target)[cut].sum()) > 0  # the same-location code after the cut
        # unrelated background: a large global pixel change at the cut, none just before
        assert float((c.frames[cut] - c.frames[cut - 1]).abs().mean()) > 0.08
        assert float((c.frames[cut - 1] - c.frames[cut - 2]).abs().mean()) == 0.0


def test_category_grid_is_resolution_invariant() -> None:
    a = smb.generate_synth_memory_clip("moving_sign", 0, T=12, size=128)
    b = smb.generate_synth_memory_clip("moving_sign", 0, T=12, size=512)
    assert b.frames.shape == (12, 3, 512, 512) and b.metadata["glyph_scale"] == 5
    assert torch.equal(a.category_grid, b.category_grid) and torch.equal(a.obs_mask, b.obs_mask)


def test_stale_persistence_scoring(suite) -> None:
    for scen in ("single_char_change", "scene_cut_similar_text"):
        for c in _by(suite, scen):
            tgt = smb.pixel_token_features(c, dim=32, num_streams=4)
            assert tgt.shape == (16, 4, 16, 16, 32)
            old = smb.last_observation_copy(tgt, c)
            r_old = smb.evaluate_synth_memory_reconstruction(old, tgt, c)
            r_new = smb.evaluate_synth_memory_reconstruction(tgt, tgt, c)
            assert r_old["stale_persistence"]["n_tokens"] > 0
            assert r_old["stale_persistence"]["rate"] >= 0.95
            assert r_new["stale_persistence"]["rate"] == 0.0
            assert abs(r_new["categories"]["observed"]["cos"] - 1.0) < 1e-5
            assert r_new["categories"]["observed"]["nl2"] < 1e-5
            key = "changed" if scen == "single_char_change" else "post_cut"
            assert r_new[key]["n_tokens"] > 0 and r_old[key]["cos"] < 0.99
            # explicit stale reference == default
            r_exp = smb.evaluate_synth_memory_reconstruction(old, tgt, c, stale_ref_streams=old)
            assert r_exp["stale_persistence"]["rate"] == r_old["stale_persistence"]["rate"]


def test_evaluation_metrics_and_copy_baselines(suite) -> None:
    results = {"identity": [], "global": []}
    for c in suite:
        tgt = smb.pixel_token_features(c)
        r = smb.evaluate_synth_memory_reconstruction(smb.last_observation_copy(tgt, c), tgt, c)
        for k in ("persistent_gap_1", "persistent_gap_2", "persistent_gap_4", "persistent_gap_8", "changed", "moved",
                  "post_cut", "stale_persistence", "categories", "target_categories"):
            assert k in r
        results["identity"].append(r)
        results["global"].append(smb.evaluate_synth_memory_reconstruction(smb.global_shift_copy(tgt, c), tgt, c))
    idn = smb.summarize_synth_memory_results(results["identity"])
    glb = smb.summarize_synth_memory_results(results["global"])
    for g in ("persistent_gap_1", "persistent_gap_2", "persistent_gap_4", "persistent_gap_8"):
        assert idn["persistent_text"][g]["n_tokens"] > 0 and idn["persistent_text"][g]["cos"] > 0.999
    # Level-0 identity keeps the fixed subtitle; Level-1 global pan recovers the moving background
    pan_i, pan_g = idn["pan_with_fixed_subtitle"], glb["pan_with_fixed_subtitle"]
    assert pan_i["prev_unchanged"]["cos"] > 0.999 > pan_g["prev_unchanged"]["cos"]
    assert pan_g["prev_moved"]["cos"] > pan_i["prev_moved"]["cos"] + 0.1
    assert idn["overall"]["stale_persistence"] is not None and idn["overall"]["stale_persistence"] > 0.9
    desc = smb.describe_synth_memory_suite(suite)
    assert set(desc) == set(smb.SCENARIOS)
    assert desc["moving_sign"]["target_categories"]["prev_moved"] > 0
    assert desc["scene_cut_similar_text"]["categories"]["post_cut"] > 0
    with pytest.raises(ValueError):
        smb.evaluate_synth_memory_reconstruction(torch.zeros(16, 4, 8, 8, 4), torch.zeros(16, 4, 8, 8, 4), suite[0])


# --------------------------------------------------------------------------------------
# 2. Phase A oracle
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def oracle():
    return _load_file("_script_run_p2_phase_a_oracle", ROOT / "scripts" / "run_p2_phase_a_oracle.py")


@pytest.fixture(scope="module")
def oracle_run(oracle, tmp_path_factory):
    out = tmp_path_factory.mktemp("p2a")
    assert oracle.main(["--dry-run-stub", "--n-boot", "50", "--out-dir", str(out), "--native-video-mode"]) == 0
    return out


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_oracle_dry_run_all_arms(oracle, oracle_run: Path) -> None:
    recs = _read_jsonl(oracle_run / "phase_a_records.jsonl")
    summary = json.loads((oracle_run / "phase_a_summary.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    T, K = cfg["num_frames"], cfg["k_regions"]
    assert (T, K) == (8, 128) and cfg["keyframes"] == [0, 2, 4, 6]
    expected = set(oracle.ALL_ARMS) | set(oracle.ARMS_NV)
    assert len(oracle.ALL_ARMS) == 13 and set(r["arm"] for r in recs) == expected
    n_ex = summary["n_examples"]
    assert n_ex == 4 and len(recs) == n_ex * len(expected)
    rows = {r["arm"]: r for r in summary["arms"]}
    assert set(rows) == expected
    for arm in oracle.ARMS_1A:
        assert rows[arm]["tokens"] == K * 4 and rows[arm]["group"] == "1A"
    for arm in oracle.ARMS_1B:
        assert rows[arm]["tokens"] == T * 64 * 4 and rows[arm]["group"] == "1B"
    # the two full-information corners execute cleanly and agree with the teacher's features
    assert rows["full_gather_oracle"]["n"] == n_ex and rows["dense_full_4096"]["n"] == n_ex
    assert rows["dense_full_4096"]["agree_dense"] == 1.0
    assert all(abs(v - 1.0) < 1e-4 for v in rows["full_gather_oracle"]["feat_cos"])
    assert all(abs(v - 1.0) < 1e-4 for v in rows["dense_full_4096"]["feat_cos"])
    assert rows["deepstack_zeroed"]["feat_cos"][1:] == [0.0, 0.0, 0.0]
    for r in recs:
        assert r["correct"] in (0, 1) and math.isfinite(r["cand_nll"]) and len(r["logprobs"]) >= 2
        assert abs(sum(math.exp(x) for x in r["logprobs"]) - 1.0) < 1e-6
    # bootstrap comparisons vs raw_sparse and vs the dense teacher
    pairs = {(c["a"], c["b"], c["metric"]) for c in summary["comparisons"]}
    assert ("full_gather_oracle", "raw_sparse", "correct") in pairs
    assert ("last_obs_copy_4096", "dense_full_4096", "margin") in pairs
    h = summary["headroom"]["acc"]
    assert {"1A_sparse_repair_headroom", "1B_missing_region_headroom", "copy_recovery_fraction_of_1B"} <= set(h)
    # PCA residual spectrum: 3 residual kinds x 4 streams, all ranks, monotone in [0, 1]
    assert set(summary["pca"]) == set(oracle.RESIDUAL_KINDS)
    for kind, per in summary["pca"].items():
        assert list(per) == list(oracle.STREAM_NAMES)
        for sp in per.values():
            ve = [sp["variance_explained"][str(r)] for r in oracle.PCA_RANKS]
            assert sp["n_tokens"] > 0 and sp["dim"] == 32
            assert all(0.0 <= v <= 1.0 + 1e-9 for v in ve) and all(b >= a - 1e-12 for a, b in zip(ve, ve[1:]))
            assert 1 <= sp["rank_for_90"] <= sp["rank_for_95"] <= sp["rank_for_99"] <= 32
    md = (oracle_run / "phase_a_summary.md").read_text(encoding="utf-8")
    for s in ("PCA residual spectrum", "full_gather_oracle", "dense_full_4096", "motion_aligned_copy_4096"):
        assert s in md


def test_oracle_helpers(oracle) -> None:
    assert oracle.keyframe_indices(16) == [0, 4, 8, 12]
    x = torch.randn(2, 3, 64, 4, 5)
    g = oracle.regions_to_grid(x, 8, 8)
    assert g.shape == (2, 3, 16, 16, 5) and torch.equal(oracle.grid_to_regions(g, 8, 8), x)
    assert torch.equal(g[0, 0, 0:2, 2:4].reshape(4, 5), x[0, 0, 1])  # region 1 = its 2x2 tokens, row-major
    # memory copy: identity vs shift-aligned propagation of a moving token
    vals = torch.zeros(3, 1, 4, 4, 1)
    vals[0, 0, 1, 1, 0] = 5.0
    obs = torch.zeros(3, 4, 4, dtype=torch.bool)
    obs[0] = True
    same = oracle.memory_copy_grid(vals, obs)
    moved = oracle.memory_copy_grid(vals, obs, torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]))
    assert float(same[2, 0, 1, 1, 0]) == 5.0
    assert float(moved[2, 0, 1, 3, 0]) == 5.0 and float(moved[2, 0, 1, 1, 0]) == 0.0
    # covariance accumulator recovers a rank-3 signal
    acc = oracle.CovAccumulator()
    basis = torch.randn(3, 40)
    for _ in range(4):
        acc.add(torch.randn(256, 3) @ basis)
    sp = acc.spectrum((2, 3, 32))
    assert sp["variance_explained"]["3"] > 0.999 and sp["variance_explained"]["2"] < 0.999 and sp["rank_for_99"] <= 3
    energy = torch.rand(16, 64)
    valid = torch.ones(64, dtype=torch.bool)
    valid[:8] = False
    for pol in oracle.POLICIES:
        m = oracle.build_policy_mask(pol, energy, 256, 8, valid, phase=3)
        assert m.shape == (16, 64) and int(m.sum()) == 256 and not bool(m[:, :8].any())
    m = oracle.mcq_metrics([math.log(0.6), math.log(0.3), math.log(0.1)], 1)
    assert m["pred_idx"] == 0 and m["correct"] == 0 and abs(m["margin"] - math.log(0.5)) < 1e-9


# --------------------------------------------------------------------------------------
# 3. Phase B cache builder
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cache_mod():
    return _load_file("_script_build_p2_feature_cache", ROOT / "scripts" / "build_p2_feature_cache.py")


@pytest.fixture(scope="module")
def cache_run(cache_mod, tmp_path_factory):
    out = tmp_path_factory.mktemp("p2c")
    assert cache_mod.main(["--dry-run-stub", "--out-dir", str(out), "--val-second-policy", "sobel_b"]) == 0
    return out


def _samples(out: Path, split: str | None = None) -> list[dict[str, Any]]:
    res = []
    for p in sorted(out.glob("*_shard_*.pt")):
        if p.name.endswith(".rms.pt"):
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        if split is None or d["split"] == split:
            res.extend(d["samples"])
    return res


def test_cache_schema_dtypes_and_shapes(cache_mod, cache_run: Path) -> None:
    man = json.loads((cache_run / "cache_manifest.json").read_text(encoding="utf-8"))
    geo = man["geometry"]
    assert (geo["T"], geo["S"], geo["H_m"], geo["W_m"], geo["D_vis"], geo["D_p"], geo["K_total"]) == (8, 4, 16, 16, 32,
                                                                                                        32, 128)
    assert man["splits"]["train"] == {"planned": 8, "cached": 8} and man["splits"]["val"] == {"planned": 4, "cached": 4}
    assert man["total_bytes"] == sum(s["bytes"] for s in man["shards"]) > 0 and len(man["shards"]) == 3
    samples = _samples(cache_run)
    assert len(samples) == 12
    for s in samples:
        T, K = 8, int(s["obs_mask"].sum())
        assert s["teacher_streams"].dtype == torch.bfloat16 and s["teacher_streams"].shape == (T, 4, 16, 16, 32)
        assert s["sparse_streams"].dtype == torch.bfloat16 and s["sparse_streams"].shape == (K, 4, 4, 32)
        assert K == s["sparse_streams"].shape[0] == s["k_total"] == 128
        assert s["obs_mask"].dtype == torch.bool and s["obs_mask"].shape == (T, 64)
        assert s["periph"].dtype == torch.bfloat16 and s["periph"].shape == (T, 16, 16, 32)
        assert s["sobel_energy"].dtype == torch.float32 and s["sobel_energy"].shape == (T, 64)
        assert s["shifts_px"].dtype == torch.float32 and s["shifts_px"].shape == (T, 2)
        assert s["valid_mask"].dtype == torch.bool and s["valid_mask"].shape == (64,)
        assert s["timestamps_sec"].dtype == torch.float32 and s["timestamps_sec"].shape == (T,)
        assert bool((s["timestamps_sec"].diff() > 0).all())
        for k in ("video_id", "split", "dataset", "task", "sampling_mode", "policy_name", "native_size", "grid_h",
                  "grid_w"):
            assert k in s
        assert not bool((s["obs_mask"] & ~s["valid_mask"].view(1, -1)).any())
        # genuine sparse forward: not a slice of the dense teacher
        t_idx, r_idx = s["obs_mask"].nonzero(as_tuple=True)
        dense = s["teacher_streams"].float().reshape(T, 4, 8, 2, 8, 2, 32).permute(0, 2, 4, 1, 3, 5, 6)
        dense = dense.reshape(T, 64, 4, 4, 32)[t_idx, r_idx]  # [K, S, 4, D]
        assert not torch.equal(dense.to(torch.bfloat16), s["sparse_streams"])
        assert float(torch.nn.functional.cosine_similarity(dense.flatten(1), s["sparse_streams"].float().flatten(1)).mean()) > 0.5
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "val"]
    assert all(s["policy_name"] in cache_mod.TRAIN_POLICIES for s in train)
    assert all(s["policy_name"] == "budgeted_init_sobel" and s["sampling_mode"] == "uniform" for s in val)
    for s in val:
        alt = s["alt_policies"]["sobel_b"]
        assert int(alt["obs_mask"].sum()) == alt["sparse_streams"].shape[0] == 128
        assert alt["sparse_streams"].dtype == torch.bfloat16
    for s in samples:
        if s["policy_name"] == "budgeted_init_sobel":
            cap = int(s["valid_mask"].sum())
            assert int(s["obs_mask"][0].sum()) == min(cap, 128 // 2)


def test_cache_stream_scales_train_only(cache_mod, cache_run: Path) -> None:
    sc = torch.load(cache_run / "stream_scales.pt", map_location="cpu", weights_only=False)
    train, val = _samples(cache_run, "train"), _samples(cache_run, "val")
    assert sc["split"] == "train" and sc["scales"].shape == (4,)
    assert set(sc["train_video_ids"]) == {s["video_id"] for s in train}
    assert not set(sc["train_video_ids"]) & {s["video_id"] for s in val}
    rms_train = torch.cat([cache_mod.token_rms(s["teacher_streams"]) for s in train], dim=1)
    assert torch.allclose(sc["scales"], rms_train.median(dim=1).values, rtol=1e-3, atol=1e-5) or torch.allclose(
        sc["scales"], torch.quantile(rms_train, 0.5, dim=1), rtol=1e-4)
    rms_all = torch.cat([rms_train, *[cache_mod.token_rms(s["teacher_streams"]) for s in val]], dim=1)
    assert not torch.allclose(sc["scales"], torch.quantile(rms_all, 0.5, dim=1), rtol=1e-6, atol=0.0)
    assert sc["n_tokens"] == rms_train.shape[1] == 8 * 8 * 256


def test_cache_split_is_video_disjoint(cache_mod, cache_run: Path) -> None:
    split = json.loads((cache_run / "split_manifest.json").read_text(encoding="utf-8"))
    ids = {k: {e["video_id"] for e in split[k]} for k in ("train", "val", "reserve")}
    excluded = set(split["excluded_video_ids"])
    assert len(ids["train"]) == 8 and len(ids["val"]) == 4 and len(ids["reserve"]) == 2
    assert not ids["train"] & ids["val"] and not ids["train"] & ids["reserve"] and not ids["val"] & ids["reserve"]
    for k in ids:
        assert not ids[k] & excluded
    # holdout videos that leaked into the prior manifests (with / without extension) are excluded
    assert split["audit"]["excluded_found_in_priors"] == ["mvbench:synthvid_07", "mvbench:synthvid_10"]
    all_ids = ids["train"] | ids["val"] | ids["reserve"]
    assert "mvbench:synthvid_07" not in all_ids and "mvbench:synthvid_10" not in all_ids
    assert all(not v.endswith(".mp4") for v in all_ids)  # canonical ids
    cached = {s["video_id"] for s in _samples(cache_run)}
    assert cached == ids["train"] | ids["val"] and not cached & excluded
    man = json.loads((cache_run / "cache_manifest.json").read_text(encoding="utf-8"))
    leak = man["leakage_audit"]
    assert all(v == 0 for k, v in leak.items() if k.endswith("_overlap"))
    assert leak["stream_scales_video_ids_subset_of_train"] is True
    # every stratum contributes to val
    assert all(v["val"] >= 1 for v in split["strata"].values())


def test_build_video_split_unit(cache_mod) -> None:
    rows = []
    for i in range(40):
        ds, task = ("mvbench", f"task{i % 4}") if i % 2 else ("mme_videoocr", f"ocr{i % 3}")
        rows.append({"video_id": f"{ds}:v{i:02d}" + (".mp4" if i % 7 == 0 else ""), "dataset": ds, "task": task,
                     "video_path": f"/x/{i}.mp4"})
        rows.append({"video_id": f"{ds}:v{i:02d}", "dataset": ds, "task": task})  # duplicate question
    hold = [{"video_id": "mvbench:v01.mp4"}, {"video_id": "mme_videoocr:v14"}, {"video_id": "other:zzz"}]
    sp = cache_mod.build_video_split(rows, hold, num_train=20, num_val=8, seed=3)
    ids = {k: [e["video_id"] for e in sp[k]] for k in ("train", "val", "reserve")}
    assert len(ids["train"]) == 20 and len(ids["val"]) == 8 and len(ids["reserve"]) == 38 - 28
    flat = ids["train"] + ids["val"] + ids["reserve"]
    assert len(flat) == len(set(flat)) == 38
    assert "mvbench:v01" not in flat and "mme_videoocr:v14" not in flat
    assert sp["audit"]["excluded_found_in_priors"] == ["mme_videoocr:v14", "mvbench:v01"]
    # deterministic + order invariant
    sp2 = cache_mod.build_video_split(list(reversed(rows)), hold, num_train=20, num_val=8, seed=3)
    assert [e["video_id"] for e in sp2["val"]] == ids["val"] or sorted(e["video_id"] for e in sp2["val"]) == sorted(ids["val"])
    assert sorted(e["video_id"] for e in sp2["train"]) == sorted(ids["train"])
    # shortfall is reported, not hidden
    sp3 = cache_mod.build_video_split(rows, hold, num_train=100, num_val=8, seed=0)
    assert sp3["audit"]["shortfall"]["train"] == 100 - 30


def test_sampling_and_policies_unit(cache_mod) -> None:
    idx, mode, _ = cache_mod.sample_frame_indices("uniform", 300, 30.0, 16, "v", 0)
    assert mode == "uniform" and len(idx) == 16 and idx == sorted(idx) and idx[0] < 20 and idx[-1] > 280
    for vid in ("a", "b", "c", "d"):
        idx, mode, fps = cache_mod.sample_frame_indices("subwindow_4_8fps", 900, 30.0, 16, vid, 0)
        steps = {b - a for a, b in zip(idx, idx[1:])}
        assert mode == "subwindow_4_8fps" and len(steps) == 1 and 4 <= steps.pop() <= 8 and 3.5 <= fps <= 8.5
        assert 0 <= idx[0] and idx[-1] < 900
        idx, mode, fps = cache_mod.sample_frame_indices("fast_source_fps", 900, 30.0, 16, vid, 0)
        assert idx == list(range(idx[0], idx[0] + 16)) and fps == 30.0
    idx, mode, _ = cache_mod.sample_frame_indices("fast_source_fps", 10, 30.0, 16, "short", 0)
    assert mode == "uniform_short_video" and len(idx) == 16
    mix = cache_mod.parse_mix("0.50,0.35,0.15")
    modes = [cache_mod.assign_sampling_mode(f"vid{i}", "train", mix, 0) for i in range(3000)]
    for m, w in zip(cache_mod.SAMPLING_MODES, mix):
        assert abs(modes.count(m) / len(modes) - w) < 0.04
    assert {cache_mod.assign_sampling_mode(f"vid{i}", "val", mix, 0) for i in range(50)} == {"uniform"}
    pols = [cache_mod.assign_train_policy(f"vid{i}", 0) for i in range(2000)]
    for p in cache_mod.TRAIN_POLICIES:
        assert abs(pols.count(p) / len(pols) - 0.25) < 0.04
    energy, static = torch.rand(16, 64), torch.rand(64)
    valid = torch.ones(64, dtype=torch.bool)
    valid[56:] = False
    for p in (*cache_mod.TRAIN_POLICIES,):
        m = cache_mod.build_mask(p, energy, static, 256, 8, valid, phase=5)
        assert int(m.sum()) == 256 and not bool(m[:, 56:].any())
    m = cache_mod.build_mask("budgeted_init_sobel", energy, static, 256, 8, valid, phase=0)
    assert int(m[0].sum()) == 56 and int(m[1:].sum()) == 200
    top = torch.sort(static[:56], descending=True).indices[:10]
    m_small = cache_mod.build_mask("budgeted_init_sobel", energy, static, 20, 8, valid, phase=0)
    assert int(m_small[0].sum()) == 10 and bool(m_small[0, top].all())


def test_cache_resume_is_idempotent(cache_mod, cache_run: Path) -> None:
    shards = sorted(p for p in cache_run.glob("*_shard_*.pt"))
    before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in shards}
    scales_before = torch.load(cache_run / "stream_scales.pt", map_location="cpu", weights_only=False)["scales"]
    assert cache_mod.main(["--dry-run-stub", "--out-dir", str(cache_run), "--val-second-policy", "sobel_b",
                           "--resume"]) == 0
    man = json.loads((cache_run / "cache_manifest.json").read_text(encoding="utf-8"))
    assert man["run"]["skipped_shards"] == 3 and man["run"]["written_shards"] == 0
    after = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(cache_run.glob("*_shard_*.pt"))}
    assert after == before
    scales_after = torch.load(cache_run / "stream_scales.pt", map_location="cpu", weights_only=False)["scales"]
    assert torch.equal(scales_before, scales_after)
    assert man["splits"]["train"]["cached"] == 8 and man["splits"]["val"]["cached"] == 4


def test_cache_free_space_guard(cache_mod, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cache_mod.main(["--dry-run-stub", "--out-dir", str(tmp_path / "c"), "--min-free-gb", "1e12"])
    assert not list((tmp_path / "c").glob("*_shard_*.pt"))
