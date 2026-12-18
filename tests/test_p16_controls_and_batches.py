"""Tests: P1.6 controls (equal-marginal / centre-prior / Sobel-scored block policies, Sobel-B
count-preserving controls, equal-budget rectangular dense baselines, rich MCQ scoring metadata)
and the ``--sprint batch0..batch4`` dry runs of ``scripts/run_p15_suite.py``, offline on CPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from jepacodec.routing import (
    compute_mask_diagnostics,
    mask_center_prior_independent,
    mask_contiguous_blocks,
    mask_disjoint_blocks,
    mask_sobel_b,
    mask_sobel_b_blocks,
    mask_spatially_shuffled,
    mask_translated_coherent,
    overlapping_block_marginals,
)

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 256  # stub: 25% of 16 frames x 64 regions, 1 token / region


def _load_suite():
    path = ROOT / "scripts" / "run_p15_suite.py"
    spec = importlib.util.spec_from_file_location("_script_run_p15_suite_p16", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def suite():
    return _load_suite()


def _band_valid() -> torch.Tensor:
    """8x8 grid whose rows 2..5 are real content (a 2:1 letterbox): 4x8 = 32 valid cells."""
    v = torch.zeros(8, 8, dtype=torch.bool)
    v[2:6] = True
    return v.flatten()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _by_arm(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        out.setdefault(r["arm"], []).append(r)
    return out


# --------------------------------------------------------------------------------------
# Block-policy marginals (4x8 valid band, T=64, k=256 -> 4 cells per frame)
# --------------------------------------------------------------------------------------

N_SEEDS = 500


@pytest.fixture(scope="module")
def marginals() -> dict[str, Any]:
    v = _band_valid()
    out: dict[str, Any] = {}
    for name, fn in (("disjoint", mask_disjoint_blocks), ("contiguous", mask_contiguous_blocks),
                     ("center_prior", mask_center_prior_independent)):
        acc = torch.zeros(64, dtype=torch.float64)
        nbrs, pad, exact = [], [], True
        for s in range(N_SEEDS):
            m = fn(64, 8, 8, 256, 2, 2, seed=s, valid_mask=v)
            exact &= int(m.sum()) == 256 and m.sum(1).tolist() == [4] * 64
            acc += m.double().sum(0)
            if s < 50:
                d = compute_mask_diagnostics(m, 8, 8, v)
                nbrs.append(d["mean_selected_neighbors"])
                pad.append(d["padding_fraction"])
        out[name] = {"freq": acc / (N_SEEDS * 64), "neighbors": sum(nbrs) / len(nbrs), "padding": max(pad),
                     "exact": exact}
    out["valid"] = v
    return out


def test_overlapping_block_marginals_values() -> None:
    v = _band_valid()
    p = overlapping_block_marginals(8, 8, 2, 2, v)
    assert p.dtype == torch.float64 and p.shape == (64,)
    assert float(p.sum()) == pytest.approx(1.0) and float(p[~v].abs().sum()) == 0.0
    band = (p.view(8, 8)[2:6] * 84).round()  # 21 blocks x 4 cells = 84
    assert band[0, 0] == 1 and band[0, 1] == 2 and band[1, 0] == 2 and band[1, 1] == 4
    assert band.sum() == 84
    # full grid: interior 4x as likely as the corners
    q = overlapping_block_marginals(8, 8)
    assert float(q[9] / q[0]) == pytest.approx(4.0)
    # a valid area too thin for any 2x2 block -> uniform over its valid cells
    thin = torch.zeros(64, dtype=torch.bool)
    thin[24:32] = True
    t = overlapping_block_marginals(8, 8, 2, 2, thin)
    assert torch.allclose(t[thin], torch.full((8,), 1 / 8, dtype=torch.float64)) and float(t[~thin].sum()) == 0.0


def test_disjoint_blocks_equal_marginals(marginals) -> None:
    d = marginals["disjoint"]
    v = marginals["valid"]
    assert d["exact"] and d["padding"] == 0.0
    f = d["freq"][v]
    assert float(d["freq"][~v].sum()) == 0.0
    assert float(f.max() / f.min()) < 1.35, f"disjoint marginals not uniform: {f.view(4, 8)}"
    assert float(f.mean()) == pytest.approx(0.125)


def test_contiguous_blocks_center_bias(marginals) -> None:
    c = marginals["contiguous"]
    v = marginals["valid"]
    band = c["freq"].view(8, 8)[2:6]
    assert c["exact"] and c["padding"] == 0.0
    corner = float(band[[0, 0, 3, 3], [0, 7, 0, 7]].mean())
    center = float(band[1:3, 1:7].mean())
    assert center / corner > 2.5 and 0.17 < center < 0.21 and 0.035 < corner < 0.06
    assert float(c["freq"][v].max() / c["freq"][v].min()) > 2.5


def test_center_prior_matches_contiguous_without_coherence(marginals) -> None:
    cp, c = marginals["center_prior"], marginals["contiguous"]
    assert cp["exact"] and cp["padding"] == 0.0
    assert float((cp["freq"] - c["freq"]).abs().max()) < 0.03
    assert cp["neighbors"] < c["neighbors"]
    assert marginals["disjoint"]["neighbors"] == pytest.approx(2.0)  # whole 2x2 tiles


def test_disjoint_blocks_edge_cases() -> None:
    v = _band_valid()
    # one frame, k = all 32 valid cells -> the 8 tiles tile the band exactly
    m = mask_disjoint_blocks(1, 8, 8, 32, seed=3, valid_mask=v)
    assert torch.equal(m[0], v)
    # k exceeding valid capacity spills into padding only after every valid cell is used
    m = mask_disjoint_blocks(2, 8, 8, 70, seed=1, valid_mask=v)
    assert int(m.sum()) == 70 and bool((m & v[None]).sum() == 64)
    # quotas not multiple of 4: trimmed tiles, exact counts, still valid only
    m = mask_disjoint_blocks(5, 8, 8, 31, seed=0, valid_mask=v)
    assert int(m.sum()) == 31 and not bool((m & ~v[None]).any())
    assert sorted(m.sum(1).tolist()) == [6, 6, 6, 6, 7]
    # no valid mask: whole-grid tiling; deterministic per seed
    a, b = mask_disjoint_blocks(4, 8, 8, 40, seed=7), mask_disjoint_blocks(4, 8, 8, 40, seed=7)
    assert torch.equal(a, b) and int(a.sum()) == 40
    # [T, R] valid mask with uneven per-frame capacity
    vt = torch.stack([v, torch.ones(64, dtype=torch.bool)])
    m = mask_disjoint_blocks(2, 8, 8, 80, seed=2, valid_mask=vt)
    assert int(m.sum()) == 80 and not bool((m & ~vt).any())
    cp = mask_center_prior_independent(2, 8, 8, 80, seed=2, valid_mask=vt)
    assert int(cp.sum()) == 80 and not bool((cp & ~vt).any())


def test_sobel_b_blocks_concentrates_on_hot_tiles() -> None:
    v = _band_valid()
    T = 6
    g = torch.Generator().manual_seed(0)
    sobel = torch.rand(T, 64, generator=g) * 0.1
    hot = {}
    for t in range(T):  # one hot tile per frame, aligned to the band's 2x2 tiling (rows 2/4, even cols)
        y, x = 2 + 2 * (t % 2), 2 * (t % 4)
        cells = [(y + dy) * 8 + x + dx for dy in range(2) for dx in range(2)]
        sobel[t, cells] += 5.0 + t
        hot[t] = cells
        sobel[t, 0:16] = 100.0  # padding rows: huge but ineligible
    m = mask_sobel_b_blocks(sobel, 4 * T, valid_mask=v)
    assert int(m.sum()) == 4 * T
    d = compute_mask_diagnostics(m, 8, 8, v)
    assert d["padding_fraction"] == 0.0 and d["mean_selected_neighbors"] == pytest.approx(2.0)
    for t in range(T):
        assert sorted(m[t].nonzero().flatten().tolist()) == sorted(hot[t])
    # k = 4T + 2: the next-best tile is trimmed to its 2 highest cells
    m2 = mask_sobel_b_blocks(sobel, 4 * T + 2, valid_mask=v)
    assert int(m2.sum()) == 4 * T + 2 and not bool((m2 & ~v[None]).any())
    assert bool((m2 & m).sum() == 4 * T)
    # k larger than all valid cells -> tops up padding after every valid cell
    m3 = mask_sobel_b_blocks(sobel, 32 * T + 5, valid_mask=v)
    assert int(m3.sum()) == 32 * T + 5 and bool((m3 & v[None]).sum() == 32 * T)
    # explicit non-square grids
    m4 = mask_sobel_b_blocks(torch.rand(3, 32, generator=g), 10, grid_h=4, grid_w=8)
    assert int(m4.sum()) == 10
    with pytest.raises(ValueError):
        mask_sobel_b_blocks(torch.rand(3, 32), 10)


def test_sobel_b_count_preserving_controls_unit() -> None:
    v = _band_valid()
    s = torch.rand(8, 64, generator=torch.Generator().manual_seed(4))
    ref = mask_sobel_b(s, 128, valid_mask=v)
    for m in (mask_spatially_shuffled(ref, seed=1, valid_mask=v), mask_translated_coherent(ref, 8, 8, seed=1, valid_mask=v)):
        assert m.sum(1).tolist() == ref.sum(1).tolist()
        assert compute_mask_diagnostics(m, 8, 8, v)["padding_fraction"] == 0.0


# --------------------------------------------------------------------------------------
# Suite helpers
# --------------------------------------------------------------------------------------


def test_parse_new_arms(suite) -> None:
    p = suite.parse_arm
    for arms in (suite.BATCH0_ARMS, suite.BATCH1_ARMS, suite.BATCH2_ARMS, suite.BATCH3_POLICIES, suite.BATCH4_ARMS):
        for a in arms:
            assert p(a).name == a
    assert (p("sobel_b_spatially_shuffled").policy, p("sobel_b_spatially_shuffled").signal) == ("sobel_b_shuffled", "mc")
    assert p("sobel_b_translated").policy == "sobel_b_translated"
    assert (p("sobel_b_raw_diff").policy, p("sobel_b_raw_diff").signal) == ("sobel_b", "raw")
    assert (p("sobel_b_uncomp_diff").policy, p("sobel_b_uncomp_diff").signal) == ("sobel_b", "uncomp")
    a = p("sobel_outlier_r025_all")
    assert (a.policy, a.reserve, a.use_valid, a.mask_key) == ("outlier", 0.25, False, "sobel_outlier_r025_all")
    assert p("sobel_outlier_r025").use_valid
    u = p("uniform_valid_s2")
    assert (u.policy, u.seed_idx, u.use_valid) == ("uniform", 2, True)
    assert (p("contiguous_blocks_valid_s1").policy, p("contiguous_blocks_valid_s1").seed_idx) == ("blocks", 1)
    assert p("disjoint_blocks_valid").policy == p("disjoint_blocks_valid_s0").policy == "disjoint"
    assert p("center_prior_indep_valid_s2").policy == "center_prior"
    assert (p("sobel_b_blocks").policy, p("sobel_b_blocks").signals) == ("sobel_b_blocks", ("mc",))
    r = p("rect_dense_t8")
    assert (r.kind, r.rect_T) == ("rect_dense", 8)
    g = p("dense_gather_sobel_outlier_r025_all")
    assert (g.encode, g.use_valid) == ("gather", False)
    with pytest.raises(ValueError):
        p("rect_dense_t0")
    with pytest.raises(ValueError):
        p("uniform_valid_sx")


def test_score_meta_ties_and_answer_parsing(suite) -> None:
    meta = suite.build_score_meta(torch.tensor([-1.0, -1.0, -3.0]), "no_prefix")
    assert meta["is_tie"] and meta["tied_indices"] == [0, 1] and meta["scoring_protocol"] == "no_prefix"
    assert sum(meta["centered_logprobs"]) == pytest.approx(0.0)
    assert meta["candidate_prob_mass"] == pytest.approx(2 * torch.exp(torch.tensor(-1.0)).item() + torch.exp(torch.tensor(-3.0)).item())
    prov = suite.build_score_meta(torch.tensor([0.0, -2.0]), None, {"candidate_prob_mass": 0.5, "scoring_protocol": "x"})
    assert prov["candidate_prob_mass"] == 0.5 and prov["scoring_protocol"] == "x" and not prov["is_tie"]
    # fractional correctness of a tied record (answer among 2 tied top choices -> 0.5)
    ex = suite.VideoQAExample(example_id="e", dataset="synthetic", task="t", video_id="v", video_path="", question="q",
                              choices=["a", "b", "c"], answer_idx=1, answer_letter="B", split="dev")
    geo = suite.Geometry(16, 8, 64, 8, 128, 256, 1, 16, 1024, 24)
    rec = suite.make_record(ex, "x", "batch2", torch.tensor([2.0, 2.0, 0.0]), None, [0] * 16, 0,
                            {"padding_fraction": 0.0}, {}, geo)
    assert rec["tied_indices"] == [0, 1] and rec["is_tie"] and not rec["correct"]
    assert rec["fractional_correct"] == 0.5 and rec["candidate_prob_mass"] is None
    parse = suite.parse_mcq_answer
    ch = ["red car", "blue bus", "green tram"]
    assert parse("B", ch) == 1 and parse("(C) green tram", ch) == 2 and parse("A. red car", ch) == 0
    assert parse("The answer is B.", ch) == 1 and parse("it is the blue bus", ch) == 1
    assert parse("I think so", ch) == -1 and parse("", ch) == -1 and parse("Z", ch) == -1


def test_answer_balanced_round_robin(suite) -> None:
    pool = suite.synthetic_items(32, 0)
    picked = suite.answer_balanced(pool, 8)
    ans = [it.ex.answer_idx for it in picked]
    assert len(picked) == 8
    counts = {a: ans.count(a) for a in set(ans)}
    assert max(counts.values()) - min(counts.values()) <= 1 or len(counts) < 4
    assert {0, 1, 2, 3} <= set(ans)
    vids = [it.ex.video_id for it in picked]  # questions of a video adjacent
    assert all(vids.index(v) + vids.count(v) - 1 == len(vids) - 1 - vids[::-1].index(v) for v in set(vids))


def test_clip_timestamps_and_arm_decodes(suite) -> None:
    args = suite.parse_args(["--sprint", "batch4", "--dry-run-stub", "--device", "cpu"])
    backend = suite.build_backend(args, torch.device("cpu"))
    geo = suite.make_geometry(args, backend)
    src = suite.synthetic_items(4, 0)[2].src  # letterboxed clip
    clip = suite.load_clip(src, 16, args, None)
    assert clip.timestamps == [i / 2.0 for i in range(16)] and clip.src is src
    stride = suite.clip_for_arm(suite.parse_arm("temporal_stride_p0"), src, geo, args)
    assert stride.frames.shape[0] == 4 and stride.frame_positions == [0, 4, 8, 12]
    assert stride.timestamps == [0.0, 2.0, 4.0, 6.0]
    r8 = suite.clip_for_arm(suite.parse_arm("rect_dense_t8"), src, geo, args)
    assert r8.frames.shape[0] == 0 and r8.rect is None
    (frames8, ts8, _), = r8.extra_rect.values()
    assert frames8.shape[0] == 8 and len(ts8) == 8 and list(r8.extra_rect) == [(8, geo.budget_tokens // 8)]
    # the device copy happens once per Context, also with the cache disabled
    ctx = suite.Context(backend, args, suite.Peripherals(backend, args), geo, clip, src.video_id,
                        suite.VideoCache(src.video_id, enabled=False))
    a = ctx.frames()
    assert ctx.frames() is a and a.dtype == torch.float32
    sub, _ = ctx.frames_subset([1, 5])
    assert torch.equal(sub, a[[1, 5]])


# --------------------------------------------------------------------------------------
# Batch dry runs
class _FakeOracle:
    """Strict signatures of ``Qwen3VLTaylorOracle``'s P1.6 API (no ``**kwargs``): a renamed or
    dropped keyword in the suite's Qwen backend fails here instead of silently on the GPU."""

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _res(n: int, protocol: str = "answer_colon_space") -> dict[str, Any]:
        lp = [-1.0 - 0.5 * i for i in range(n)]
        return {"logprobs": lp, "scoring_protocol": protocol, "candidate_prob_mass": 0.7,
                "centered_logprobs": [v - sum(lp) / n for v in lp], "is_tie": False, "tied_indices": [0]}

    def score_mcq_choices(self, foveal_tokens=None, deepstack_tokens=None, question=None, choices=None, *,
                          grid_thw=None, coords_tyx=None, text_only=False, tokens_per_region=4, visual_tokens=None,
                          raster_order=True, scoring_protocol="answer_colon_space", verify_tokenization=True):
        self.calls["score"] = {"vis": visual_tokens if foveal_tokens is None else foveal_tokens, "text_only": text_only}
        return self._res(len(choices), scoring_protocol)

    def score_mcq_native_hf(self, frames, question, choices, *, fps=2.0, native_video_mode=True, timestamps_sec=None,
                            scoring_protocol="answer_colon_space", verify_tokenization=True,
                            video_prompt_style="canonical"):
        self.calls["native"] = {"timestamps_sec": timestamps_sec, "protocol": scoring_protocol}
        return self._res(len(choices), scoring_protocol)

    def prepare_native_hf_mcq_inputs(self, frames, question, choices, *, timestamps_sec=None, fps=2.0,
                                     native_video_mode=True, scoring_protocol="answer_colon_space",
                                     verify_tokenization=True, video_prompt_style="canonical"):
        self.calls["prepare"] = {"timestamps_sec": timestamps_sec}
        return {"n": len(choices)}

    def extract_hf_visual_features(self, scaffold):
        return torch.zeros(7, 8), None

    def score_mcq_from_hf_scaffold(self, scaffold, visual_embeds, deepstack_embeds=None, *, keep_visual_mask=None,
                                   fp32_head=False):
        self.calls.setdefault("scaffold", []).append(  # type: ignore[union-attr]
            {"n": int(visual_embeds.shape[0]), "keep": None if keep_visual_mask is None else int(keep_visual_mask.sum())})
        return self._res(scaffold["n"])

    def generate_mcq_answer(self, question, choices, foveal_tokens=None, deepstack_tokens=None, *, coords_tyx=None,
                            tokens_per_region=4, text_only=False, scoring_protocol="no_prefix", max_new_tokens=16,
                            scaffold=None, keep_visual_mask=None):
        self.calls["gen"] = {"vis": foveal_tokens, "protocol": scoring_protocol}
        return {"text": "B", "pred_letter": "B", "pred_idx": 1, "scoring_protocol": scoring_protocol}


def test_qwen_backend_plumbing_with_fake_oracle(suite) -> None:
    args = suite.parse_args(["--sprint", "batch0", "--dry-run-stub", "--device", "cpu"])
    stub = suite.build_backend(args, torch.device("cpu"))
    b = object.__new__(suite.Qwen3VLBackend)
    fake = _FakeOracle()
    b.oracle, b.device, b.grid = fake, stub.device, stub.grid
    b.tokens_per_region, b._sparse_kw, b.vit_video = stub.tokens_per_region, stub._sparse_kw, stub.vit_video
    it = suite.synthetic_items(2, 0)[0]
    clip = suite.load_clip(it.src, 16, args, None)
    frames = suite._to_float(clip.frames)
    tok = torch.randn(10, 1, 8)
    d = b.score_detailed(it.ex, tok, scoring_protocol="no_prefix")
    assert fake.calls["score"]["vis"] is tok and not fake.calls["score"]["text_only"]
    assert d["scoring_protocol"] == "no_prefix" and d["candidate_prob_mass"] == 0.7 and d["tied_indices"] == [0]
    assert torch.equal(b.score(it.ex, None), d["logits"]) and fake.calls["score"]["text_only"]
    b.score_native_hf(it.ex, frames, clip.timestamps, "legacy_split_space")
    assert fake.calls["native"] == {"timestamps_sec": clip.timestamps, "protocol": "legacy_split_space"}
    g = b.generate_mcq_answer(it.ex, tok)
    assert g == {"gen_text": "B", "gen_idx": 1} and fake.calls["gen"]["vis"] is tok
    st = b.parity_stages(it.ex, frames, clip.timestamps, "answer_colon_space")
    assert st["errors"] == {}, st["errors"]
    assert all(st[n].shape == (len(it.ex.choices),) for n in suite.PARITY_STAGES)
    assert fake.calls["prepare"]["timestamps_sec"] == clip.timestamps
    n_tok = 16 // 2 * 64  # native video mode: T/2 temporal slots x 64 regions x 1 token (stub)
    assert fake.calls["scaffold"] == [{"n": 7, "keep": None}, {"n": n_tok, "keep": None}, {"n": n_tok, "keep": n_tok}]


# --------------------------------------------------------------------------------------

_RUNS: dict[str, Path] = {}


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("p16")


def _run(suite, sprint: str, tmp_root: Path, *extra: str) -> Path:
    if sprint not in _RUNS:
        out = tmp_root / sprint
        rc = suite.main(["--sprint", sprint, "--dry-run-stub", "--device", "cpu", "--n-boot", "50",
                         "--out-dir", str(out), *extra])
        assert rc == 0
        _RUNS[sprint] = out
    return _RUNS[sprint]


SCORE_FIELDS = {"scoring_protocol", "candidate_prob_mass", "centered_logprobs", "is_tie", "tied_indices",
                "fractional_correct"}


def _check_score_fields(r: dict[str, Any]) -> None:
    assert SCORE_FIELDS <= set(r), r["arm"]
    assert 0.0 < r["candidate_prob_mass"] <= 1.0
    assert len(r["centered_logprobs"]) == len(r["choice_logits"])
    assert abs(sum(r["centered_logprobs"])) < 1e-5
    tied = r["tied_indices"]
    assert r["pred_idx"] in tied and r["is_tie"] == (len(tied) > 1)
    assert r["fractional_correct"] == (1.0 / len(tied) if r["answer_idx"] in tied else 0.0)


def test_batch0_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "batch0", tmp_root)
    recs = _read_jsonl(out / "batch0_records.jsonl")
    summary = json.loads((out / "batch0_summary.json").read_text(encoding="utf-8"))
    assert (out / "batch0_summary.md").exists()
    assert summary["answer_distribution"] == {"A": 1, "B": 1, "C": 1, "D": 1}, "answer-balanced subset"
    assert {r["arm"] for r in recs} == {f"{a}@{p}" for a in suite.BATCH0_ARMS for p in suite.BATCH0_PROTOCOLS}
    assert len(recs) == 4 * len(suite.BATCH0_ARMS) * 3
    for r in recs:
        _check_score_fields(r)
        assert r["scoring_protocol"] == r["arm"].split("@")[1] == r["eval_protocol"]
        if r["scoring_protocol"] == "answer_colon_space":
            assert {"gen_text", "gen_idx", "gen_agree", "gen_correct"} <= set(r) and r["gen_parsed"]
        else:
            assert "gen_text" not in r
    rows = summary["protocol_rows"]
    assert {(row["arm"], row["protocol"]) for row in rows} == {(a, p) for a in suite.BATCH0_ARMS
                                                              for p in suite.BATCH0_PROTOCOLS}
    assert all(row["prob_mass"] is not None and row["n_ties"] >= 0 for row in rows)
    assert all(row["gen_agree"] is not None for row in rows if row["protocol"] == "answer_colon_space")
    assert len(summary["protocol_agreement"]) == 3 * len(suite.BATCH0_ARMS)
    par = summary["parity"]
    assert par["n"] == 4 and not par["errors"]
    for st in suite.PARITY_STAGES:
        assert par["stages"][st]["n"] == 4
    for k, v in par["pairs"].items():
        assert v["top1_agreement"] == 1.0 and v["max_abs_dlogit"] < 1e-3 and v["max_abs_dlogit_centered"] < 1e-3, k
        assert {"mean_abs_dlogit", "mean_abs_dlogit_centered"} <= set(v)
    assert "stage4_fullkeep_sparse__vs__stage1_hf_native" in par["pairs"]
    assert all(len(r["timestamps_sec"]) == 16 for r in summary["parity_rows"])


def test_batch1_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "batch1", tmp_root)
    recs = _read_jsonl(out / "batch1_records.jsonl")
    by = _by_arm(recs)
    assert set(by) == set(suite.BATCH1_ARMS)
    for p in suite.BATCH1_POLICIES:
        for gth, sp in zip(by[f"dense_gather_{p}"], by[f"sparse_encode_{p}"]):
            assert gth["packed_mask_hex"] == sp["packed_mask_hex"] and gth["selected_tokens"] == BUDGET
        assert all(isinstance(s["region_cos"], float) for s in by[f"sparse_encode_{p}"])
    # padding eligibility: full-canvas arms select padding on letterboxed clips, valid arms never do
    for p in ("uniform_s0", "sobel_outlier_r025_all"):
        lb = [r for r in by[f"sparse_encode_{p}"] if "micro" in r["video_id"]]
        assert lb and all(r["padding_fraction"] > 0.0 for r in lb), p
    for p in (*suite.UNIFORM_VALID_SEEDS, "sobel_outlier_r025", "sobel_b"):
        assert all(r["padding_fraction"] == 0.0 for r in by[f"sparse_encode_{p}"]), p
    summary = json.loads((out / "batch1_summary.json").read_text(encoding="utf-8"))
    assert [i["name"] for i in summary["interactions"]] == ["I_original", "I_valid", "I_sobel_b"]
    assert {(i["policy"], i["base"]) for i in summary["interactions"]} == {
        ("sobel_outlier_r025_all", "uniform_all_avg"), ("sobel_outlier_r025", "uniform_valid_avg"),
        ("sobel_b", "uniform_valid_avg")}
    losses = {c["question"] for c in summary["losses"]}
    assert {"L(uniform_all_avg)", "L(uniform_valid_avg)", "L(sobel_outlier_r025_all)", "L(sobel_b)"} <= losses
    tasks = {(r["dataset"], r["task"]) for r in recs}
    assert {(d["dataset"], d["task"]) for d in summary["per_task_interactions"]} == tasks
    arms_in_rows = {row["arm"] for row in summary["rows"]}
    assert {"sparse_encode_uniform_all_avg", "dense_gather_uniform_valid_avg"} <= arms_in_rows


def test_batch2_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "batch2", tmp_root)
    recs = _read_jsonl(out / "batch2_records.jsonl")
    by = _by_arm(recs)
    assert set(by) == set(suite.BATCH2_ARMS)
    for r in recs:
        _check_score_fields(r)
        assert r["scoring_protocol"] == "answer_colon_space"
    for arm, tpf in (("rect_dense_t4", 64), ("rect_dense_t8", 32)):
        for r in by[arm]:
            assert r["padding_fraction"] == 0.0 and 0 < r["selected_tokens"] <= BUDGET
            assert r["rect_num_frames"] == len(r["counts_per_frame"]) == int(arm[-1])
            assert r["rect_tokens_per_frame_target"] == tpf
            assert max(r["counts_per_frame"]) <= tpf and len(r["rect_timestamps"]) == int(arm[-1])
            assert r["sensor_ms"] == 0.0 and r["peripheral_ms"] == 0.0
    for ctrl in ("sobel_b_spatially_shuffled", "sobel_b_translated"):
        for a, b in zip(by[ctrl], by["sobel_b"]):
            assert a["example_id"] == b["example_id"]
            assert a["counts_per_frame"] == b["counts_per_frame"], ctrl
            assert a["padding_fraction"] == 0.0
        assert any(a["packed_mask_hex"] != b["packed_mask_hex"] for a, b in zip(by[ctrl], by["sobel_b"]))
    for arm in ("sobel_b_raw_diff", "sobel_b_uncomp_diff", "sobel_b"):
        assert all(r["selected_tokens"] == BUDGET and r["sensor_ms"] > 0 for r in by[arm])
    summary = json.loads((out / "batch2_summary.json").read_text(encoding="utf-8"))
    assert summary["strongest_dense_baseline"] in suite.DENSE_BASELINE_CANDIDATES
    gates = {g["gate"]: g for g in summary["gates"]}
    assert set(gates) == {f"G{i}" for i in range(1, 8)}
    assert (gates["G1"]["a"], gates["G1"]["b"]) == ("sobel_b", "uniform_valid_avg")
    assert gates["G2"]["b"] == summary["strongest_dense_baseline"]
    assert (gates["G7"]["a"], gates["G7"]["b"]) == ("dinov2_lam100", "sobel_b")
    assert all(g["n_videos"] == 2 and g["n_questions"] == 4 for g in gates.values())
    rows = {row["arm"] for row in summary["rows"]}
    assert {"uniform_valid_avg", "temporal_stride_avg"} <= rows
    pt = summary["per_task"]
    assert {(row["dataset"], row["task"]) for row in pt} == {(r["dataset"], r["task"]) for r in recs}
    assert {row["arm"] for row in pt} >= set(suite.BATCH2_ARMS) | {"uniform_valid_avg"}


def test_batch3_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "batch3", tmp_root)
    recs = _read_jsonl(out / "batch3_records.jsonl")
    summary = json.loads((out / "batch3_summary.json").read_text(encoding="utf-8"))
    assert summary["frame_counts"] == [8, 16]
    assert {r["arm"] for r in recs} == {f"{p}@T{T:02d}" for p in suite.BATCH3_POLICIES for T in (8, 16)}
    for r in recs:
        assert r["selected_regions"] == min(BUDGET, r["region_capacity"]) and r["padding_fraction"] == 0.0
        assert r["routing_scope"] == "fullclip" and 0.0 <= r["center_cell_fraction"] <= 1.0
    rows = {row["arm"]: row for row in summary["rows"]}
    for T in (8, 16):
        for base in suite.BATCH3_SEEDED:
            assert f"{base}_avg@T{T:02d}" in rows
    # at T=16 (16 cells / frame on 32 valid cells) whole tiles are more coherent than random cells
    assert rows["disjoint_blocks_valid_avg@T16"]["mean_neighbors"] > rows["uniform_valid_avg@T16"]["mean_neighbors"]
    assert rows["center_prior_indep_valid_avg@T16"]["mean_neighbors"] < rows["contiguous_blocks_valid_avg@T16"]["mean_neighbors"]
    assert rows["contiguous_blocks_valid_avg@T16"]["center_fraction"] > rows["disjoint_blocks_valid_avg@T16"]["center_fraction"]
    qs = {c["question"] for c in summary["comparisons"]}
    for T in (8, 16):
        assert f"T={T}: coherence at equal marginals" in qs
        assert f"T={T}: coherence at matched centre prior (indep - blocks)" in qs
    eq = [c for c in summary["comparisons"] if c["question"].endswith("coherence at equal marginals")]
    assert all((c["a"].split("@")[0], c["b"].split("@")[0]) == ("disjoint_blocks_valid_avg", "uniform_valid_avg")
               for c in eq)


def test_batch4_dry_run(suite, tmp_root: Path) -> None:
    out = _run(suite, "batch4", tmp_root, "--warmup", "1", "--iters", "2")
    eff = json.loads((out / "batch4_efficiency.json").read_text(encoding="utf-8"))
    assert (out / "batch4_efficiency.md").exists()
    assert set(eff["scenarios"]) == set(suite.B4_SCENARIOS) and eff["iters"] == 2
    for sc, arms in eff["scenarios"].items():
        assert set(arms) == set(suite.BATCH4_ARMS)
        for arm, row in arms.items():
            for st in suite.B4_STAGES:
                assert row[f"{st}_p95"] >= row[f"{st}_median"] - 1e-9
            assert row["total_ms_median"] > 0 and row["vision_ms_median"] > 0
            if sc == "file_to_answer":
                assert row["decode_ms_median"] > 0.0, arm
            else:
                assert row["decode_ms_median"] == 0.0, (sc, arm)
        assert arms["temporal_stride_p0"]["sensor_ms_median"] == 0.0
        assert arms["sobel_b"]["sensor_ms_median"] > 0.0 and arms["dinov2_lam100"]["peripheral_ms_median"] > 0.0
        assert arms["dense_full"]["selected_tokens"] == 4 * BUDGET
        for arm in ("rect_dense_t4", "rect_dense_t8", "spatial_downsample_rect"):
            assert arms[arm]["selected_tokens"] <= BUDGET
    recs = _read_jsonl(out / "batch4_records.jsonl")
    assert len(recs) == 2 * len(suite.BATCH4_ARMS) * 3
    for r in recs:
        if r["arm"] == "temporal_stride_p0":
            assert r["stride_frames"] == [0, 4, 8, 12] and r["selected_tokens"] == BUDGET
        if r["arm"].startswith("rect_dense"):
            assert r["padding_fraction"] == 0.0
