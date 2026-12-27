"""P1.6: corrected MCQ scoring protocols, rich scoring diagnostics, real video timestamps and the
4-stage native-video parity ladder (HF forward -> HF scaffold replay -> custom vision -> sparse).

All tests run offline on CPU.  The HF-backed tests use a tiny random ``Qwen3VLForConditionalGeneration``
with a real ``Qwen3VLProcessor`` built from the locally cached ``Qwen/Qwen3-4B`` tokenizer (skipped
when it is not cached).
"""

from __future__ import annotations

import math
import re
import warnings
from types import SimpleNamespace

import pytest
import torch

from jepacodec.config import FovealConfig
from jepacodec.foveal import SparseFovealViT
from jepacodec.oracle import (
    DEFAULT_SCORING_PROTOCOL,
    SCORING_PROTOCOLS,
    Qwen3VLTaylorOracle,
    extract_choice_letter,
    scoring_prefix_and_candidates,
    sort_visual_tokens_raster,
    verify_continuation_tokenization,
)
from jepacodec.oracle import taylor as taylor_mod
from jepacodec.oracle.taylor import _video_metadata

LETTERS = ["A", "B", "C", "D"]
RICH_KEYS = {
    "letters", "logprobs", "pred_idx", "pred_letter", "margin", "num_visual_tokens",
    "scoring_protocol", "candidate_prob_mass", "centered_logprobs", "is_tie", "tied_indices",
    "candidate_token_ids",
}


# --------------------------------------------------------------------------------------
# 1. Scoring protocols + continuation tokenisation
# --------------------------------------------------------------------------------------


class _BPEMockTokenizer:
    """GPT-2 / Qwen-style toy BPE: a space merges into the following letter (``" A"`` is one
    token) but a trailing space with nothing after it is a token of its own."""

    _rx = re.compile(r" ?[A-Za-z]+| ?[0-9]|\n| |.", re.S)

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def _id(self, piece: str) -> int:
        return self.vocab.setdefault(piece, len(self.vocab) + 1)

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=[self._id(p) for p in self._rx.findall(text)])


def test_scoring_prefix_and_candidates():
    assert SCORING_PROTOCOLS == ("answer_colon_space", "no_prefix", "legacy_split_space")
    assert DEFAULT_SCORING_PROTOCOL == "answer_colon_space"
    assert scoring_prefix_and_candidates(LETTERS, "answer_colon_space") == ("Answer:", [" A", " B", " C", " D"])
    assert scoring_prefix_and_candidates(LETTERS, "no_prefix") == ("", LETTERS)
    assert scoring_prefix_and_candidates(LETTERS, "legacy_split_space") == ("Answer: ", LETTERS)
    with pytest.raises(ValueError):
        scoring_prefix_and_candidates(LETTERS, "answer_space")


def _protocol_checks(tok) -> dict[str, dict]:
    head = "<|im_start|>user\nWhich one?\nA. x\nB. y<|im_end|>\n<|im_start|>assistant\n"
    out = {}
    for proto in SCORING_PROTOCOLS:
        prefix, cands = scoring_prefix_and_candidates(LETTERS, proto)
        out[proto] = verify_continuation_tokenization(tok, head + prefix, cands)
    return out


def test_verify_continuation_tokenization_bpe_mock():
    tok = _BPEMockTokenizer()
    res = _protocol_checks(tok)
    assert res["answer_colon_space"]["valid"] and res["answer_colon_space"]["mismatches"] == []
    assert res["no_prefix"]["valid"]
    legacy = res["legacy_split_space"]
    assert not legacy["valid"] and len(legacy["mismatches"]) == 4
    mm = legacy["mismatches"][0]
    assert mm["candidate"] == "A"
    # Split scoring feeds [" ", "A"]; the text "Answer: A" really tokenises to [" A"].
    assert mm["split_ids"] == [tok.vocab[" "], tok.vocab["A"]] and mm["joint_ids"] == [tok.vocab[" A"]]
    assert mm["diverge_at"] == mm["prefix_len"] - 1
    # Schema.
    r = res["answer_colon_space"]
    assert set(r) == {"valid", "mismatches", "prefix_ids", "candidate_ids"}
    assert r["candidate_ids"] == [[tok.vocab[f" {l}"]] for l in LETTERS]


def _real_qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no cached Qwen3 tokenizer: {e!r}")


def test_verify_continuation_tokenization_real_qwen_tokenizer():
    tok = _real_qwen_tokenizer()
    # The audited defect, pinned to the real token ids.
    assert tok("Answer: ", add_special_tokens=False).input_ids[-1] == 220
    assert tok(" A", add_special_tokens=False).input_ids == tok("Answer: A", add_special_tokens=False).input_ids[-1:]
    res = _protocol_checks(tok)
    assert res["answer_colon_space"]["valid"]
    assert res["no_prefix"]["valid"]
    assert not res["legacy_split_space"]["valid"]
    assert len(res["legacy_split_space"]["mismatches"]) == 4
    assert all(len(t) == 1 for t in res["answer_colon_space"]["candidate_ids"])
    assert res["answer_colon_space"]["candidate_ids"][0] == tok(" A", add_special_tokens=False).input_ids
    # Also with a long run of vision placeholders before the text (the real custom prompt shape).
    prefix, cands = scoring_prefix_and_candidates(LETTERS, "answer_colon_space")
    vis = "<|vision_start|>" + "<|image_pad|>" * 37 + "<|vision_end|>"
    long_prompt = "<|im_start|>user\n" + vis + "Q?<|im_end|>\n<|im_start|>assistant\n" + prefix
    assert verify_continuation_tokenization(tok, long_prompt, cands)["valid"]


def test_extract_choice_letter():
    assert extract_choice_letter("Answer: B", LETTERS) == "B"
    assert extract_choice_letter(" C", LETTERS) == "C"
    assert extract_choice_letter("(D) the last one", LETTERS) == "D"
    assert extract_choice_letter("A.", LETTERS) == "A"
    assert extract_choice_letter("The answer is C.", LETTERS) == "C"
    assert extract_choice_letter("I think it is B", LETTERS) == "B"  # "I" is not a valid choice
    assert extract_choice_letter("E", LETTERS) is None
    assert extract_choice_letter("nothing useful", LETTERS) is None
    assert extract_choice_letter("", LETTERS) is None


def test_mcq_result_rich_fields_and_ties():
    res = Qwen3VLTaylorOracle._mcq_result(
        LETTERS, [math.log(0.5), math.log(0.2), math.log(0.5), math.log(0.1)], 7,
        scoring_protocol="no_prefix", candidate_token_ids=[[1], [2], [3], [4, 5]],
    )
    assert set(res) == RICH_KEYS
    assert res["scoring_protocol"] == "no_prefix" and res["num_visual_tokens"] == 7
    assert res["candidate_prob_mass"] == pytest.approx(1.3)
    assert sum(res["centered_logprobs"]) == pytest.approx(0.0, abs=1e-9)
    assert res["is_tie"] is True and res["tied_indices"] == [0, 2] and res["margin"] == pytest.approx(0.0)
    assert res["pred_idx"] == 0 and res["pred_letter"] == "A"
    assert res["candidate_token_ids"] == [[1], [2], [3], [4, 5]]
    single = Qwen3VLTaylorOracle._mcq_result(["A"], [-0.1], 0)
    assert single["is_tie"] is False and single["tied_indices"] == [0] and math.isinf(single["margin"])
    assert single["scoring_protocol"] == DEFAULT_SCORING_PROTOCOL and single["candidate_token_ids"] == []


# --------------------------------------------------------------------------------------
# 2. Real video timestamps
# --------------------------------------------------------------------------------------


def test_video_metadata_preserves_real_timestamps():
    meta = _video_metadata(4, 2.0, timestamps_sec=[0.0, 2.5, 5.0, 7.5])
    get = (lambda k: meta[k]) if isinstance(meta, dict) else (lambda k: getattr(meta, k))
    assert get("fps") == 10.0
    assert list(get("frames_indices")) == [0, 25, 50, 75]
    assert get("total_num_frames") == 76
    assert get("duration") == pytest.approx(7.6)
    if not isinstance(meta, dict):  # real transformers VideoMetadata
        assert meta.timestamps == pytest.approx([0.0, 2.5, 5.0, 7.5])
    # Legacy behaviour without timestamps / with degenerate ones.
    for m in (_video_metadata(4, 2.0), _video_metadata(4, 2.0, timestamps_sec=[1.0] * 4)):
        g = (lambda k, m=m: m[k]) if isinstance(m, dict) else (lambda k, m=m: getattr(m, k))
        assert g("fps") == 2.0 and list(g("frames_indices")) == [0, 1, 2, 3] and g("duration") == 2.0
    # Non-monotone rounding is made non-decreasing; length mismatch is rejected.
    m = _video_metadata(3, 2.0, timestamps_sec=[0.0, 0.26, 0.24])
    idx = list(m["frames_indices"] if isinstance(m, dict) else m.frames_indices)
    assert idx == sorted(idx) == [0, 3, 3]
    with pytest.raises(ValueError):
        _video_metadata(3, 2.0, timestamps_sec=[0.0, 1.0])


# --------------------------------------------------------------------------------------
# Tiny real Qwen3-VL + processor
# --------------------------------------------------------------------------------------


_ORACLE_CACHE: dict[str, tuple] = {}


def _offline_oracle():
    """Tiny random Qwen3-VL (fp32, CPU) + a real ``Qwen3VLProcessor`` (cached Qwen3 tokenizer)."""
    if "o" in _ORACLE_CACHE:
        return _ORACLE_CACHE["o"]
    transformers = pytest.importorskip("transformers")
    qmod = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    tok = _real_qwen_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=2, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=16,
                           patch_size=16, deepstack_visual_indexes=[0], num_position_embeddings=64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = qmod.Qwen3VLForConditionalGeneration(cfg).eval().requires_grad_(False)
        ip = transformers.Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                                image_mean=[0.5] * 3, image_std=[0.5] * 3)
        vp = Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                   image_mean=[0.5] * 3, image_std=[0.5] * 3)
        processor = Qwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp)
    oracle = Qwen3VLTaylorOracle(model_id="tiny", device="cpu", dtype=torch.float32)
    oracle.model, oracle.processor = model, processor
    _ORACLE_CACHE["o"] = (oracle, model)
    return oracle, model


def _foveal_vit(visual, native_video_mode: bool) -> SparseFovealViT:
    """128px frames, 2x2 macro-regions of 2x2 merged tokens (4x4 HF patches of 16px)."""
    from jepacodec.foveal.sparse_vit import _Qwen3VLBackbone

    grid = SimpleNamespace(native_size=128, patch_size=16, grid_h=2, grid_w=2)
    vit = SparseFovealViT(FovealConfig(backbone="qwen3_vl_4b"), grid, native_video_mode=native_video_mode)
    vit._hf = _Qwen3VLBackbone("tiny", vit, visual=visual)
    return vit


def _frames(T: int, seed: int = 0, H: int = 128, W: int = 128) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (T, 3, H, W), generator=g).float() / 255.0  # uint8-exact


Q, CHOICES = "What is shown in the clip?", ["a cat", "a dog", "a car", "a tree"]


# --------------------------------------------------------------------------------------
# 3. Rich result fields on both scorers + fp32 head
# --------------------------------------------------------------------------------------


def _check_rich(res: dict, protocol: str, n_choices: int = 4) -> None:
    assert set(res) == RICH_KEYS | {"total_seq_len"}
    assert isinstance(res["total_seq_len"], int) and res["total_seq_len"] > 0
    assert res["scoring_protocol"] == protocol
    lp = res["logprobs"]
    assert len(lp) == n_choices and all(math.isfinite(x) and x <= 0 for x in lp)
    assert res["candidate_prob_mass"] == pytest.approx(sum(math.exp(x) for x in lp))
    assert 0.0 < res["candidate_prob_mass"] <= 1.0 + 1e-6
    mean = sum(lp) / len(lp)
    assert res["centered_logprobs"] == pytest.approx([x - mean for x in lp])
    assert res["pred_idx"] in res["tied_indices"]
    assert res["is_tie"] == (len(res["tied_indices"]) > 1)
    assert len(res["candidate_token_ids"]) == n_choices


def test_score_mcq_choices_rich_fields_protocols_and_fp32_head():
    oracle, model = _offline_oracle()
    tok = oracle.processor.tokenizer
    vit = _foveal_vit(model.model.visual, native_video_mode=False)
    with torch.no_grad():
        out = vit.forward_dense(_frames(1)[None])
    kw = dict(coords_tyx=out.coords_tyx[0], tokens_per_region=4)

    default = oracle.score_mcq_choices(out.region_tokens, out.deepstack_tokens, Q, CHOICES, **kw)
    _check_rich(default, "answer_colon_space")
    assert default["candidate_token_ids"] == [tok(f" {l}", add_special_tokens=False).input_ids for l in LETTERS]
    assert default["num_visual_tokens"] == 16

    fp32 = oracle.score_mcq_choices(out.region_tokens, out.deepstack_tokens, Q, CHOICES, fp32_head=True, **kw)
    _check_rich(fp32, "answer_colon_space")
    assert fp32["logprobs"] == pytest.approx(default["logprobs"], abs=1e-5)  # fp32 model: same head

    legacy = oracle.score_mcq_choices(out.region_tokens, out.deepstack_tokens, Q, CHOICES,
                                      scoring_protocol="legacy_split_space", **kw)
    _check_rich(legacy, "legacy_split_space")
    assert legacy["candidate_token_ids"] == [tok(l, add_special_tokens=False).input_ids for l in LETTERS]
    assert legacy["logprobs"] != pytest.approx(default["logprobs"], abs=1e-6)

    blind = oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True, scoring_protocol="no_prefix")
    _check_rich(blind, "no_prefix")
    assert blind["num_visual_tokens"] == 0
    assert blind["candidate_token_ids"] == [tok(l, add_special_tokens=False).input_ids for l in LETTERS]


def test_verify_tokenization_raises_on_boundary_mismatch(monkeypatch):
    oracle, _ = _offline_oracle()
    # Force the broken split under a non-legacy protocol name: verification must catch it.
    monkeypatch.setattr(taylor_mod, "scoring_prefix_and_candidates",
                        lambda letters, proto: ("Answer: ", list(letters)))
    with pytest.raises(RuntimeError, match="tokenise"):
        oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True)
    with pytest.raises(RuntimeError):
        oracle.score_mcq_native_hf(_frames(2), Q, CHOICES, native_video_mode=False)
    # ... and is skipped when disabled.
    res = oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True, verify_tokenization=False)
    assert len(res["logprobs"]) == 4


def test_multi_token_candidates_custom_path_matches_single_token_path():
    """A candidate split into 2 tokens is teacher-forced; the first-token logprob is reused exactly."""
    oracle, _ = _offline_oracle()
    single = oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True)
    # Make candidate B two tokens (" B" + "." ) by patching the protocol helper.
    orig = taylor_mod.scoring_prefix_and_candidates

    def two_tok(letters, proto):
        p, c = orig(letters, proto)
        return p, [c[0], c[1] + ".", c[2], c[3]]

    taylor_mod.scoring_prefix_and_candidates = two_tok
    try:
        multi = oracle.score_mcq_choices(None, None, Q, CHOICES, text_only=True)
    finally:
        taylor_mod.scoring_prefix_and_candidates = orig
    assert len(multi["candidate_token_ids"][1]) == 2
    assert multi["logprobs"][0] == pytest.approx(single["logprobs"][0], abs=1e-5)
    assert multi["logprobs"][1] < single["logprobs"][1]  # extra token can only lower the joint logprob


def test_score_mcq_native_hf_rich_fields_and_fp32_head():
    oracle, _ = _offline_oracle()
    frames = _frames(4, seed=1)
    for mode in (False, True):
        res = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=mode)
        _check_rich(res, "answer_colon_space")
        fp32 = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=mode, fp32_head=True)
        _check_rich(fp32, "answer_colon_space")
        assert fp32["logprobs"] == pytest.approx(res["logprobs"], abs=1e-5)
        legacy = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=mode,
                                            scoring_protocol="legacy_split_space")
        _check_rich(legacy, "legacy_split_space")
        nop = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=mode, scoring_protocol="no_prefix")
        _check_rich(nop, "no_prefix")


def test_native_hf_video_timestamps_reach_the_prompt():
    oracle, _ = _offline_oracle()
    tok = oracle.processor.tokenizer
    frames = _frames(4, seed=2)
    real = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, timestamps_sec=[0.0, 2.5, 5.0, 7.5])
    dflt = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, fps=2.0)
    txt_real = tok.decode(real["input_ids"][0][~real["visual_mask"][0]])
    txt_dflt = tok.decode(dflt["input_ids"][0][~dflt["visual_mask"][0]])
    # Temporal patches (0, 2.5) and (5, 7.5) -> mean 1.25 / 6.25 s -> "<1.2 seconds>" / "<6.2 seconds>".
    assert "<1.2 seconds>" in txt_real and "<6.2 seconds>" in txt_real
    assert "<0.2 seconds>" in txt_dflt and "<6.2 seconds>" not in txt_dflt
    assert real["num_visual_tokens"] == dflt["num_visual_tokens"] == 2 * 16
    s_real = oracle.score_mcq_native_hf(frames, Q, CHOICES, timestamps_sec=[0.0, 2.5, 5.0, 7.5])
    s_dflt = oracle.score_mcq_native_hf(frames, Q, CHOICES)
    assert s_real["logprobs"] != pytest.approx(s_dflt["logprobs"], abs=1e-7)  # timestamps condition the LLM


def test_native_video_prompt_layout_canonical_vs_chat_template():
    """Canonical layout: <t0><vs>pads<ve><t1><vs>pads<ve> (no outer pair), on any transformers version."""
    oracle, _ = _offline_oracle()
    tok = oracle.processor.tokenizer
    vs, ve = tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids("<|vision_end|>")
    frames = _frames(4, seed=6)
    can = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES)
    assert can["video_prompt_style"] == "canonical"
    ids = can["input_ids"][0]
    assert int((ids == vs).sum()) == int((ids == ve).sum()) == 2  # one block per temporal patch
    txt = tok.decode(ids[~can["visual_mask"][0]])
    assert re.search(r"user\n<0\.2 seconds><\|vision_start\|><\|vision_end\|><1\.2 seconds><\|vision_start\|>"
                     r"<\|vision_end\|>What is shown", txt), txt[:200]
    chat = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, video_prompt_style="chat_template")
    n_vs = int((chat["input_ids"][0] == vs).sum())
    assert n_vs in (2, 3)  # transformers >= 5 nests the per-frame blocks in one extra outer pair
    assert chat["num_visual_tokens"] == can["num_visual_tokens"]
    # Both layouts keep Stage-1 / Stage-2 parity.
    for style, sc in (("canonical", can), ("chat_template", chat)):
        s1 = oracle.score_mcq_native_hf(frames, Q, CHOICES, video_prompt_style=style)
        v, d = oracle.extract_hf_visual_features(sc)
        assert _max_diff(s1, oracle.score_mcq_from_hf_scaffold(sc, v, d)) < 1e-4
    with pytest.raises(ValueError):
        oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, video_prompt_style="nested")


# --------------------------------------------------------------------------------------
# 4. Four-stage native parity ladder
# --------------------------------------------------------------------------------------


def _max_diff(a: dict, b: dict) -> float:
    return max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))


@pytest.mark.parametrize("native_video_mode", [False, True])
def test_four_stage_native_parity(native_video_mode):
    oracle, model = _offline_oracle()
    T = 4 if native_video_mode else 2
    S = T // 2 if native_video_mode else T
    frames = _frames(T, seed=3)
    ts = [0.0, 0.5, 1.0, 1.5][:T]

    # ---- Stage 1: unmodified HF processor + model forward.
    s1 = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=native_video_mode, timestamps_sec=ts)
    scaffold = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, native_video_mode=native_video_mode,
                                                   timestamps_sec=ts)
    L = scaffold["input_ids"].shape[1]
    n_vis = S * 16
    assert scaffold["num_visual_tokens"] == n_vis == s1["num_visual_tokens"]
    assert scaffold["position_ids"].shape == (3, 1, L) and scaffold["position_ids_source"] == "get_rope_index"
    assert scaffold["visual_mask"].shape == (1, L) and scaffold["attention_mask"].shape == (1, L)
    grid_key = "video_grid_thw" if native_video_mode else "image_grid_thw"
    assert torch.equal(scaffold["grid_thw"], scaffold["inputs"][grid_key])
    assert scaffold["letters"] == LETTERS and scaffold["candidate_strings"] == [" A", " B", " C", " D"]
    assert scaffold["candidate_token_ids"] == s1["candidate_token_ids"]

    # ---- Stage 2: HF's own vision features replayed through the custom LLM path on the scaffold.
    hf_vis, hf_ds = oracle.extract_hf_visual_features(scaffold)
    assert hf_vis.shape == (n_vis, 16) and hf_ds is not None and len(hf_ds) == 1
    s2 = oracle.score_mcq_from_hf_scaffold(scaffold, hf_vis, hf_ds)
    _check_rich(s2, "answer_colon_space")
    assert s2["num_visual_tokens"] == n_vis
    assert _max_diff(s1, s2) < 1e-4 and s1["pred_idx"] == s2["pred_idx"]

    # ---- Stage 3: custom SparseFovealViT native dense features (region-major -> raster).
    vit = _foveal_vit(model.model.visual, native_video_mode=native_video_mode)
    with torch.no_grad():
        out = vit.forward_native_dense(frames[None])
    assert out.region_tokens.shape == (1, S * 4, 4, 16)
    perm, tok_coords = sort_visual_tokens_raster(out.coords_tyx[0], tokens_per_region=4)
    vis3 = out.region_tokens.reshape(-1, 16)[perm]
    ds3 = [d.reshape(-1, 16)[perm] for d in out.deepstack_tokens]
    # The custom tokens are HF's tokens (same order), to fp32 precision.
    torch.testing.assert_close(vis3, hf_vis.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ds3[0], hf_ds[0].float(), atol=1e-4, rtol=1e-4)
    # Raster token coordinates agree with the scaffold's own M-RoPE (relative to the block start).
    vis_pos = scaffold["visual_mask"][0].nonzero().flatten()
    pos_vis = scaffold["position_ids"][:, 0, vis_pos]  # [3, n_vis]
    per_slot = 16
    for s in range(S):
        blk = pos_vis[:, s * per_slot:(s + 1) * per_slot]
        rel = blk - blk[0, 0]
        assert torch.equal(rel[1:].T, tok_coords[s * per_slot:(s + 1) * per_slot, 1:] - tok_coords[s * per_slot, 1:])
    s3 = oracle.score_mcq_from_hf_scaffold(scaffold, vis3, ds3)
    assert _max_diff(s2, s3) < 1e-4 and s2["pred_idx"] == s3["pred_idx"]

    # ---- Stage 4 at full keep == Stage 3 bit-for-bit.
    s4_full = oracle.score_mcq_from_hf_scaffold(scaffold, vis3, ds3,
                                                keep_visual_mask=torch.ones(n_vis, dtype=torch.bool))
    assert s4_full["logprobs"] == s3["logprobs"]
    assert s4_full == s3

    # ---- Stage 4 at 25 % keep: exact scaffold preservation.
    g = torch.Generator().manual_seed(7)
    keep = torch.zeros(n_vis, dtype=torch.bool)
    keep[torch.randperm(n_vis, generator=g)[: n_vis // 4]] = True
    sp = oracle.sparsify_hf_scaffold(scaffold, keep)
    ids, vm, pos = sp["input_ids"], sp["visual_mask"], sp["position_ids"]
    assert int(vm.sum()) == int(keep.sum()) == n_vis // 4
    assert ids.shape[1] == L - (n_vis - n_vis // 4)
    full_ids, full_vm, full_pos = scaffold["input_ids"], scaffold["visual_mask"], scaffold["position_ids"]
    # Every non-visual token (text, vision delimiters, timestamps) in order, with its exact position.
    assert torch.equal(ids[0][~vm[0]], full_ids[0][~full_vm[0]])
    assert torch.equal(pos[:, 0][:, ~vm[0]], full_pos[:, 0][:, ~full_vm[0]])
    # Every retained visual token keeps its exact HF 3D M-RoPE position.
    assert torch.equal(pos[:, 0][:, vm[0]], full_pos[:, 0, vis_pos[keep]])
    assert torch.equal(ids[0][vm[0]], full_ids[0, vis_pos[keep]])
    if native_video_mode:
        txt = oracle.processor.tokenizer.decode(ids[0][~vm[0]])
        assert "<0.2 seconds>" in txt and "<1.2 seconds>" in txt
        assert txt.count("<|vision_start|>") == S
    s4 = oracle.score_mcq_from_hf_scaffold(scaffold, vis3[keep], [d[keep] for d in ds3], keep_visual_mask=keep)
    _check_rich(s4, "answer_colon_space")
    assert s4["num_visual_tokens"] == n_vis // 4
    assert _max_diff(s4, s3) > 1e-7  # dropping 75 % of the tokens changes the answer distribution
    # Full-length features are accepted too (the kept ones are selected) - identical result.
    s4_auto = oracle.score_mcq_from_hf_scaffold(scaffold, vis3, ds3, keep_visual_mask=keep)
    assert s4_auto["logprobs"] == s4["logprobs"]
    # Wrong feature count is rejected.
    with pytest.raises(ValueError):
        oracle.score_mcq_from_hf_scaffold(scaffold, vis3[:5], None, keep_visual_mask=keep)
    with pytest.raises(ValueError):
        oracle.score_mcq_from_hf_scaffold(scaffold, vis3, ds3, keep_visual_mask=keep[:-1])


def test_scaffold_scorer_multi_token_candidates_match_hf():
    """Multi-token candidates: the scaffold scorer appends monotone positions exactly like HF."""
    oracle, _ = _offline_oracle()
    orig = taylor_mod.scoring_prefix_and_candidates

    def two_tok(letters, proto):
        p, c = orig(letters, proto)
        return p, [x + "." for x in c]

    taylor_mod.scoring_prefix_and_candidates = two_tok
    try:
        frames = _frames(4, seed=4)
        s1 = oracle.score_mcq_native_hf(frames, Q, CHOICES, native_video_mode=True)
        sc = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, native_video_mode=True)
    finally:
        taylor_mod.scoring_prefix_and_candidates = orig
    assert all(len(t) == 2 for t in sc["candidate_token_ids"])
    vis, ds = oracle.extract_hf_visual_features(sc)
    s2 = oracle.score_mcq_from_hf_scaffold(sc, vis, ds)
    assert _max_diff(s1, s2) < 1e-4 and s1["pred_idx"] == s2["pred_idx"]
    s2_fp32 = oracle.score_mcq_from_hf_scaffold(sc, vis, ds, fp32_head=True)
    assert _max_diff(s2, s2_fp32) < 1e-5


# --------------------------------------------------------------------------------------
# 5. Greedy generation
# --------------------------------------------------------------------------------------


def test_generate_mcq_answer_smoke():
    oracle, model = _offline_oracle()
    letters = LETTERS

    def check(res: dict, protocol: str, max_new: int) -> None:
        assert set(res) >= {"text", "pred_letter", "pred_idx", "scoring_protocol"}
        assert isinstance(res["text"], str) and res["scoring_protocol"] == protocol
        assert len(res["generated_token_ids"]) <= max_new
        if res["pred_letter"] is None:
            assert res["pred_idx"] == -1
        else:
            assert res["pred_letter"] in letters and letters[res["pred_idx"]] == res["pred_letter"]
        assert res["pred_letter"] == extract_choice_letter(res["text"], letters)

    blind = oracle.generate_mcq_answer(Q, CHOICES, text_only=True, max_new_tokens=4)
    check(blind, "no_prefix", 4)
    # Greedy decoding is deterministic, and its first token is the argmax of the scoring forward.
    assert oracle.generate_mcq_answer(Q, CHOICES, text_only=True, max_new_tokens=4) == blind

    vit = _foveal_vit(model.model.visual, native_video_mode=False)
    with torch.no_grad():
        out = vit.forward_dense(_frames(1)[None])
    vis = oracle.generate_mcq_answer(Q, CHOICES, out.region_tokens, out.deepstack_tokens,
                                     coords_tyx=out.coords_tyx[0], tokens_per_region=4, max_new_tokens=3,
                                     scoring_protocol="answer_colon_space")
    check(vis, "answer_colon_space", 3)

    frames = _frames(4, seed=5)
    sc = oracle.prepare_native_hf_mcq_inputs(frames, Q, CHOICES, native_video_mode=True, scoring_protocol="no_prefix")
    hf = oracle.generate_mcq_answer(Q, CHOICES, scaffold=sc, max_new_tokens=3)
    check(hf, "no_prefix", 3)
    hv, hd = oracle.extract_hf_visual_features(sc)
    explicit = oracle.generate_mcq_answer(Q, CHOICES, hv, hd, scaffold=sc, max_new_tokens=3)
    assert explicit == hf
    keep = torch.zeros(sc["num_visual_tokens"], dtype=torch.bool)
    keep[::4] = True
    sparse = oracle.generate_mcq_answer(Q, CHOICES, hv, hd, scaffold=sc, keep_visual_mask=keep, max_new_tokens=2)
    check(sparse, "no_prefix", 2)
    # First generated token == argmax of the scaffold forward (no-cache decoding is exact).
    run, prefix_ids, _ = oracle._scaffold_runner(sc, hv, hd, None)
    with torch.no_grad():
        logits = oracle._logits_at(run(prefix_ids), torch.tensor([prefix_ids.shape[1] - 1]))[0, 0]
    stop = oracle._stop_token_ids()
    first = int(logits.argmax())
    if first not in stop:
        assert hf["generated_token_ids"][0] == first
