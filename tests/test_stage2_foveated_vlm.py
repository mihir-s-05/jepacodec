"""Unit & integration tests for Stage 2 Dual-Stream Codec-Foveated LoRA VLM + Zoom Router."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from jepacodec.oracle.taylor import mrope_position_ids_from_coords
from jepacodec.stage2 import (
    DualStreamConfig,
    DualStreamFoveatedBridge,
    LoRALinear,
    ZeroInitStreamAdapter,
    ZoomRouterHead,
    adaptive_token_split,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    zoom_distillation_loss,
)

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class _ToyAttnModel(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return self.mlp(h)


def test_lora_identity_freeze_state_dict_and_merge() -> None:
    torch.manual_seed(0)
    model = _ToyAttnModel(dim=32)
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        base_out = model(x)
        orig_q_weight = model.q_proj.weight.detach().clone()
        orig_mlp_weight = model.mlp.weight.detach().clone()

    replaced = inject_lora(model, r=4, alpha=8.0, dropout=0.0)
    assert replaced == ["k_proj", "o_proj", "q_proj", "v_proj"]
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.mlp, nn.Linear)

    # Exact step-0 identity
    with torch.no_grad():
        lora_out0 = model(x)
    assert torch.equal(lora_out0, base_out)

    # Base weights frozen; only lora_A / lora_B trainable
    for name, p in model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            assert p.requires_grad
        else:
            assert not p.requires_grad

    # Backward & optimizer step update ONLY LoRA params
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    loss = model(x).pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            assert p.grad is not None
        else:
            assert p.grad is None
    opt.step()

    assert torch.equal(model.q_proj.base.weight.detach(), orig_q_weight)
    assert torch.equal(model.mlp.weight.detach(), orig_mlp_weight)

    with torch.no_grad():
        trained_out = model(x)
    assert not torch.allclose(trained_out, base_out)

    # lora_state_dict contains ONLY lora_A / lora_B keys and restores exact outputs
    sd = lora_state_dict(model)
    assert len(sd) == 8
    assert all(k.endswith((".lora_A", ".lora_B")) for k in sd)

    fresh = _ToyAttnModel(dim=32)
    with torch.no_grad():
        fresh.q_proj.weight.copy_(model.q_proj.base.weight)
        fresh.q_proj.bias.copy_(model.q_proj.base.bias)
        fresh.k_proj.weight.copy_(model.k_proj.base.weight)
        fresh.v_proj.weight.copy_(model.v_proj.base.weight)
        fresh.v_proj.bias.copy_(model.v_proj.base.bias)
        fresh.o_proj.weight.copy_(model.o_proj.base.weight)
        fresh.mlp.weight.copy_(model.mlp.weight)
        fresh.mlp.bias.copy_(model.mlp.bias)
    inject_lora(fresh, r=4, alpha=8.0, dropout=0.0)
    load_lora_state_dict(fresh, sd)
    with torch.no_grad():
        reloaded_out = fresh(x)
    assert torch.allclose(reloaded_out, trained_out, atol=1e-6)

    # Error checks on bad keys / shapes
    bad_sd = dict(sd)
    bad_sd.pop("q_proj.lora_A")
    with pytest.raises(KeyError):
        load_lora_state_dict(fresh, bad_sd)
    bad_shape = dict(sd)
    bad_shape["q_proj.lora_A"] = torch.zeros(2, 32)
    with pytest.raises(ValueError):
        load_lora_state_dict(fresh, bad_shape)

    # merge_to_base preserves dtype/device/bias and matches LoRA forward parity
    merged_q = fresh.q_proj.merge_to_base()
    assert isinstance(merged_q, nn.Linear)
    assert merged_q.bias is not None
    assert merged_q.weight.dtype == fresh.q_proj.base.weight.dtype
    assert merged_q.weight.device == fresh.q_proj.base.weight.device
    with torch.no_grad():
        assert torch.allclose(merged_q(x), fresh.q_proj(x), atol=1e-5)


def test_zoom_router_and_distillation_loss() -> None:
    torch.manual_seed(1)
    router = ZoomRouterHead(hidden_dim=64, router_dim=64, router_heads=4, router_layers=2).eval()
    periph = torch.randn(1, 8, 16, 64)
    query = torch.randn(1, 10, 64)
    qmask = torch.ones(1, 10, dtype=torch.bool)
    qmask[0, 7:] = False
    bs_prior = torch.rand(1, 8)

    with torch.no_grad():
        out_plain = router(periph, query)
        out_full = router(periph, query, query_mask=qmask, bitstream_prior=bs_prior)
    assert out_plain.shape == (1, 8, 16)
    assert out_full.shape == (1, 8, 16)
    assert out_full.dtype == torch.float32

    # All-masked query safety (no NaNs)
    all_false = torch.zeros(1, 10, dtype=torch.bool)
    with torch.no_grad():
        out_empty = router(periph, query, query_mask=all_false, bitstream_prior=bs_prior)
    assert torch.isfinite(out_empty).all()

    # CPU latency check (<50 ms)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = router(periph, query, query_mask=qmask, bitstream_prior=bs_prior)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"ZoomRouterHead CPU latency too high: {elapsed_ms:.2f} ms"

    # All-zero teacher fallback -> finite non-NaN loss
    zeros = torch.zeros(1, 8, 16)
    zero_loss = zoom_distillation_loss(out_plain, zeros)
    assert torch.isfinite(zero_loss)

    # Distillation decreases loss substantially over 10 Adam steps
    router.train()
    teacher = torch.zeros(1, 8, 16)
    teacher[0, 3, 5] = 10.0
    teacher[0, 3, 6] = 6.0
    teacher[0, 6, 1] = 4.0
    opt = torch.optim.Adam(router.parameters(), lr=1e-2)
    losses = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        logits = router(periph, query, query_mask=qmask, bitstream_prior=bs_prior)
        loss = zoom_distillation_loss(logits, teacher, temperature=1.0)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    assert losses[-1] < losses[0] * 0.5, f"expected loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_dual_stream_bridge_adapters_alignment_and_masks() -> None:
    torch.manual_seed(2)
    adapter = ZeroInitStreamAdapter(32)
    x = torch.randn(5, 32)
    assert torch.equal(adapter(x), x)
    with torch.no_grad():
        adapter.res_gate.fill_(0.5)
    assert not torch.allclose(adapter(x), x)

    cfg = DualStreamConfig(hidden_dim=32, router_dim=32, router_heads=4, router_layers=1, n_ctx_budget=20, n_fov_regions=8)
    bridge = DualStreamFoveatedBridge(cfg)

    p_tok = torch.randn(40, 32)
    p_coords = torch.stack([torch.arange(40) // 4, torch.arange(40) % 4, (torch.arange(40) // 2) % 4], dim=-1)
    p_ds = [torch.randn(40, 32), torch.randn(40, 32)]

    k_fov = 6
    f_tok = torch.randn(k_fov, 4, 32)
    f_coords = torch.tensor([[0, 1, 2], [2, 0, 1], [1, 3, 0], [3, 2, 2], [4, 1, 1], [5, 0, 0]], dtype=torch.long)
    gates = torch.linspace(0.1, 0.9, k_fov, requires_grad=True)

    # Asymmetric DeepStack: p_ds present, f_ds None
    ds_out = bridge.assemble_dual_stream(
        p_tok, p_coords, p_ds, f_tok, f_coords, None, foveal_gates=gates
    )
    assert ds_out.n_periph == 20
    assert ds_out.n_foveal == 24
    assert ds_out.tokens.shape == (44, 32)
    assert ds_out.tokens.shape[0] <= cfg.n_ctx_budget + 4 * cfg.n_fov_regions
    assert ds_out.coords_tyx.shape == (44, 3)
    assert ds_out.deepstack is not None and len(ds_out.deepstack) == 2
    assert all(d.shape == (44, 32) for d in ds_out.deepstack)
    # Foveal portion of synthesized deepstack is zero
    assert torch.equal(ds_out.deepstack[0][20:], torch.zeros(24, 32))

    # Straight-through gates preserve forward values AND carry gradient back to gates
    ds_no_gate = bridge.assemble_dual_stream(p_tok, p_coords, p_ds, f_tok, f_coords, None)
    assert torch.allclose(ds_out.tokens, ds_no_gate.tokens, atol=1e-6)
    (ds_out.tokens[20:].pow(2).sum()).backward()
    assert gates.grad is not None and float(gates.grad.abs().sum().item()) > 0.0

    # Compatible with M-RoPE position ids (tokens_per_region=1)
    L_vis = ds_out.coords_tyx.shape[0]
    vmask = torch.zeros(1, L_vis + 6, dtype=torch.bool)
    vmask[0, 2 : 2 + L_vis] = True
    pos = mrope_position_ids_from_coords(vmask, ds_out.coords_tyx, tokens_per_region=1)
    assert pos.shape == (3, 1, L_vis + 6)

    # Mask selection modes: sparse_foveal & unified_kf
    T, gh, gw = 16, 4, 4
    valid = torch.ones(gh * gw, dtype=torch.bool)
    valid[-2:] = False
    student_logits = torch.randn(8, 2, 2)
    scene_keys = torch.randn(8, 32)
    for mode in ("sparse_foveal", "unified_kf"):
        mask, info = bridge.select_foveal_mask(
            student_logits,
            scene_keys,
            valid,
            k_regions=20,
            T=T,
            grid_h=gh,
            grid_w=gw,
            hindsight_mask_prob=1.0,
            training=True,
            mode=mode,  # type: ignore[arg-type]
        )
        assert mask.shape == (T, gh * gw)
        assert int(mask.sum().item()) == 20
        assert not bool((mask & ~valid.unsqueeze(0)).any())
        assert info["mode"] == mode
        assert info["hindsight_masked"] is True


def test_train_stage2_foveated_vlm_dry_run_stub(tmp_path: Path) -> None:
    mod = _load_script("train_stage2_foveated_vlm")
    out_dir = tmp_path / "stage2_stub"
    mod.main([
        "--dry-run-stub",
        "--out-dir", str(out_dir),
        "--max-train-examples", "4",
        "--max-eval-examples", "4",
        "--epochs", "2",
        "--grad-accum", "2",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "64",
        "--n-fov-regions", "32",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])

    ckpt_path = out_dir / "best_stage2.pt"
    log_path = out_dir / "train_log.jsonl"
    summary_json_path = out_dir / "stage2_summary.json"
    summary_md_path = out_dir / "stage2_summary.md"
    assert ckpt_path.is_file()
    assert log_path.is_file()
    assert summary_json_path.is_file()
    assert summary_md_path.is_file()

    logs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logs) >= 2

    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    for key in ("dual_stream_step0", "dual_stream_trained"):
        assert key in summary
        assert summary[key]["router_ms"] >= 0.0
        assert summary[key]["scout_llm_ms"] == 0.0
        assert "zoom_router_recall@8" in summary[key]
        assert "accuracy" in summary[key]
    assert summary["checkpoint_bytes"] > 0

    # Reload best_stage2.pt cleanly into fresh LoRA-injected stub + DualStreamFoveatedBridge
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ds_cfg = DualStreamConfig(**saved["config"]["dual_stream"])
    fresh_bridge = DualStreamFoveatedBridge(ds_cfg)
    fresh_bridge.load_state_dict(saved["bridge_state_dict"], strict=True)

    fresh_scorer = mod.StubStage2Scorer(dim=saved["config"]["stub_dim"], seed=0)
    inject_lora(
        fresh_scorer,
        r=saved["config"]["lora_r"],
        alpha=saved["config"]["lora_alpha"],
        dropout=saved["config"]["lora_dropout"],
    )
    load_lora_state_dict(fresh_scorer, saved["lora_state_dict"])


def test_assemble_dual_stream_mrope_coord_scaling() -> None:
    S_c, Hc, Wc = 32, 3, 4
    T_tgt, H_tgt, W_tgt = 64, 16, 16
    cfg = DualStreamConfig(
        hidden_dim=16, router_dim=16, router_heads=4, router_layers=1,
        n_ctx_budget=S_c * Hc * Wc, n_fov_regions=8,
    )
    bridge = DualStreamFoveatedBridge(cfg)

    ts = torch.arange(S_c).repeat_interleave(Hc * Wc)
    ys = torch.arange(Hc).repeat_interleave(Wc).repeat(S_c)
    xs = torch.arange(Wc).repeat(S_c * Hc)
    p_coords = torch.stack([ts, ys, xs], dim=-1)
    p_tok = torch.randn(S_c * Hc * Wc, 16)
    f_tok = torch.randn(4, 16)
    f_coords = torch.tensor([[0, 0, 0], [21, 5, 7], [42, 10, 12], [63, 15, 15]], dtype=torch.long)

    ds = bridge.assemble_dual_stream(
        p_tok,
        p_coords,
        None,
        f_tok,
        f_coords,
        None,
        periph_grid_shw=(S_c, Hc, Wc),
        target_grid_thw=(T_tgt, H_tgt, W_tgt),
    )
    p_scaled = ds.coords_tyx[: ds.n_periph]
    assert int(p_scaled[:, 0].min().item()) == 0
    assert int(p_scaled[:, 0].max().item()) == T_tgt - 1
    assert int(p_scaled[:, 1].min().item()) >= 0
    assert int(p_scaled[:, 1].max().item()) <= H_tgt - 1
    assert int(p_scaled[:, 2].min().item()) >= 0
    assert int(p_scaled[:, 2].max().item()) <= W_tgt - 1
    # Endpoints / centers match the exact scaling formula
    assert set(p_scaled[:, 1].unique().tolist()) == {2, 8, 13}
    assert set(p_scaled[:, 2].unique().tolist()) == {2, 6, 10, 14}


def test_encode_sparse_active_matches_full_encode_sparse() -> None:
    from types import SimpleNamespace

    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")
    device = torch.device("cpu")
    ns = SimpleNamespace(
        grid=8,
        native_size=128,
        patch_size=4,
        stub_dim=32,
        seed=7,
        model_id="stub",
    )
    backend = lv.StubLongVideoBackend(ns, device)

    T, g = 16, 8
    frames_u8 = torch.randint(0, 256, (T, 3, 128, 128), dtype=torch.uint8)
    frames_float = frames_u8.float() / 255.0

    mask_cpu = torch.zeros((T, g * g), dtype=torch.bool)
    mask_cpu[1, [0, 5, 17]] = True
    mask_cpu[4, [2, 63]] = True
    mask_cpu[13, [10, 11, 20, 42]] = True

    tok_full, _ds_full, coords_full = backend.encode_sparse(frames_float, mask_cpu)
    tok_act, _ds_act, coords_act = mod._encode_sparse_active(backend, frames_u8, mask_cpu, g, device)

    assert torch.equal(coords_act, coords_full)
    assert torch.equal(tok_act, tok_full)


def test_cache_excludes_frames_512_and_includes_choices(tmp_path: Path) -> None:
    from types import SimpleNamespace

    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")
    p2f = _load_script("eval_p2_downstream")
    device = torch.device("cpu")
    args = SimpleNamespace(
        grid=8,
        native_size=128,
        patch_size=4,
        stub_dim=32,
        seed=3,
        model_id="stub",
        num_frames=8,
        scout_tpf=8,
        dry_run_stub=True,
    )
    backend = lv.StubLongVideoBackend(args, device)
    items = p2f.synthetic_mcq_items(2, args.seed)
    video_frames_u8: dict[str, torch.Tensor] = {}
    video_periph_cache: dict[str, dict[str, object]] = {}
    cache_dir = tmp_path / "cache"

    entry = mod._load_or_build_item_cache(
        items[0], backend, args, device, cache_dir, video_frames_u8, video_periph_cache
    )
    assert "frames_512" not in entry
    assert video_frames_u8[str(items[0].video_id)].dtype == torch.uint8

    saved_files = list(cache_dir.glob("*.pt"))
    assert len(saved_files) == 1
    disk_entry = torch.load(saved_files[0], map_location="cpu", weights_only=False)
    assert "frames_512" not in disk_entry


def test_split_manifest_by_video_disjoint_stratified_and_deterministic(tmp_path: Path) -> None:
    splitter = _load_script("split_manifest_by_video")
    rows = []
    # 2 duration buckets, 10 videos in bucket 60 and 2 videos in bucket 600 (multiple items per video)
    for i in range(10):
        vid = f"v60_{i}"
        rows.append({"example_id": f"{vid}_a", "video_id": vid, "metadata": {"duration_group": 60}})
        rows.append({"example_id": f"{vid}_b", "video_id": vid, "metadata": {"duration_group": 60}})
    for i in range(2):
        vid = f"v600_{i}"
        # Test modal bucket assignment (two 600, one 15 -> 600) and top-level fallback on another row
        rows.append({"example_id": f"{vid}_a", "video_id": vid, "metadata": {"duration_group": 600}})
        rows.append({"example_id": f"{vid}_b", "video_id": vid, "duration_group": 600})
        rows.append({"example_id": f"{vid}_c", "video_id": vid, "metadata": {"duration_group": 15}})

    in_path = tmp_path / "manifest.jsonl"
    train_a = tmp_path / "train_a.jsonl"
    eval_a = tmp_path / "eval_a.jsonl"
    train_b = tmp_path / "train_b.jsonl"
    eval_b = tmp_path / "eval_b.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    splitter.main([
        "--input", str(in_path),
        "--train-out", str(train_a),
        "--eval-out", str(eval_a),
        "--eval-frac", "0.30",
        "--stratify-key", "duration_group",
        "--seed", "42",
    ])
    splitter.main([
        "--input", str(in_path),
        "--train-out", str(train_b),
        "--eval-out", str(eval_b),
        "--eval-frac", "0.30",
        "--stratify-key", "duration_group",
        "--seed", "42",
    ])

    assert train_a.read_text(encoding="utf-8") == train_b.read_text(encoding="utf-8")
    assert eval_a.read_text(encoding="utf-8") == eval_b.read_text(encoding="utf-8")

    tr_rows = [json.loads(line) for line in train_a.read_text(encoding="utf-8").splitlines() if line.strip()]
    ev_rows = [json.loads(line) for line in eval_a.read_text(encoding="utf-8").splitlines() if line.strip()]
    tr_vids = {r["video_id"] for r in tr_rows}
    ev_vids = {r["video_id"] for r in ev_rows}

    assert not (tr_vids & ev_vids)
    assert len(tr_rows) + len(ev_rows) == len(rows)
    assert len(tr_vids | ev_vids) == 12
    assert len([v for v in ev_vids if v.startswith("v60_")]) == 3
    assert len([v for v in ev_vids if v.startswith("v600_")]) == 1


def test_split_manifest_by_video_min_one_eval_when_singletons(tmp_path: Path) -> None:
    splitter = _load_script("split_manifest_by_video")
    rows = [
        {"example_id": "e1", "video_id": "v1", "duration_group": 15},
        {"example_id": "e2", "video_id": "v2", "duration_group": 60},
    ]
    tr_rows, ev_rows, _stats = splitter.split_rows_by_video(rows, eval_frac=0.30, seed=0)
    tr_vids = {r["video_id"] for r in tr_rows}
    ev_vids = {r["video_id"] for r in ev_rows}
    assert len(tr_vids) == 1
    assert len(ev_vids) == 1
    assert not (tr_vids & ev_vids)


def test_zoom_distillation_loss_sharpening_and_validation() -> None:
    torch.manual_seed(11)
    teacher = torch.tensor([[1.0, 2.0, 8.0, 0.5]], dtype=torch.float32)
    student = torch.zeros(1, 4, requires_grad=True)

    # sharpen_weight=0.0 matches sharpen_power=1.0 (pure base distribution)
    loss_w0 = zoom_distillation_loss(student, teacher, temperature=1.0, sharpen_weight=0.0, sharpen_power=2.0)
    loss_p1 = zoom_distillation_loss(student, teacher, temperature=1.0, sharpen_weight=0.5, sharpen_power=1.0)
    assert torch.allclose(loss_w0, loss_p1, atol=1e-6)

    # Sharpened target puts more mass on the peak -> exact optimal logits have higher peak logit gap
    p_base = teacher / teacher.sum(dim=-1, keepdim=True)
    t_sharp = teacher.pow(2.0)
    p_sharp = t_sharp / t_sharp.sum(dim=-1, keepdim=True)
    p_blend = 0.5 * p_base + 0.5 * p_sharp
    assert float(p_blend[0, 2].item()) > float(p_base[0, 2].item())

    # Zero KL when student log_probs equal the exact blended sharpened target
    exact_logits = p_blend.clamp_min(1e-12).log().requires_grad_(True)
    loss_zero_kl = zoom_distillation_loss(
        exact_logits, teacher, temperature=1.0, sharpen_weight=0.5, sharpen_power=2.0
    )
    assert float(loss_zero_kl.item()) < 1e-6
    loss_zero_kl.backward()
    assert exact_logits.grad is not None and torch.isfinite(exact_logits.grad).all()

    # Non-zero loss on base-optimal logits confirms target is genuinely sharpened
    base_logits = p_base.clamp_min(1e-12).log()
    loss_base_vs_sharp = zoom_distillation_loss(
        base_logits, teacher, temperature=1.0, sharpen_weight=0.5, sharpen_power=2.0
    )
    assert float(loss_base_vs_sharp.item()) > 1e-3

    # NaN / Inf / negative teacher values cleaned safely & produce finite grads
    dirty_teacher = torch.tensor([[float("nan"), float("inf"), -3.0, 5.0]])
    s_dirty = torch.randn(1, 4, requires_grad=True)
    loss_dirty = zoom_distillation_loss(s_dirty, dirty_teacher, sharpen_weight=0.5, sharpen_power=2.0)
    assert torch.isfinite(loss_dirty)
    loss_dirty.backward()
    assert s_dirty.grad is not None and torch.isfinite(s_dirty.grad).all()

    # Parameter validation
    for bad_w in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            zoom_distillation_loss(student, teacher, sharpen_weight=bad_w)
    for bad_p in (0.0, -2.0, float("nan")):
        with pytest.raises(ValueError):
            zoom_distillation_loss(student, teacher, sharpen_power=bad_p)
    for bad_t in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            zoom_distillation_loss(student, teacher, temperature=bad_t)


def test_qwen3vl_position_embeddings_single_frame_reuse_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from jepacodec.foveal import sparse_vit as sv

    torch.manual_seed(17)
    D, rot_dim = 16, 4
    S, Hp, Wp = 5, 4, 4
    frame_tok = Hp * Wp
    gidx = torch.tensor([0, 3, 15, frame_tok + 3, 2 * frame_tok + 7, 4 * frame_tok + 15], dtype=torch.long)
    grid_multi = torch.tensor([[1, Hp, Wp]], dtype=torch.long).repeat(S, 1)
    hidden_in = torch.randn(gidx.numel(), D)

    # Shared deterministic tables per token coordinate
    pe_table = torch.randn(frame_tok, D)
    rot_table = torch.randn(frame_tok, rot_dim)

    def _mock_fast_pos(grid_thw: torch.Tensor) -> torch.Tensor:
        out = []
        for row in grid_thw.tolist():
            n = row[0] * row[1] * row[2]
            out.append(pe_table[:n])
        return torch.cat(out, dim=0)

    def _mock_rot_pos(grid_thw: torch.Tensor) -> torch.Tensor:
        out = []
        for row in grid_thw.tolist():
            n = row[0] * row[1] * row[2]
            out.append(rot_table[:n])
        return torch.cat(out, dim=0)

    # Branch 1: transformers 4.x path (interp_fn is None)
    monkeypatch.setattr(sv, "_qwen_vision_helpers", lambda: (None, None))
    seen_grids_4x: list[int] = []

    class _MockVisual4x(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(patch_size=16, temporal_patch_size=2, spatial_merge_size=2, hidden_size=D, out_hidden_size=D)

        def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
            seen_grids_4x.append(int(grid_thw.shape[0]))
            return _mock_fast_pos(grid_thw)

        def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
            seen_grids_4x.append(int(grid_thw.shape[0]))
            return _mock_rot_pos(grid_thw)

    owner = types.SimpleNamespace(patch_size=16, embed_dim=D, temporal_patch_size=2)
    bb4 = sv._Qwen3VLBackbone("mock", owner, visual=_MockVisual4x())  # type: ignore[arg-type]

    # Optimized multi-frame path must pass 1-row grid and match full unoptimized reference bit-for-bit
    h_opt, (cos_opt, sin_opt) = bb4._position_embeddings(grid_multi, gidx, hidden_in.clone())
    assert seen_grids_4x == [1, 1]

    # Full unoptimized reference (gidx=None -> full grid, then index)
    full_h = torch.zeros(S * frame_tok, D)
    h_ref_all, (cos_ref_all, sin_ref_all) = bb4._position_embeddings(grid_multi, None, full_h)
    assert torch.equal(h_opt, hidden_in + h_ref_all[gidx])
    assert torch.equal(cos_opt, cos_ref_all[gidx])
    assert torch.equal(sin_opt, sin_ref_all[gidx])

    # Branch 2: interp_fn + posid_fn path with rotary_pos_emb
    seen_grids_5x: list[int] = []
    pos_embed_layer = nn.Embedding(frame_tok, D)
    idx_table = torch.randint(0, frame_tok, (frame_tok, 4))
    wt_table = torch.rand(frame_tok, 4)

    def _mock_interp(grid_thw: torch.Tensor, **kw):
        seen_grids_5x.append(int(grid_thw.shape[0]))
        return idx_table.repeat(int(grid_thw.shape[0]), 1), wt_table.repeat(int(grid_thw.shape[0]), 1)

    def _mock_posid(grid_thw: torch.Tensor, spatial_merge_size: int, **kw):
        seen_grids_5x.append(int(grid_thw.shape[0]))
        return torch.arange(frame_tok, dtype=torch.long).repeat(int(grid_thw.shape[0]))

    monkeypatch.setattr(sv, "_qwen_vision_helpers", lambda: (_mock_interp, _mock_posid))

    class _MockVisual5x(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(patch_size=16, temporal_patch_size=2, spatial_merge_size=2, hidden_size=D, out_hidden_size=D)
            self.num_grid_per_side = 4
            self.spatial_merge_size = 2
            self.pos_embed = pos_embed_layer

        def rotary_pos_emb(self, pos_ids: torch.Tensor) -> torch.Tensor:
            return rot_table[pos_ids]

    bb5 = sv._Qwen3VLBackbone("mock", owner, visual=_MockVisual5x())  # type: ignore[arg-type]
    h5_opt, (cos5_opt, sin5_opt) = bb5._position_embeddings(grid_multi, gidx, hidden_in.clone())
    assert seen_grids_5x == [1, 1]

    h5_ref_all, (cos5_ref_all, sin5_ref_all) = bb5._position_embeddings(grid_multi, None, torch.zeros(S * frame_tok, D))
    assert torch.equal(h5_opt, hidden_in + h5_ref_all[gidx])
    assert torch.equal(cos5_opt, cos5_ref_all[gidx])
    assert torch.equal(sin5_opt, sin5_ref_all[gidx])

    # Non-identical grid rows must NOT trigger 1-frame shortcut
    grid_hetero = torch.tensor([[1, Hp, Wp], [1, Hp, Wp + 2]], dtype=torch.long)
    seen_grids_5x.clear()
    _ = bb5._position_embeddings(grid_hetero, torch.tensor([0, 1]), hidden_in[:2].clone())
    assert seen_grids_5x == [2, 2]


def test_video_frame_lru_eviction_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")

    lru = mod._VideoFrameLRU(max_videos=2)
    t_a = torch.full((2, 3, 8, 8), 1, dtype=torch.uint8)
    t_b = torch.full((2, 3, 8, 8), 2, dtype=torch.uint8)
    t_c = torch.full((2, 3, 8, 8), 3, dtype=torch.uint8)
    lru["a"] = t_a
    lru["b"] = t_b
    assert len(lru) == 2 and lru.evictions == 0
    # Access "a" so "b" becomes LRU
    assert torch.equal(lru["a"], t_a)
    lru["c"] = t_c
    assert len(lru) == 2
    assert lru.evictions == 1
    assert "a" in lru and "c" in lru and "b" not in lru

    # Transparent reload via _ensure_video_frames_u8
    calls: list[str] = []

    def _fake_load(item, args):
        calls.append(str(item.video_id))
        val = 0.25 if item.video_id == "b" else 0.75
        return torch.full((2, 3, 16, 16), val, dtype=torch.float32), [0.0, 1.0]

    monkeypatch.setattr(lv, "load_raw_video", _fake_load)
    args = SimpleNamespace(native_size=16)
    item_b = SimpleNamespace(video_id="b")
    mod._ensure_video_frames_u8(item_b, args, lru)
    assert calls == ["b"]
    assert "b" in lru and "c" in lru and "a" not in lru
    assert lru.evictions == 2
    # Already cached -> no reload
    mod._ensure_video_frames_u8(item_b, args, lru)
    assert calls == ["b"]


def test_stage2_multi_manifest_warmup_lazy_extra_eval_and_eval_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")

    def _write_manifest(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def _row(ex_id: str, vid: str, dataset: str, dg: int = 60, ans: int = 0) -> dict:
        return {
            "example_id": ex_id,
            "video_id": vid,
            "dataset": dataset,
            "task": "qa",
            "question": f"What happens in {ex_id}?",
            "choices": ["optA", "optB", "optC", "optD"],
            "answer_idx": ans,
            "video_path": "",
            "metadata": {"duration_group": dg},
        }

    # Include an intentional overlap with eval (v_eval_1) and extra_eval (v_extra_1)
    tr_a = tmp_path / "lvb_train.jsonl"
    tr_b = tmp_path / "mme_train.jsonl"
    ev_main = tmp_path / "lvb_eval.jsonl"
    ev_extra = tmp_path / "mme_eval.jsonl"
    _write_manifest(tr_a, [
        _row("ta1", "v_tr_a1", "lvb", 60, 0),
        _row("ta2", "v_tr_a1", "lvb", 60, 1),
        _row("ta_leak_main", "v_eval_1", "lvb", 60, 2),
        _row("ta3", "v_tr_a2", "lvb", 600, 3),
    ])
    _write_manifest(tr_b, [
        _row("tb1", "v_tr_b1", "mme", 60, 1),
        _row("tb_leak_extra", "v_extra_1", "mme", 60, 0),
        _row("tb2", "v_tr_b2", "mme", 600, 2),
    ])
    _write_manifest(ev_main, [
        _row("e1", "v_eval_1", "lvb", 60, 0),
        _row("e2", "v_eval_2", "lvb", 600, 1),
    ])
    _write_manifest(ev_extra, [
        _row("x1", "v_extra_1", "mme", 60, 2),
        _row("x2", "v_extra_2", "mme", 600, 3),
    ])

    def _fake_load_raw_video(item, args):
        g = torch.Generator(device="cpu").manual_seed(mod.stable_seed("test-vid", item.video_id))
        T, S = int(args.num_frames), int(args.native_size)
        return torch.rand(T, 3, S, S, generator=g, dtype=torch.float32), [float(i) for i in range(T)]

    monkeypatch.setattr(lv, "load_raw_video", _fake_load_raw_video)

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "run"
    mod.main([
        "--dry-run-stub",
        "--train-manifest", f"{tr_a},{tr_b}",
        "--max-per-train-manifest", "10",
        "--eval-manifest", str(ev_main),
        "--extra-eval-manifests", f"mme_eval={ev_extra}",
        "--cache-dir", str(cache_dir),
        "--lazy-item-cache",
        "--max-ram-videos", "2",
        "--router-warmup-epochs", "2",
        "--router-warmup-batch-size", "2",
        "--out-dir", str(out_dir),
        "--max-train-examples", "20",
        "--max-eval-examples", "10",
        "--epochs", "1",
        "--grad-accum", "2",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "64",
        "--n-fov-regions", "32",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])

    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    # Strict video-disjoint guard dropped both overlapping videos (v_eval_1 and v_extra_1)
    assert summary["n_train"] == 5
    assert summary["n_eval"] == 2
    assert "dual_stream_router_warmed" in summary
    assert summary["router_warmup"]["epochs"] == 2
    assert "mme_eval" in summary["extra_eval_step0"]
    assert "mme_eval" in summary["extra_eval_router_warmed"]
    assert "mme_eval" in summary["extra_eval_trained"]
    assert summary["dual_stream_trained"]["per_dataset"] == {"lvb": summary["dual_stream_trained"]["accuracy"]}
    assert "mme" in summary["extra_eval_trained"]["mme_eval"]["per_dataset"]
    assert (out_dir / "eval_records_router_warmed.jsonl").is_file()
    assert (out_dir / "eval_records_mme_eval_step0.jsonl").is_file()
    assert (out_dir / "eval_records_mme_eval_router_warmed.jsonl").is_file()
    assert (out_dir / "eval_records_mme_eval_trained.jsonl").is_file()
    md = (out_dir / "stage2_summary.md").read_text(encoding="utf-8")
    assert "dual_stream_router_warmed" in md
    assert "extra:mme_eval (router_warmed)" in md

    # Now test --eval-only --checkpoint reusing the saved best_stage2.pt + lazy cache
    eval_out = tmp_path / "eval_only"
    ckpt = out_dir / "best_stage2.pt"
    mod.main([
        "--dry-run-stub",
        "--eval-only",
        "--checkpoint", str(ckpt),
        "--eval-manifest", str(ev_main),
        "--extra-eval-manifests", f"mme_eval={ev_extra}",
        "--cache-dir", str(cache_dir),
        "--lazy-item-cache",
        "--max-ram-videos", "2",
        "--out-dir", str(eval_out),
        "--max-eval-examples", "10",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "64",
        "--n-fov-regions", "32",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])
    ev_summary = json.loads((eval_out / "stage2_summary.json").read_text(encoding="utf-8"))
    assert ev_summary["eval_only"] is True
    assert ev_summary["n_train"] == 0
    assert ev_summary["n_eval"] == 2
    assert ev_summary["optimizer_steps"] == 0
    assert abs(ev_summary["dual_stream_trained"]["accuracy"] - summary["dual_stream_trained"]["accuracy"]) < 1e-6
    assert abs(
        ev_summary["extra_eval_trained"]["mme_eval"]["accuracy"]
        - summary["extra_eval_trained"]["mme_eval"]["accuracy"]
    ) < 1e-6


def test_video_periph_cache_bounded_to_two_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")
    device = torch.device("cpu")
    args = SimpleNamespace(
        grid=8,
        native_size=128,
        patch_size=4,
        stub_dim=32,
        seed=5,
        model_id="stub",
        num_frames=8,
        scout_tpf=8,
        dry_run_stub=True,
    )
    backend = lv.StubLongVideoBackend(args, device)
    lru = mod._VideoFrameLRU(max_videos=4)
    vcache: dict[str, dict[str, object]] = {}

    def _fake_load(item, _args):
        return torch.rand(8, 3, 128, 128), [float(i) for i in range(8)]

    monkeypatch.setattr(lv, "load_raw_video", _fake_load)
    for vid in ("v1", "v2", "v3", "v4"):
        it = SimpleNamespace(video_id=vid, video_path="", synth=None)
        mod._get_or_build_video_periph(it, backend, args, device, lru, vcache)
        assert len(vcache) <= 2
    assert list(vcache.keys()) == ["v3", "v4"]


def test_adaptive_token_split_and_n_ctx_override() -> None:
    # Standard 1024-token budget across short / medium / long / fallback durations
    assert adaptive_token_split(10.0, 1024) == (64, 240)
    assert adaptive_token_split(45.0, 1024) == (64, 240)
    assert adaptive_token_split(45.1, 1024) == (128, 224)
    assert adaptive_token_split(180.0, 1024) == (128, 224)
    assert adaptive_token_split(180.1, 1024) == (256, 192)
    assert adaptive_token_split(1200.0, 1024) == (256, 192)
    assert adaptive_token_split(None, 1024) == (256, 192)
    assert adaptive_token_split(0.0, 1024) == (256, 192)
    assert adaptive_token_split(-12.0, 1024) == (256, 192)
    assert adaptive_token_split(float("nan"), 1024) == (256, 192)

    for dur in (10.0, 45.0, 90.0, 180.0, 600.0, None, 0.0, float("nan")):
        n_ctx, n_fov = adaptive_token_split(dur, 1024)
        assert n_fov >= 1
        assert n_ctx + 4 * n_fov == 1024

    # Small stub budgets clamp cleanly while keeping n_fov >= 1 and <= total_tokens
    for total in (4, 8, 64, 192, 102):
        for dur in (5.0, 90.0, 500.0, None):
            n_ctx, n_fov = adaptive_token_split(dur, total)
            assert n_fov >= 1
            assert n_ctx >= 0
            assert n_ctx + 4 * n_fov <= total
            if total % 4 == 0 and n_ctx % 4 == 0:
                assert n_ctx + 4 * n_fov == total

    with pytest.raises(ValueError):
        adaptive_token_split(30.0, 3)

    # n_ctx_override works without mutating bridge.cfg.n_ctx_budget
    cfg = DualStreamConfig(hidden_dim=16, router_dim=16, router_heads=4, router_layers=1, n_ctx_budget=20, n_fov_regions=8)
    bridge = DualStreamFoveatedBridge(cfg)
    p_tok = torch.randn(32, 16)
    p_coords = torch.zeros(32, 3, dtype=torch.long)
    f_tok = torch.randn(4, 16)
    f_coords = torch.zeros(4, 3, dtype=torch.long)
    out_zero = bridge.assemble_dual_stream(p_tok, p_coords, None, f_tok, f_coords, None, n_ctx_override=0)
    assert out_zero.n_periph == 0
    assert out_zero.n_foveal == 4
    out_custom = bridge.assemble_dual_stream(p_tok, p_coords, None, f_tok, f_coords, None, n_ctx_override=8)
    assert out_custom.n_periph == 8
    assert out_custom.n_foveal == 4
    assert bridge.cfg.n_ctx_budget == 20


def test_phase3_router_freeze_bit_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")

    orig_warmup = mod._warmup_zoom_router
    warmed_router_sd: dict[str, torch.Tensor] = {}

    def _spy_warmup(bridge, train_data, eval_data, args, device):
        stats = orig_warmup(bridge, train_data, eval_data, args, device)
        warmed_router_sd.clear()
        for k, v in bridge.zoom_router.state_dict().items():
            warmed_router_sd[k] = v.detach().cpu().clone()
        return stats

    monkeypatch.setattr(mod, "_warmup_zoom_router", _spy_warmup)

    def _fake_load_raw_video(item, args):
        g = torch.Generator(device="cpu").manual_seed(mod.stable_seed("freeze-vid", item.video_id))
        T, S = int(args.num_frames), int(args.native_size)
        return torch.rand(T, 3, S, S, generator=g, dtype=torch.float32), [float(i) for i in range(T)]

    monkeypatch.setattr(lv, "load_raw_video", _fake_load_raw_video)

    out_dir = tmp_path / "router_freeze"
    mod.main([
        "--dry-run-stub",
        "--out-dir", str(out_dir),
        "--max-train-examples", "6",
        "--max-eval-examples", "4",
        "--router-warmup-epochs", "2",
        "--router-warmup-batch-size", "2",
        "--router-phase3-lr-scale", "0.0",
        "--epochs", "2",
        "--grad-accum", "2",
        "--lr-lora", "1e-2",
        "--lr-bridge", "1e-2",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "64",
        "--n-fov-regions", "32",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])

    assert warmed_router_sd, "expected Phase 2.5 router warmup spy to run"
    saved = torch.load(out_dir / "best_stage2.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["router_phase3_lr_scale"] == 0.0

    # zoom_router weights must be bit-for-bit identical before and after Phase 3
    for k, ref_tensor in warmed_router_sd.items():
        saved_tensor = saved["bridge_state_dict"][f"zoom_router.{k}"]
        assert torch.equal(saved_tensor, ref_tensor), f"zoom_router.{k} drifted during Phase 3!"

    # LoRA lora_B weights must have updated away from exact zero init
    lora_b_norms = [
        float(v.float().abs().sum().item())
        for k, v in saved["lora_state_dict"].items()
        if k.endswith(".lora_B")
    ]
    assert lora_b_norms and max(lora_b_norms) > 0.0

    # Stream adapters (res_gate / type_gate) must have updated away from exact zero init
    adapter_gate_vals = [
        float(saved["bridge_state_dict"][k].float().abs().item())
        for k in (
            "periph_adapter.res_gate",
            "periph_adapter.type_gate",
            "foveal_adapter.res_gate",
            "foveal_adapter.type_gate",
        )
    ]
    assert max(adapter_gate_vals) > 0.0

    logs = [
        json.loads(line)
        for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert logs and all(row["lr_router"] == 0.0 for row in logs)


def test_adaptive_ctx_combined_eval_and_contextual_query_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")

    # _cache_key separates contextual vs input modes
    dummy_item = SimpleNamespace(example_id="e1", video_id="v1")
    args_ctx = SimpleNamespace(
        num_frames=16, scout_tpf=8, grid=8, native_size=128, patch_size=4,
        model_id="stub", dry_run_stub=True, query_embed_mode="contextual",
    )
    args_inp = SimpleNamespace(
        num_frames=16, scout_tpf=8, grid=8, native_size=128, patch_size=4,
        model_id="stub", dry_run_stub=True, query_embed_mode="input",
    )
    assert mod._cache_key(dummy_item, args_ctx) != mod._cache_key(dummy_item, args_inp)

    def _write_manifest(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def _row(ex_id: str, vid: str, dur: float, ans: int = 0) -> dict:
        return {
            "example_id": ex_id,
            "video_id": vid,
            "dataset": "lvb",
            "task": "qa",
            "question": f"Q {ex_id}?",
            "choices": ["A", "B", "C", "D"],
            "answer_idx": ans,
            "video_path": "",
            "metadata": {"duration": dur, "duration_group": int(dur)},
        }

    tr_m = tmp_path / "train.jsonl"
    ev_m = tmp_path / "eval.jsonl"
    ex_m = tmp_path / "extra.jsonl"
    _write_manifest(tr_m, [_row("t1", "vt1", 20.0, 0), _row("t2", "vt2", 100.0, 1), _row("t3", "vt3", 400.0, 2)])
    _write_manifest(ev_m, [_row("e1", "ve1", 25.0, 0), _row("e2", "ve2", 120.0, 1), _row("e3", "ve3", 500.0, 2)])
    _write_manifest(ex_m, [_row("x1", "vx1", 30.0, 1), _row("x2", "vx2", 300.0, 3)])

    # Return duration from item.metadata so short/medium/long splits are exercised
    def _fake_load_raw_video(item, args):
        g = torch.Generator(device="cpu").manual_seed(mod.stable_seed("adapt-vid", item.video_id))
        T, S = int(args.num_frames), int(args.native_size)
        dur = float((item.metadata or {}).get("duration", 300.0))
        times = [dur * (i / max(1, T - 1)) for i in range(T)]
        return torch.rand(T, 3, S, S, generator=g, dtype=torch.float32), times

    monkeypatch.setattr(lv, "load_raw_video", _fake_load_raw_video)

    out_dir = tmp_path / "adaptive_run"
    cache_dir = tmp_path / "cache"
    mod.main([
        "--dry-run-stub",
        "--train-manifest", str(tr_m),
        "--eval-manifest", str(ev_m),
        "--extra-eval-manifests", f"extra_h={ex_m}",
        "--cache-dir", str(cache_dir),
        "--out-dir", str(out_dir),
        "--query-embed-mode", "contextual",
        "--adaptive-ctx-budget",
        "--select-on-combined-eval",
        "--router-warmup-epochs", "1",
        "--router-warmup-batch-size", "2",
        "--epochs", "2",
        "--grad-accum", "2",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "256",
        "--n-fov-regions", "192",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])

    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["query_embed_mode"] == "contextual"
    assert summary["config"]["adaptive_ctx_budget"] is True
    assert "val_sel_acc" in summary["best_metric"]
    assert "extra_h" in summary["best_metric"]["extra_val_acc"]
    assert "query_enc_ms" in summary["dual_stream_trained"]

    recs = [
        json.loads(line)
        for line in (out_dir / "eval_records_trained.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["example_id"]: r for r in recs}
    # short=25s -> 64 ctx + 240*4=960 fov; medium=120s -> 128 ctx + 224*4=896 fov; long=500s -> 256 ctx + 192*4=768 fov
    assert by_id["e1"]["n_foveal"] == 960
    assert by_id["e2"]["n_foveal"] == 896
    assert by_id["e3"]["n_foveal"] == 768
    assert by_id["e1"]["n_periph"] <= 64
    assert by_id["e2"]["n_periph"] <= 128
    assert by_id["e3"]["n_periph"] <= 256
    assert by_id["e1"]["n_foveal"] > by_id["e2"]["n_foveal"] > by_id["e3"]["n_foveal"]


def test_uniform_dense_ctrl_dry_run_and_eval_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script("train_stage2_foveated_vlm")
    lv = _load_script("eval_long_video_foveation")

    def _fake_load_raw_video(item, args):
        g = torch.Generator(device="cpu").manual_seed(mod.stable_seed("unif-vid", item.video_id))
        T, S = int(args.num_frames), int(args.native_size)
        return torch.rand(T, 3, S, S, generator=g, dtype=torch.float32), [float(i) for i in range(T)]

    monkeypatch.setattr(lv, "load_raw_video", _fake_load_raw_video)

    eval_items = mod._make_stub_splits(
        mod.parse_args([
            "--dry-run-stub", "--out-dir", str(tmp_path / "uniform_ctrl"),
            "--max-train-examples", "4", "--max-eval-examples", "4",
        ])
    )[1]
    eval_manifest = tmp_path / "eval_m.jsonl"
    eval_manifest.write_text(
        "\n".join(
            json.dumps({
                "example_id": it.example_id,
                "video_id": it.video_id,
                "dataset": it.dataset,
                "task": it.task,
                "question": it.question,
                "choices": list(it.choices),
                "answer_idx": int(it.answer_idx),
                "video_path": "",
            })
            for it in eval_items
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "uniform_ctrl"
    cache_dir = tmp_path / "cache"
    mod.main([
        "--dry-run-stub",
        "--foveal-mode", "uniform_dense_ctrl",
        "--cache-dir", str(cache_dir),
        "--out-dir", str(out_dir),
        "--max-train-examples", "4",
        "--max-eval-examples", "4",
        "--router-warmup-epochs", "3",
        "--epochs", "2",
        "--grad-accum", "2",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "256",
        "--n-fov-regions", "192",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])

    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["foveal_mode"] == "uniform_dense_ctrl"
    assert "router_warmup" not in summary
    assert "dual_stream_router_warmed" not in summary
    assert summary["config"]["router_phase3_lr_scale"] == 0.0

    for phase in ("dual_stream_step0", "dual_stream_trained"):
        m = summary[phase]
        assert m["scout_vit_ms"] == 0.0
        assert m["query_enc_ms"] == 0.0
        assert m["router_ms"] == 0.0
        assert m["scout_llm_ms"] == 0.0
        assert m["mean_total_tokens"] <= 1024.0

    recs = [
        json.loads(line)
        for line in (out_dir / "eval_records_trained.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert recs
    for r in recs:
        assert r["n_periph"] == 0
        assert r["total_tokens"] <= 1024
        assert r["scout_vit_ms"] == 0.0
        assert r["query_enc_ms"] == 0.0
        assert r["router_ms"] == 0.0

    # Reload best_stage2.pt in --eval-only cleanly
    eval_out = tmp_path / "uniform_ctrl_eval"
    mod.main([
        "--dry-run-stub",
        "--eval-only",
        "--checkpoint", str(out_dir / "best_stage2.pt"),
        "--eval-manifest", str(eval_manifest),
        "--cache-dir", str(cache_dir),
        "--out-dir", str(eval_out),
        "--max-eval-examples", "4",
        "--num-frames", "16",
        "--scout-tpf", "8",
        "--n-ctx-budget", "256",
        "--n-fov-regions", "192",
        "--native-size", "128",
        "--grid", "8",
        "--patch-size", "4",
        "--stub-dim", "32",
    ])
    ev_summary = json.loads((eval_out / "stage2_summary.json").read_text(encoding="utf-8"))
    assert ev_summary["eval_only"] is True
    assert ev_summary["config"]["foveal_mode"] == "uniform_dense_ctrl"
    assert ev_summary["dual_stream_trained"]["scout_vit_ms"] == 0.0
    assert ev_summary["dual_stream_trained"]["router_ms"] == 0.0
    assert ev_summary["dual_stream_trained"]["mean_total_tokens"] <= 1024.0

