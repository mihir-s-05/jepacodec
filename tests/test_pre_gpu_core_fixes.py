"""Pre-GPU core fixes: persistence-only predictor, HF peripheral geometry + deterministic
out_proj, scene-conditioned memory (arm E-scene), router coverage reserve and exact
per-frame attention accounting, and the E-scene pipeline (CPU only, no downloads)."""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch import nn

from jepacodec.config import (
    MEMORY_KINDS,
    PERIPHERAL_BACKBONES,
    ROUTER_ARMS,
    FovealConfig,
    GridConfig,
    MemoryConfig,
    PeripheralConfig,
    Phase0Config,
    RouterConfig,
)
from jepacodec.memory import MemoryOutput, SceneConditionedMemory, TitansMACMemory
from jepacodec.peripheral import JEPATemporalPredictor, PeripheralEncoder
from jepacodec.peripheral.encoder import (
    DINOV2_VITS14_ID,
    seeded_semi_orthogonal_linear,
    snap_to_multiple,
)
from jepacodec.pipeline import Phase0Pipeline, resolve_memory_kind
from jepacodec.routing import TriSignalRouter

GH = GW = 8
R = GH * GW


# --------------------------------------------------------------------------- config
def test_config_new_fields_and_defaults():
    assert "E-scene" in ROUTER_ARMS
    assert "dinov2_vits14" in PERIPHERAL_BACKBONES
    assert "scene" in MEMORY_KINDS
    assert RouterConfig().coverage_reserve == 0.0
    p = PeripheralConfig()
    assert p.persistence_only is True and p.proj_seed == 0
    m = MemoryConfig()
    assert (m.scene_bank_size, m.scene_match_threshold, m.scene_search_radius) == (128, 0.85, 1)
    RouterConfig(arm="E-scene", coverage_reserve=0.25)
    PeripheralConfig(backbone="dinov2_vits14")
    MemoryConfig(kind="scene")
    with pytest.raises(ValueError):
        RouterConfig(coverage_reserve=1.0)
    # round trip
    cfg = Phase0Config(router=RouterConfig(arm="E-scene", coverage_reserve=0.25))
    assert Phase0Config.from_dict(cfg.to_dict()) == cfg


# ------------------------------------------------------------------------ predictor
class TestPersistenceOnlyPredictor:
    D = 32

    def _pred(self, **kw) -> JEPATemporalPredictor:
        torch.manual_seed(0)
        pcfg = PeripheralConfig(embed_dim=self.D, predictor_layers=1, predictor_heads=4)
        return JEPATemporalPredictor(pcfg, GridConfig(), **kw).eval()

    @staticmethod
    def _count_delta_calls(pred: JEPATemporalPredictor, monkeypatch) -> list[int]:
        calls = [0]
        orig = pred.delta_net

        def counted(ctx):
            calls[0] += 1
            return orig(ctx)

        monkeypatch.setattr(pred, "delta_net", counted)
        return calls

    def test_skips_delta_net_and_is_exact_persistence(self, monkeypatch):
        pred = self._pred()
        assert pred.persistence_only is True
        calls = self._count_delta_calls(pred, monkeypatch)
        z = torch.randn(2, 5, R, self.D)
        out = pred(z)
        assert calls[0] == 0
        assert torch.equal(out.z_pred[:, 1:], z[:, :-1])
        assert torch.equal(out.z_pred[:, 0], z[:, 0])
        assert torch.equal(out.error[:, 0], torch.zeros(2, R))
        # with history: frame 0 is predicted from the last history frame
        prev = torch.randn(2, 3, R, self.D)
        out2 = pred(z, prev_z=prev)
        assert calls[0] == 0
        assert torch.equal(out2.z_pred[:, 0], prev[:, -1])
        assert torch.equal(out2.z_pred[:, 1:], z[:, :-1])
        out3 = pred(z, prev_z=prev[:, -1])  # [B, R, D] form
        assert torch.equal(out3.z_pred, out2.z_pred)

    def test_matches_untrained_net_path(self, monkeypatch):
        fast = self._pred()
        slow = self._pred(persistence_only=False)
        slow.load_state_dict(fast.state_dict())
        calls = self._count_delta_calls(slow, monkeypatch)
        z = torch.randn(1, 4, R, self.D)
        prev = torch.randn(1, R, self.D)
        with torch.no_grad():
            for p in (None, prev):
                a, b = fast(z, prev_z=p), slow(z, prev_z=p)
                torch.testing.assert_close(a.z_pred, b.z_pred)
                torch.testing.assert_close(a.error, b.error)
        assert calls[0] == 2  # the explicit override really runs the transformer

    def test_config_flag_and_loss_still_trains_delta_net(self, monkeypatch):
        pcfg = PeripheralConfig(embed_dim=self.D, predictor_layers=1, predictor_heads=4, persistence_only=False)
        assert JEPATemporalPredictor(pcfg).persistence_only is False
        pred = self._pred()  # persistence_only=True
        calls = self._count_delta_calls(pred, monkeypatch)
        z = torch.randn(1, 4, R, self.D)
        loss = pred.loss(z)
        assert calls[0] == 1
        loss.backward()
        assert pred.head.weight.grad is not None


# ------------------------------------------------------------------------- encoder
def test_snap_to_multiple():
    assert snap_to_multiple(224, 14) == 224
    assert snap_to_multiple(230, 14) == 224
    assert snap_to_multiple(192, 16) == 192
    assert snap_to_multiple(3, 16) == 16


@pytest.mark.parametrize(
    "backbone,size,hw,patches",
    [
        ("vjepa21_vitb16", 192, (192, 192), (12, 12)),
        ("vjepa21_vitb16", 256, (256, 256), (16, 16)),
        ("dinov3_vits16", 192, (192, 192), (12, 12)),
        ("dinov2_vits14", 224, (224, 224), (16, 16)),
        ("dinov2_vits14", 230, (224, 224), (16, 16)),
    ],
)
def test_hf_encoder_honours_peripheral_size(backbone, size, hw, patches):
    enc = PeripheralEncoder(PeripheralConfig(backbone=backbone), GridConfig(peripheral_size=size))
    assert enc.input_hw == hw
    assert enc.native_patch_grid == patches
    assert enc.hf_model is None  # still lazy: no download at construction


def test_stub_encoder_geometry_unchanged():
    enc = PeripheralEncoder(PeripheralConfig(), GridConfig(peripheral_size=192))
    assert enc.input_hw == (256, 256)  # 2 * 8 * patch_size 16, independent of peripheral_size
    assert enc.native_patch_grid == (16, 16)


class _FakeViT(nn.Module):
    """Tiny DINO-like backbone: CLS + patch tokens, hidden=48, patch=14."""

    def __init__(self, hidden: int = 48, patch: int = 14):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden, patch_size=patch)
        self.embed = nn.Conv2d(3, hidden, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))

    def forward(self, pixel_values):
        tok = self.embed(pixel_values).flatten(2).transpose(1, 2)
        tok = torch.cat([self.cls.expand(tok.shape[0], -1, -1), tok], dim=1)
        return types.SimpleNamespace(last_hidden_state=tok)


def test_dinov2_forward_and_deterministic_shared_out_proj(monkeypatch):
    seen: list[str] = []

    class _AutoModel:
        @staticmethod
        def from_pretrained(model_id, **kw):
            seen.append(model_id)
            torch.manual_seed(123)
            return _FakeViT()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModel=_AutoModel))
    pcfg = PeripheralConfig(backbone="dinov2_vits14", embed_dim=32, proj_seed=7)
    grid = GridConfig(peripheral_size=224)

    torch.manual_seed(0)
    enc_a = PeripheralEncoder(pcfg, grid)
    enc_a.load_backbone()
    torch.manual_seed(999)  # different global RNG / construction order
    _ = torch.randn(1000)
    enc_b = PeripheralEncoder(pcfg, grid)
    enc_b.load_backbone()

    assert seen == [DINOV2_VITS14_ID, DINOV2_VITS14_ID]
    assert isinstance(enc_a.out_proj, nn.Linear) and enc_a.out_proj.bias is None
    assert torch.equal(enc_a.out_proj.weight, enc_b.out_proj.weight)
    ref = seeded_semi_orthogonal_linear(48, 32, 7)
    assert torch.equal(enc_a.out_proj.weight, ref.weight)
    w = enc_a.out_proj.weight  # [32, 48]: orthonormal rows
    torch.testing.assert_close(w @ w.t(), torch.eye(32), atol=1e-5, rtol=0)

    frames = torch.rand(1, 2, 3, 100, 100)
    with torch.no_grad():
        out = enc_a(frames)
    assert enc_a.native_patch_grid == (16, 16)
    assert out.region_latents.shape == (1, 2, R, 32)
    assert out.subpatch_latents.shape == (1, 2, R, 4, 32)


# -------------------------------------------------------------------- scene memory
def _scenes(d: int = 128, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(GH, GW, d, generator=g)
    b = torch.randn(GH, GW, d, generator=g)
    return a, b, g


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(R, -1)


_INTERIOR = torch.zeros(GH, GW, dtype=torch.bool)
_INTERIOR[1:-1, 1:-1] = True
_INTERIOR = _INTERIOR.flatten()


class TestSceneConditionedMemory:
    D = 128

    def _mem(self) -> SceneConditionedMemory:
        return SceneConditionedMemory(in_dim=self.D, mem_dim=self.D, grid_h=GH, grid_w=GW)

    def test_from_config_and_output(self):
        cfg = MemoryConfig(kind="scene", mem_dim=64, num_readout_tokens=4, scene_bank_size=16,
                           scene_match_threshold=0.9, scene_search_radius=2)
        mem = SceneConditionedMemory.from_config(cfg, embed_dim=48, grid=GridConfig(grid_h=4, grid_w=6))
        assert (mem.bank_size, mem.match_threshold, mem.search_radius) == (16, 0.9, 2)
        assert (mem.grid_h, mem.grid_w, mem.mem_dim, mem.in_dim) == (4, 6, 64, 48)
        out = mem.step_chunk(torch.randn(2, 3, 24, 48))
        assert isinstance(out, MemoryOutput)
        assert out.surprise.shape == (2, 3, 24)
        assert out.readout.shape == (2, 4, 64)
        assert mem.last_appearance_novelty.shape == (2, 3)
        assert mem.last_scene_change.shape == (2, 3, 24)
        assert torch.allclose(out.surprise[:, 0], torch.ones(2, 24))  # empty bank -> novel

    def test_unchanged_return_low_surprise(self):
        a, b, _ = _scenes(self.D)
        mem = self._mem()
        seq = torch.stack([_flat(a)] * 3 + [_flat(b)] * 2 + [_flat(a)])[None]
        s = mem.step_chunk(seq).surprise[0].detach()
        assert torch.allclose(s[0], torch.ones(R))
        assert s[1:3].max() < 0.05
        assert s[3].min() > 0.5  # cut to an unseen scene: high everywhere
        assert s[4].max() < 0.05
        assert s[5].max() < 0.05  # return to the remembered scene
        assert int(mem.num_scenes[0]) == 2
        assert bool(mem.last_scene_match[0, 5])

    def test_translation_low_surprise_unlike_titans(self):
        a, _, _ = _scenes(self.D)
        shifted = torch.roll(a, shifts=1, dims=1)  # pure 1-cell horizontal pan
        seq = torch.stack([_flat(a)] * 6 + [_flat(shifted)])[None]
        mem = self._mem()
        s = mem.step_chunk(seq).surprise[0].detach()
        assert s[6][_INTERIOR].max() < 0.05
        # Titans MAC with a fixed positional key (pos_weight=0.65) fires on the same pan.
        titans = TitansMACMemory(embed_dim=self.D, mem_dim=64, hidden_dim=128,
                                 grid_h=GH, grid_w=GW, pos_weight=0.65)
        st = titans.step_chunk(seq).surprise[0].detach()
        assert st[6][_INTERIOR].mean() > st[5][_INTERIOR].mean()
        assert st[6][_INTERIOR].min() > 0.5

    def test_changed_and_relocated_regions_high(self):
        a, _, g = _scenes(self.D)
        changed = a.clone()
        changed[2, 2] = torch.randn(self.D, generator=g)  # new object
        changed[5, 6] = a[1, 1]  # object relocated far away ...
        changed[1, 1] = torch.randn(self.D, generator=g)  # ... revealing new background
        mem = self._mem()
        out = mem.step_chunk(torch.stack([_flat(a)] * 3 + [_flat(changed)])[None])
        s = out.surprise[0, 3].detach().view(GH, GW)
        hot = torch.zeros(GH, GW, dtype=torch.bool)
        for y, x in ((2, 2), (5, 6), (1, 1)):
            hot[y, x] = True
            assert s[y, x] > 0.5, (y, x, s[y, x])
        assert s[~hot].max() < 0.05
        assert bool(mem.last_scene_match[0, 3])  # still recognised as the familiar scene
        # the relocated object must not instantly overwrite the remembered layout
        stored = mem.scene_grids[0, 0].view(GH, GW, -1)
        q_old = torch.nn.functional.normalize(mem.proj(a[5, 6]), dim=-1)
        assert torch.allclose(stored[5, 6], q_old, atol=1e-5)

    def test_fifo_bank_capacity(self):
        mem = SceneConditionedMemory(in_dim=32, mem_dim=32, grid_h=GH, grid_w=GW, bank_size=3)
        g = torch.Generator().manual_seed(5)
        seq = torch.randn(1, 5, R, 32, generator=g)  # 5 unrelated scenes
        mem.step_chunk(seq)
        assert int(mem.num_scenes[0]) == 3
        assert int(mem.ptr[0]) == 5 % 3

    def test_backward_with_prefix_optimization(self):
        mem = SceneConditionedMemory(in_dim=32, mem_dim=32, grid_h=GH, grid_w=GW, bank_size=8)
        z = torch.randn(2, 4, R, 32, requires_grad=True)
        out = mem.step_chunk(z)
        (out.surprise.sum() + out.readout.sum()).backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()
        assert mem.proj.weight.grad is not None and torch.isfinite(mem.proj.weight.grad).all()


# -------------------------------------------------------------------------- router
def _spiky_signals(B: int, T: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    e = 0.01 * torch.rand(B, T, R, generator=g)
    e[:, 0] += 100.0  # frame 0 has huge spikes everywhere
    return e


class TestCoverageReserve:
    T, K = 8, 40

    def _route(self, reserve: float, arm: str = "D"):
        router = TriSignalRouter(RouterConfig(arm=arm, coverage_reserve=reserve), grid_h=GH, grid_w=GW,
                                 default_k=self.K)
        e = _spiky_signals(2, self.T)
        return router, router(e, None, None, normalize=False)

    def test_legacy_default_concentrates_on_spike_frame(self):
        _, out = self._route(0.0)
        assert out.counts_per_frame.tolist() == [[self.K] + [0] * (self.T - 1)] * 2

    def test_reserve_gives_exact_k_and_distributed_coverage(self):
        router, out = self._route(0.25)
        k_cov = round(self.K * 0.25)
        for b in range(2):
            idx = out.topk_indices[b]
            assert idx.numel() == self.K and idx.unique().numel() == self.K
            assert torch.equal(idx, idx.sort().values)
        assert out.selected_mask.sum(dim=(1, 2)).tolist() == [self.K, self.K]
        counts = out.counts_per_frame
        assert counts.dtype == torch.int64 and counts.shape == (2, self.T)
        assert (counts >= 1).all()  # every frame covered despite frame 0 spikes
        torch.testing.assert_close(counts, out.selected_mask.sum(dim=-1))
        assert int(counts[0, 0]) == self.K - k_cov + int((router.coverage_priority(self.T, "cpu")
                                                          .flatten().topk(k_cov).indices < R).sum())
        expected_sq = counts.float().pow(2).sum(dim=-1)
        assert out.attn_sq_sum.dtype == torch.float32
        torch.testing.assert_close(out.attn_sq_sum, expected_sq)
        # coverage slots are exactly the A-strided-hi-fps priority
        cov = router.coverage_priority(self.T, "cpu").flatten().topk(k_cov).indices
        assert out.selected_mask.view(2, -1)[:, cov].all()
        # coverage spreads spatially: distinct regions across the coverage slots
        assert (cov % R).unique().numel() >= self.T

    def test_reserve_not_applied_to_deterministic_or_full_budget(self):
        router = TriSignalRouter(RouterConfig(arm="A-strided-hi-fps", coverage_reserve=0.25),
                                 grid_h=GH, grid_w=GW, default_k=self.K)
        base = TriSignalRouter(RouterConfig(arm="A-strided-hi-fps"), grid_h=GH, grid_w=GW, default_k=self.K)
        z = torch.zeros(1, self.T, R)
        assert torch.equal(router(None, z).topk_indices, base(None, z).topk_indices)
        full_router, _ = self._route(0.25)
        out = full_router(_spiky_signals(2, self.T), None, None, k=self.T * R, normalize=False)
        assert out.counts_per_frame.tolist() == [[R] * self.T] * 2
        assert out.attn_sq_sum.tolist() == [float(self.T * R * R)] * 2

    def test_e_scene_uses_memory(self):
        router = TriSignalRouter(RouterConfig(arm="E-scene"), grid_h=GH, grid_w=GW, default_k=8)
        e = torch.rand(1, 2, R)
        mem = torch.zeros(1, 2, R)
        mem[0, 1, 5] = 10.0
        a = router(e, None, mem, normalize=False, update_state=False)
        b = router(e, None, None, normalize=False, update_state=False)
        assert a.scores[0, 1, 5] > b.scores[0, 1, 5]


# ------------------------------------------------------------------------ pipeline
TINY_GRID = GridConfig(native_size=128, peripheral_size=64, patch_size=8, grid_h=4, grid_w=4,
                       chunk_frames=4, fps=4.0, foveal_regions_per_chunk=12, tokens_per_region=4)


def _pipe_cfg(**router_kw) -> Phase0Config:
    return Phase0Config(
        grid=TINY_GRID,
        router=RouterConfig(arm="E-scene", **router_kw),
        peripheral=PeripheralConfig(embed_dim=48, predictor_layers=1, predictor_heads=4, mem_dim=32),
        memory=MemoryConfig(kind="titans", mem_dim=32, hidden_dim=64, bank_size=64, num_readout_tokens=4),
        foveal=FovealConfig(embed_dim=32, depth=1, num_heads=4),
    )


def test_resolve_memory_kind_e_scene():
    cfg = _pipe_cfg()
    assert resolve_memory_kind(cfg) == "scene"
    cfg.memory.kind = "none"
    assert resolve_memory_kind(cfg) == "none"


def test_pipeline_e_scene_with_coverage_reserve():
    torch.manual_seed(0)
    cfg = _pipe_cfg(coverage_reserve=0.25)
    pipe = Phase0Pipeline(cfg).eval()
    assert pipe.memory_kind == "scene" and isinstance(pipe.memory, SceneConditionedMemory)
    assert pipe.uses_peripheral and pipe.uses_memory and pipe.uses_sobel
    assert pipe.predictor.persistence_only
    B, T, K, Rt = 2, 4, TINY_GRID.foveal_regions_per_chunk, TINY_GRID.num_regions
    pipe.reset(B, "cpu")
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(B, 3 * T, 3, 128, 128, generator=g)
    with torch.no_grad():
        for c in range(3):
            out = pipe.process_chunk(frames[:, c * T : (c + 1) * T])
            rt = out.routing
            assert rt.topk_indices.shape == (B, K)
            for b in range(B):
                assert rt.topk_indices[b].unique().numel() == K
            # k_cov = round(12 * 0.25) = 3 reserved slots -> 3 distinct frames always covered
            k_cov = round(K * 0.25)
            cov = pipe.router.coverage_priority(T, "cpu").flatten().topk(k_cov).indices
            assert rt.selected_mask.view(B, -1)[:, cov].all()
            assert ((rt.counts_per_frame >= 1).sum(dim=-1) >= min(T, k_cov)).all()
            assert int(rt.counts_per_frame.sum()) == B * K
            torch.testing.assert_close(rt.attn_sq_sum, rt.counts_per_frame.float().pow(2).sum(-1))
            assert out.mem_surprise is not None and out.mem_surprise.shape == (B, T, Rt)
            assert out.mem_readout.shape == (B, 4, 32)
            assert torch.isfinite(out.mem_surprise).all()
    assert int(pipe.memory.num_scenes.min()) >= 1
