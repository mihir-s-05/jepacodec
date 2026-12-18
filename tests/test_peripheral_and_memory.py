"""Phase 0 tests: motion-compensated Sobel sensor, stub peripheral encoder + JEPA
predictor, cosine novelty bank, and Titans MAC memory (CPU only, no downloads)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from jepacodec.config import GridConfig, MemoryConfig, PeripheralConfig
from jepacodec.memory import CosineNoveltyBank, MemoryOutput, TitansMACMemory
from jepacodec.peripheral import JEPATemporalPredictor, PeripheralEncoder
from jepacodec.sensors import MotionCompensatedSobelSensor

GH = GW = 8
R = GH * GW


def _texture(size: int, seed: int = 0) -> torch.Tensor:
    """Smooth random RGB texture [3, size, size] in [0, 1] with plenty of edges."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, size, size, generator=g)
    x = F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    x = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = (x - x.amin()) / (x.amax() - x.amin())
    return x[0]


def _neighbourhood(*regions: int) -> set[int]:
    out: set[int] = set()
    for r in regions:
        gy, gx = divmod(r, GW)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if 0 <= gy + dy < GH and 0 <= gx + dx < GW:
                    out.add((gy + dy) * GW + gx + dx)
    return out


# --------------------------------------------------------------------------- Sobel
class TestSobelSensor:
    def test_shapes(self):
        sensor = MotionCompensatedSobelSensor(GH, GW)
        frames = torch.rand(2, 3, 3, 96, 128)
        out = sensor(frames)
        assert out.energy.shape == (2, 3, R)
        assert out.shifts.shape == (2, 3, 2)
        assert torch.all(out.energy[:, 0] == 0)  # no history for frame 0
        assert torch.isfinite(out.energy).all()

    def test_pan_invariance(self):
        tex = _texture(192, seed=1)
        size, dx, dy = 128, 3, 2
        f0 = tex[:, 32 : 32 + size, 32 : 32 + size]
        # content moves by (+dx, +dy): frame1(x, y) = frame0(x - dx, y - dy)
        f1 = tex[:, 32 - dy : 32 - dy + size, 32 - dx : 32 - dx + size]
        frames = torch.stack([f0, f1])[None]
        sensor = MotionCompensatedSobelSensor(GH, GW)
        comp = sensor(frames, compensate=True)
        sensor.reset()
        raw = sensor(frames, compensate=False)
        shift = comp.shifts[0, 1]
        assert torch.allclose(shift, torch.tensor([float(dx), float(dy)]), atol=0.25), shift
        e_comp, e_raw = comp.energy[0, 1].mean(), raw.energy[0, 1].mean()
        assert e_raw > 0.01
        assert e_comp < 0.1 * e_raw, (e_comp, e_raw)

    def test_localized_flip_fires_on_target_region(self):
        f0 = _texture(128, seed=2)
        f1 = f0.clone()
        target_gy, target_gx = 3, 5  # region size 16x16 -> y 48..63, x 80..95
        ys, xs = slice(52, 60), slice(84, 92)
        f1[:, ys, xs] = 1.0 - f1[:, ys, xs]  # tiny 8x8 contrast flip well inside the region
        sensor = MotionCompensatedSobelSensor(GH, GW)
        e = sensor(torch.stack([f0, f1])[None]).energy[0, 1]
        target = target_gy * GW + target_gx
        assert int(e.argmax()) == target
        others = torch.cat([e[:target], e[target + 1 :]])
        assert e[target] > 8.0 * others.max().clamp_min(1e-6), (e[target], others.max())


# ---------------------------------------------------------- Peripheral + predictor
class TestPeripheralAndPredictor:
    D = 64

    def _models(self):
        torch.manual_seed(0)
        pcfg = PeripheralConfig(backbone="stub", embed_dim=self.D, predictor_layers=2, predictor_heads=4)
        grid = GridConfig(grid_h=GH, grid_w=GW)
        return PeripheralEncoder(pcfg, grid).eval(), JEPATemporalPredictor(pcfg, grid).eval()

    def test_shapes(self):
        enc, pred = self._models()
        frames = torch.rand(2, 3, 3, 128, 128)  # resized internally to the 256x256 peripheral input
        with torch.no_grad():
            out = enc(frames)
            p = pred(out.region_latents)
        assert out.region_latents.shape == (2, 3, R, self.D)
        assert out.subpatch_latents.shape == (2, 3, R, 4, self.D)
        assert torch.allclose(out.region_latents, out.subpatch_latents.mean(dim=3))
        assert p.z_pred.shape == (2, 3, R, self.D)
        assert p.error.shape == (2, 3, R)

    def test_persistence_static_low_anomaly_high(self):
        enc, pred = self._models()
        base = _texture(256, seed=3)
        frames = base[None, None].repeat(1, 5, 1, 1, 1).clone()
        # sudden anomaly in region (gy=2, gx=3) at frame 4 (region = 32x32 px at 256x256)
        gy, gx = 2, 3
        frames[0, 4, :, gy * 32 : (gy + 1) * 32, gx * 32 : (gx + 1) * 32] = _texture(32, seed=99)
        with torch.no_grad():
            z = enc(frames).region_latents
            err = pred(z).error[0]
        target = gy * GW + gx
        assert err[1:4].abs().max() < 1e-5  # static frames: persistence is exact
        others = torch.cat([err[4, :target], err[4, target + 1 :]])
        assert others.abs().max() < 1e-5  # stub encoder is purely local
        assert err[4, target] > 0.05, err[4, target]


# ----------------------------------------------------------------- Cosine bank
class TestCosineNoveltyBank:
    def test_familiarity_and_novel_spike(self):
        torch.manual_seed(0)
        d = 64
        bank = CosineNoveltyBank(MemoryConfig(kind="cosine", mem_dim=64, bank_size=512), in_dim=d)
        scene_a, scene_b = torch.randn(R, d), torch.randn(R, d)
        seq = torch.stack([scene_a] * 4 + [scene_b])[None]
        out = bank.step_chunk(seq)
        s = out.surprise[0].detach()
        assert isinstance(out, MemoryOutput)
        assert out.readout.shape == (1, bank.num_readout, 64)
        assert torch.allclose(s[0], torch.ones(R))  # empty bank -> everything novel
        assert s[1:4].max() < 0.05  # repeated scene becomes familiar
        assert s[4].mean() > 0.5  # novel scene spikes

    def test_multi_match_ema_does_not_overshoot(self):
        """Many identical familiar regions matching one prototype must average, not sum, EMA deltas."""
        torch.manual_seed(1)
        d = 32
        bank = CosineNoveltyBank(
            MemoryConfig(kind="cosine", mem_dim=d, bank_size=64), in_dim=d, ema_decay=0.9, insert_threshold=0.05
        )
        base = F.normalize(torch.randn(1, d), dim=-1)
        # Seed prototype 0 with `base`, then send 64 slightly perturbed copies matching slot 0.
        pert = F.normalize(base + 0.1 * torch.randn(1, d), dim=-1)
        seq = torch.stack([base.expand(R, d), pert.expand(R, d)], dim=0)[None]
        with torch.no_grad():
            bank.step_chunk(seq)
            q_base = F.normalize(bank.proj(base), dim=-1)[0]
            q_pert = F.normalize(bank.proj(pert), dim=-1)[0]
            proto = bank.bank[0, 0]
        # Updated prototype must lie strictly between q_base and q_pert (closer to q_base since decay=0.9).
        assert F.cosine_similarity(proto, q_base, dim=0) > F.cosine_similarity(proto, q_pert, dim=0)
        assert bank._filled < 64  # active-slot high-water mark stays compact


# ---------------------------------------------------------------- Titans MAC
class TestTitansMAC:
    def test_shapes_and_reset(self):
        mem = TitansMACMemory(embed_dim=32, mem_dim=48, hidden_dim=64, num_readout_tokens=5)
        out = mem.step_chunk(torch.randn(2, 3, R, 32))
        assert out.surprise.shape == (2, 3, R)
        assert out.readout.shape == (2, 5, 48)
        assert torch.isfinite(out.surprise).all() and torch.isfinite(out.readout).all()
        assert (out.surprise > 0).all()
        mem.reset(4, torch.device("cpu"))
        assert mem.W1.shape == (4, 64, 48) and mem.W2.shape == (4, 48, 64)

    def test_ring_context_border_normalisation(self):
        mem = TitansMACMemory(embed_dim=1, mem_dim=8, hidden_dim=8)
        z = torch.arange(R, dtype=torch.float32).view(1, R, 1)
        ring = mem.ring_context(z)[0, :, 0]
        assert ring[0] == pytest.approx((1 + 8 + 9) / 3)  # corner: 3 neighbours
        assert ring[1] == pytest.approx((0 + 2 + 8 + 9 + 10) / 5)  # edge: 5 neighbours
        assert ring[9] == pytest.approx((0 + 1 + 2 + 8 + 10 + 16 + 17 + 18) / 8)  # interior: 8

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_exact_grad_norm_matches_autograd(self, dtype):
        torch.manual_seed(0)
        b, n, m, h = 2, 6, 16, 24
        mem = TitansMACMemory(embed_dim=8, mem_dim=m, hidden_dim=h).to(dtype)
        mem.reset(b, torch.device("cpu"), dtype)
        # random (non-initial) memory state so every gradient path is exercised
        mem.W1 = torch.randn(b, h, m, dtype=dtype)
        mem.b1 = torch.randn(b, h, dtype=dtype) * 0.5
        mem.W2 = torch.randn(b, m, h, dtype=dtype) / h**0.5
        mem.b2 = torch.randn(b, m, dtype=dtype) * 0.5
        k = F.normalize(torch.randn(b, n, m, dtype=dtype), dim=-1)
        v = F.normalize(torch.randn(b, n, m, dtype=dtype), dim=-1)
        analytic = mem.compute_per_region_grad_norm(k, v)
        assert analytic.shape == (b, n)

        brute = torch.empty(b, n, dtype=dtype)
        for bi in range(b):
            params = [p[bi].detach().clone().requires_grad_(True) for p in (mem.W1, mem.b1, mem.W2, mem.b2)]
            w1, b1, w2, b2 = params
            for ni in range(n):
                out = w2 @ F.silu(w1 @ k[bi, ni] + b1) + b2
                loss = 0.5 * (out - v[bi, ni]).pow(2).sum()
                grads = torch.autograd.grad(loss, params)
                brute[bi, ni] = torch.sqrt(sum(g.pow(2).sum() for g in grads) + 1e-12)
        rel = ((analytic - brute).abs() / brute.abs()).max()
        assert rel < 1e-5, rel

    def test_relocated_object_titans_surprised_cosine_not(self):
        torch.manual_seed(0)
        d, n_learn = 64, 16
        background = torch.randn(R, d)  # distinct content per region of the room
        obj_x = torch.randn(d)
        r1, r2 = 1 * GW + 1, 6 * GW + 6  # far apart: their 3x3 rings do not overlap

        def room(pos: int) -> torch.Tensor:
            f = background.clone()
            f[pos] = obj_x
            return f

        seq = torch.stack([room(r1)] * n_learn + [room(r2)])[None]  # [1, T, R, D]
        t_move = n_learn

        titans = TitansMACMemory(embed_dim=d, mem_dim=64, hidden_dim=512)
        cosine = CosineNoveltyBank(MemoryConfig(kind="cosine", mem_dim=64, bank_size=512), in_dim=d)
        with torch.no_grad():
            s_t = titans.step_chunk(seq).surprise[0]
            s_c = cosine.step_chunk(seq).surprise[0]

        unaffected = [r for r in range(R) if r not in _neighbourhood(r1, r2)]
        # Titans: (scene, ring_r2) was learned to map to the background of r2 -> X there is surprising.
        # (r1, where X vanished, is legitimately surprising too, so r2 must rank in the top 2.)
        assert r2 in s_t[t_move].topk(2).indices.tolist()
        assert s_t[t_move, r2] > 1.5 * s_t[t_move, unaffected].max(), (s_t[t_move, r2], s_t[t_move, unaffected].max())
        assert s_t[t_move, r2] > 1.8 * s_t[t_move - 1, r2], (s_t[t_move, r2], s_t[t_move - 1, r2])
        # Cosine bank: X is already a stored prototype -> no surprise at r2.
        assert s_c[t_move, r2] < 0.05
        assert s_c[t_move, r2] <= s_c[t_move, unaffected].median() + 0.05
