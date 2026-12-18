"""First-order Taylor oracle: how much would the teacher loss degrade if region ``(t, r)``
were *downgraded* from foveal (native-resolution) tokens to peripheral tokens?

For a teacher loss ``L(F)`` over the dense foveal tokens ``F [B, T, R, 4, D_fov]`` and the
peripheral sub-patch latents projected into foveal space ``P = Proj(S) [B, T, R, 4, D_fov]``,
replacing region ``(t, r)`` changes the loss by, to first order::

    dL[t, r] ~= sum_{j, d} g[t, r, j, d] * (P[t, r, j, d] - F[t, r, j, d]),   g = dL/dF

computed for *all* regions with a single backward pass.  The per-token term is clipped at
zero (only degradations count) and summed over the 4 merged tokens of the region.  A
region scores high only when it is both **loss-sensitive** (large ``g``) and **poorly
approximated** by the peripheral stream (large ``P - F``), which is exactly what the
router should learn to foveate.

``Proj`` must be pre-fitted (``fit_projector``) before computing the impact: with random
weights ``P - F`` is dominated by projector noise and the oracle ranks garbage.

``router_distillation_loss`` distils the oracle ranking into the router scores with a
ListNet / softmax-KL objective over the ``T * R`` regions of each chunk.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "PeripheralToFovealProjector",
    "fit_projector",
    "compute_taylor_loss_impact",
    "router_distillation_loss",
    "Qwen3VLTaylorOracle",
]


# --------------------------------------------------------------------------------------
# Peripheral -> foveal projector
# --------------------------------------------------------------------------------------


class PeripheralToFovealProjector(nn.Module):
    """Map each peripheral sub-patch latent 1-to-1 onto a merged foveal token.

    ``[B, T, R, 4, D_periph] -> [B, T, R, 4, D_fov]`` (any leading shape works): the 2x2
    peripheral sub-patches of a region (TL, TR, BL, BR) align with the 2x2 merged foveal
    tokens of the same region, so the projection is token-wise:
    ``LayerNorm -> Linear -> GELU -> Linear``.
    """

    def __init__(self, periph_dim: int, foveal_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = int(hidden_dim) if hidden_dim is not None else max(periph_dim, foveal_dim)
        self.periph_dim = int(periph_dim)
        self.foveal_dim = int(foveal_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(periph_dim),
            nn.Linear(periph_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, foveal_dim),
        )

    def forward(self, subpatch_latents: Tensor) -> Tensor:
        if subpatch_latents.shape[-1] != self.periph_dim:
            raise ValueError(
                f"expected last dim {self.periph_dim}, got {tuple(subpatch_latents.shape)}"
            )
        return self.net(subpatch_latents)


def _projection_loss(pred: Tensor, target: Tensor, cos_weight: float) -> Tensor:
    mse = F.mse_loss(pred, target)
    if cos_weight <= 0:
        return mse
    cos = F.cosine_similarity(pred, target, dim=-1).mean()
    return mse + cos_weight * (1.0 - cos)


def fit_projector(
    projector: PeripheralToFovealProjector,
    subpatch_latents: Tensor,
    dense_foveal_tokens: Tensor,
    steps: int = 100,
    lr: float = 1e-2,
    cos_weight: float = 1.0,
    weight_decay: float = 0.0,
) -> list[float]:
    """Pre-fit ``projector`` so that ``projector(S) ~= F`` (MSE + cosine loss, Adam).

    Args:
        projector: the module to fit (updated in place).
        subpatch_latents: ``[..., 4, D_periph]`` peripheral sub-patch latents.
        dense_foveal_tokens: ``[..., 4, D_fov]`` matching dense foveal merged tokens.
        steps: full-batch optimisation steps.
        lr: Adam learning rate.
        cos_weight: weight of the ``1 - cos`` term added to the MSE.

    Returns:
        Per-step loss history (the loss *before* each update).  The projector is left in
        ``eval`` mode.
    """
    if subpatch_latents.shape[:-1] != dense_foveal_tokens.shape[:-1]:
        raise ValueError(
            f"shape mismatch: {tuple(subpatch_latents.shape)} vs {tuple(dense_foveal_tokens.shape)}"
        )
    x = subpatch_latents.detach()
    y = dense_foveal_tokens.detach()
    param = next(projector.parameters())
    x = x.to(device=param.device, dtype=param.dtype)
    y = y.to(device=param.device, dtype=param.dtype)
    projector.train()
    opt = torch.optim.Adam(projector.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[float] = []
    with torch.enable_grad():
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss = _projection_loss(projector(x), y, cos_weight)
            loss.backward()
            opt.step()
            history.append(float(loss.detach()))
    projector.eval()
    return history


# --------------------------------------------------------------------------------------
# Taylor impact
# --------------------------------------------------------------------------------------


def compute_taylor_loss_impact(
    foveal_tokens: Tensor,
    projected_periph_tokens: Tensor,
    loss_fn: Callable[[Tensor], Tensor],
) -> Tensor:
    """First-order loss degradation of downgrading each region to peripheral tokens.

    Args:
        foveal_tokens: ``[B, T, R, 4, D_fov]`` dense foveal merged tokens.
        projected_periph_tokens: ``[B, T, R, 4, D_fov]`` ``Proj(peripheral sub-patches)``.
        loss_fn: maps foveal tokens ``[B, T, R, 4, D_fov]`` to the teacher loss (a scalar;
            non-scalar outputs are summed).

    Returns:
        ``[B, T, R]`` non-negative impact
        ``relu((g * (P - F)).sum(-1)).sum(-1)`` with ``g = dL/dF`` (one backward pass).
        The result is detached.
    """
    if foveal_tokens.shape != projected_periph_tokens.shape:
        raise ValueError(
            f"shape mismatch: {tuple(foveal_tokens.shape)} vs {tuple(projected_periph_tokens.shape)}"
        )
    if foveal_tokens.dim() != 5:
        raise ValueError(f"expected [B, T, R, 4, D], got {tuple(foveal_tokens.shape)}")
    fov = foveal_tokens.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        loss = loss_fn(fov)
        if loss.dim() > 0:
            loss = loss.sum()
        (g,) = torch.autograd.grad(loss, fov, allow_unused=True)
    if g is None:  # loss independent of the foveal tokens
        g = torch.zeros_like(fov)
    delta = projected_periph_tokens.detach().to(g.dtype) - fov.detach()
    return F.relu((g.detach() * delta).sum(dim=-1)).sum(dim=-1)


# --------------------------------------------------------------------------------------
# Router distillation
# --------------------------------------------------------------------------------------


def router_distillation_loss(
    router_scores: Tensor,
    oracle_impact: Tensor,
    temperature: float = 1.0,
    *,
    scale_invariant: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """ListNet / softmax-KL ranking loss over the ``T * R`` regions of each chunk.

    ``KL(softmax(oracle / temperature) || softmax(router_scores))`` averaged over the batch
    rows whose oracle carries signal.  Rows where the oracle is (numerically) all zero have no
    ranking information and are excluded; if every row is empty the loss is an exact zero
    that still depends on ``router_scores`` (so ``backward()`` works and yields zero grads).

    Args:
        router_scores: ``[B, T, R]`` (or ``[B, N]``) router scores (logits).
        oracle_impact: same shape, Taylor impact (treated as a constant target).
        temperature: softmax temperature of the target distribution.
        scale_invariant: divide each oracle row by its max |value| first, so ``temperature``
            does not depend on the arbitrary scale of the teacher loss.
    """
    if router_scores.shape != oracle_impact.shape:
        raise ValueError(
            f"shape mismatch: {tuple(router_scores.shape)} vs {tuple(oracle_impact.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    B = router_scores.shape[0]
    s = router_scores.reshape(B, -1)
    o = oracle_impact.detach().reshape(B, -1).to(s.dtype)
    o = torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)
    row_max = o.abs().amax(dim=-1, keepdim=True)
    valid = row_max.squeeze(-1) > eps
    if scale_invariant:
        o = o / row_max.clamp_min(eps)
    target = torch.softmax(o / temperature, dim=-1)
    log_p = torch.log_softmax(s, dim=-1)
    # KL(target || p) = sum target * (log target - log p); xlogy handles target == 0.
    kl = (torch.special.xlogy(target, target) - target * log_p).sum(dim=-1)
    if not bool(valid.any()):
        return s.sum() * 0.0
    w = valid.to(kl.dtype)
    return (kl * w).sum() / w.sum()


# --------------------------------------------------------------------------------------
# Optional real teacher: Qwen3-VL
# --------------------------------------------------------------------------------------


class Qwen3VLTaylorOracle:  # pragma: no cover - needs transformers + a model download (GPU)
    """Build a teacher ``loss_fn`` for ``compute_taylor_loss_impact`` from Qwen3-VL.

    The foveal tokens ``[B, T, R, 4, D]`` must already live in the LLM embedding space,
    i.e. be the output of Qwen3-VL's own patch merger (``SparseFovealViT`` with
    ``backbone="qwen3_vl_4b"`` gives exactly that; ``D = out_hidden_size``, 2560 for the 4B
    model).  ``loss_fn`` flattens them in ``(t, r, token)`` order, writes them into the
    ``<|image_pad|>`` placeholder positions of a chat prompt and returns the answer NLL.

    Simplifications (fine for a *ranking* oracle, documented for honesty):

    * Visual tokens are injected via ``inputs_embeds``; without ``image_grid_thw`` the model
      uses 1D text positions for them instead of the multimodal M-RoPE layout.
    * DeepStack intermediate visual features are not injected.

    Example::

        oracle = Qwen3VLTaylorOracle(device="cuda").load()
        fov = vit.dense_region_tokens(frames)            # [1, T, R, 4, 2560]
        loss_fn = oracle.make_loss_fn("What does the LED show?", "7", num_visual_tokens=fov[0].numel() // fov.shape[-1])
        impact = compute_taylor_loss_impact(fov, proj(periph.subpatch_latents), loss_fn)
    """

    DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
    IMAGE_PAD = "<|image_pad|>"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        load: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = dtype
        self.model: Any = None
        self.processor: Any = None
        if load:
            self.load()

    def load(self) -> "Qwen3VLTaylorOracle":
        if self.model is not None:
            return self
        try:
            import transformers  # noqa: PLC0415
        except ImportError as e:
            raise ImportError("Qwen3VLTaylorOracle needs `pip install jepacodec[hf]`") from e
        cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None) or getattr(
            transformers, "AutoModelForImageTextToText"
        )
        model = cls.from_pretrained(self.model_id, torch_dtype=self.dtype)
        model.to(self.device).eval().requires_grad_(False)
        self.model = model
        self.processor = transformers.AutoProcessor.from_pretrained(self.model_id)
        return self

    @property
    def hidden_size(self) -> int:
        self.load()
        cfg = self.model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        return int(text_cfg.hidden_size)

    def build_inputs(self, question: str, answer: str, num_visual_tokens: int) -> dict[str, Tensor]:
        """Tokenise a single-turn chat with ``num_visual_tokens`` image placeholders."""
        self.load()
        tok = self.processor.tokenizer
        prompt = (
            "<|im_start|>user\n<|vision_start|>"
            + self.IMAGE_PAD * int(num_visual_tokens)
            + "<|vision_end|>"
            + question
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_ids = tok(prompt, add_special_tokens=False).input_ids
        answer_ids = tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
        input_ids = torch.tensor([prompt_ids + answer_ids], device=self.device)
        labels = torch.tensor([[-100] * len(prompt_ids) + answer_ids], device=self.device)
        pad_id = tok.convert_tokens_to_ids(self.IMAGE_PAD)
        visual_mask = input_ids == pad_id
        if int(visual_mask.sum()) != int(num_visual_tokens):
            raise RuntimeError("image placeholder tokenisation mismatch")
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "visual_mask": visual_mask,
        }

    def make_loss_fn(
        self, question: str, answer: str, num_visual_tokens: int
    ) -> Callable[[Tensor], Tensor]:
        """Return ``loss_fn(foveal_tokens [B, T, R, 4, D]) -> scalar answer NLL``."""
        inputs = self.build_inputs(question, answer, num_visual_tokens)
        model = self.model
        embed = model.get_input_embeddings()

        def loss_fn(foveal_tokens: Tensor) -> Tensor:
            B, D = foveal_tokens.shape[0], foveal_tokens.shape[-1]
            vis = foveal_tokens.reshape(B, -1, D)
            if vis.shape[1] != num_visual_tokens:
                raise ValueError(f"expected {num_visual_tokens} visual tokens, got {vis.shape[1]}")
            ids = inputs["input_ids"].expand(B, -1)
            emb = embed(ids)
            mask = inputs["visual_mask"].expand(B, -1).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, vis.to(device=emb.device, dtype=emb.dtype))
            out = model(
                inputs_embeds=emb,
                attention_mask=inputs["attention_mask"].expand(B, -1),
                labels=inputs["labels"].expand(B, -1),
            )
            return out.loss.float()

        return loss_fn
