"""Qwen3-VL image prefill with reused native ViT and DeepStack states, verified against HF."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .prompts import candidate_mass, label_ids, prompt
from .protocol import POINT

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


@dataclass
class Frames:
    grid: torch.Tensor
    visual: torch.Tensor
    deepstack: list[torch.Tensor]
    index: dict[float, int]
    offsets: tuple[float, ...] = (-5.0, 5.0)

    def select(self, trial, questions):
        centers = questions[trial.source]["centers"]
        return [self.index[centers[i] + dt] for i in trial.order for dt in self.offsets]


class Verifier:
    def __init__(self, model, processor, *, candidate_prefix=False):
        self.core = model.model
        self.core.eval()
        self.device = model.device
        self.processor = processor
        self.tok = processor.tokenizer
        self.tok.padding_side = "left"
        self.head = model.lm_head.weight.detach().float()
        self.token_ids = {}
        self.candidate_prefix = candidate_prefix

    @classmethod
    def load(cls, *, candidate_prefix=False):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("Pretrained evaluation requires CUDA. No CPU weight download.")
        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        return cls(model, processor, candidate_prefix=candidate_prefix)

    def clock(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.inference_mode()
    def encode(self, images, index, batch_size=32):
        # Every frame in this video has exactly the same letterboxed shape.
        grids, features, deep = [], [], []
        for i in range(0, len(images), batch_size):
            batch = self.processor.image_processor(
                images=images[i : i + batch_size], do_resize=False, return_tensors="pt"
            )
            grid = batch.image_grid_thw
            grids.append(grid)
            vis, stack = self.core.get_image_features(batch.pixel_values.to(self.device), grid.to(self.device))
            features.append(torch.stack(vis))
            deep.append([x.reshape(len(vis), *vis[0].shape) for x in stack])
        grid = torch.cat(grids)
        if len(grid) != len(images) or not (grid == grid[0]).all():
            raise ValueError("Inconsistent visual grids")
        return Frames(grid, torch.cat(features), [torch.cat(level) for level in zip(*deep)], index)

    def _prepare(self, trials, questions, frames):
        raw, texts, images, ids = [], [], [], []
        count = frames.visual.shape[1]
        pad = self.processor.image_token
        for trial in trials:
            text, candidates = prompt(
                self.processor,
                trial,
                questions,
                candidate_prefix=self.candidate_prefix,
                n_frames=len(frames.offsets),
            )
            selection = frames.select(trial, questions)
            if text.count(pad) != len(selection):
                raise ValueError("Image count disagrees with template")
            raw.append(text)
            images.extend(selection)
            # Same image token expansion as Qwen3VLProcessor, with fixed, cached grids.
            texts.append(text.replace(pad, pad * count))
            tokens = label_ids(self.tok, text, candidates)
            for label, token in zip(trial.labels, tokens):
                if self.token_ids.setdefault(label, token) != token:
                    raise ValueError("Inconsistent token IDs")
            ids.append(tokens)
        batch = self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        return raw, images, batch, ids

    def _cached(self, frames, images, batch):
        ids, mask = batch.input_ids, batch.attention_mask
        pos, _ = self.core.get_rope_index(ids, frames.grid[images], attention_mask=mask)
        ids = ids.to(self.device)
        x = self.core.get_input_embeddings()(ids)
        image_mask = ids == self.core.config.image_token_id
        idx = torch.tensor(images, device=self.device)
        x[image_mask] = frames.visual.index_select(0, idx).flatten(0, 1).to(x.dtype)
        deep = [level.index_select(0, idx).flatten(0, 1) for level in frames.deepstack]
        out = self.core.language_model(
            inputs_embeds=x,
            attention_mask=mask.to(self.device),
            position_ids=pos.to(self.device),
            visual_pos_masks=image_mask,
            deepstack_visual_embeds=deep,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state[:, -2:]

    def _score(self, hidden, tokens):
        # Normalize over the entire vocabulary before gathering the single-token continuations.
        full = F.linear(hidden.float(), self.head).log_softmax(dim=-1)
        return full.gather(1, torch.tensor(tokens, device=self.device)).cpu()

    @torch.inference_mode()
    def parity(self, trials, questions, frames, images):
        """Compare the identical padded batch to native multiple-image processing and model forward."""
        raw, ix, batch, tokens = self._prepare(trials, questions, frames)
        native = self.processor(
            text=raw, images=[images[i] for i in ix], do_resize=False, padding=True, return_tensors="pt"
        )
        if (
            not torch.equal(native.input_ids, batch.input_ids)
            or not torch.equal(native.attention_mask, batch.attention_mask)
            or not torch.equal(native.image_grid_thw, frames.grid[ix])
        ):
            raise ValueError("Native token, mask, or visual grid mismatch")
        native_out = self.core(**native.to(self.device), use_cache=False, return_dict=True)
        ref = self._score(native_out.last_hidden_state[:, -1], tokens)
        cached = self._score(self._cached(frames, ix, batch)[:, -1], tokens)
        delta = float((ref - cached).abs().max())
        if not torch.isfinite(cached).all() or not torch.isfinite(ref).all() or delta > 0.25:
            raise ValueError(f"Native candidate log-probability mismatch: {delta}")
        return {
            "arm": trials[0].arm,
            "n": len(trials),
            "max_abs_logp_diff": delta,
            "argmax_agree": int((ref.argmax(-1) == cached.argmax(-1)).sum()),
        }

    @torch.inference_mode()
    def score(self, trials, questions, frames):
        start = self.clock()
        _, ix, batch, tokens = self._prepare(trials, questions, frames)
        prepared = self.clock()
        hidden = self._cached(frames, ix, batch)
        scores = self._score(hidden[:, -1], tokens)
        stop = self.clock()
        ms = 1000 * (stop - prepared) / len(trials)
        preparation_ms = 1000 * (prepared - start) / len(trials)
        rows = []
        for trial, logp, length in zip(trials, scores.tolist(), batch.attention_mask.sum(-1).tolist()):
            rows.append(
                dict(
                    **trial.record(),
                    logp=logp,
                    mass=candidate_mass(logp),
                    tokens=length,
                    padded_tokens=batch.input_ids.shape[1],
                    visual_tokens=len(frames.offsets) * len(trial.order) * frames.visual.shape[1],
                    prefill_ms=ms,
                    prepare_ms=preparation_ms,
                )
            )
        if self.candidate_prefix and trials[0].arm != POINT:
            # Diagnostic readout only. The preceding token is causal and cannot see the forced word.
            word = self.tok(" Candidate", add_special_tokens=False).input_ids[0]
            if not (batch.input_ids[:, -1] == word).all():
                raise ValueError("Expected a single Candidate token after the original prefix")
            direct = F.linear(hidden[:, -2].float(), self.head).log_softmax(-1)
            label_lp = direct.gather(1, torch.tensor(tokens, device=self.device)).cpu().tolist()
            tops = direct.argmax(-1).tolist()
            prob = direct[:, word].exp().tolist()
            for row, logp, top, mass in zip(rows, label_lp, tops, prob):
                row.update(direct_logp=logp, direct_top=self.tok.decode([top]), candidate_word_prob=mass)
        return rows
