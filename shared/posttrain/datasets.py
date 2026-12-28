"""Dataset loading, whole-step microbatching, and supervised-only FP32 SFT loss."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from shared.posttrain.contracts import (
    ConversationRecord,
    LoadedSFTBundles,
    load_sft_bundles,
    load_v9_bundles,
)
from shared.posttrain.format import (
    DEFAULT_MAX_TOKENS,
    RenderedConversation,
    SFTMicrobatch,
    collate_sft_batch,
    render_conversation,
    special_token_ids,
    training_messages,
)


@dataclass(frozen=True)
class OptimizerStepBatch:
    """One full optimizer update decomposed into right-padded microbatches."""

    step_index: int
    microbatches: list[SFTMicrobatch]
    total_supervised_tokens: int
    total_padded_tokens: int
    example_ids: list[str]
    intent_counts: dict[str, int]
    dataset_counts: dict[str, int]


class SFTDataset:
    """Verified, pre-rendered SFT conversation collection with exact token accounting."""

    def __init__(
        self,
        examples: list[RenderedConversation],
        pad_id: int,
        eos_id: int,
        *,
        bundle_hashes: dict[str, dict[str, str]] | None = None,
        manifest_hashes: dict[str, str] | None = None,
        tokenizer_sha256: str | None = None,
    ) -> None:
        if not examples:
            raise ValueError("SFTDataset requires at least one rendered conversation")
        self.examples = examples
        self.pad_id = int(pad_id)
        self.eos_id = int(eos_id)
        self.bundle_hashes = bundle_hashes or {}
        self.manifest_hashes = manifest_hashes or {}
        self.tokenizer_sha256 = tokenizer_sha256
        self.by_id = {ex.id: ex for ex in examples}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> RenderedConversation:
        return self.examples[idx]

    @classmethod
    def from_loaded_bundles(
        cls,
        loaded: LoadedSFTBundles,
        tokenizer: Any,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        verify_expected_tokens: bool = True,
        explicit_formats: bool = True,
    ) -> SFTDataset:
        eos_id, pad_id, _, _ = special_token_ids(tokenizer)
        rendered: list[RenderedConversation] = []
        for rec in loaded.rows:
            ex = render_conversation(
                rec.id,
                rec.messages,
                tokenizer,
                dataset=rec.dataset,
                primary_intent=rec.primary_intent,
                family_id=rec.family_id,
                max_tokens=max_tokens,
            )
            if verify_expected_tokens and rec.expected_tokens is not None:
                exp_prompt = rec.expected_tokens.get("prompt")
                exp_target = rec.expected_tokens.get("target_with_eos")
                if exp_prompt is not None and len(ex.prompt_ids) != exp_prompt:
                    raise ValueError(
                        f"Record {rec.id!r}: prompt tokens {len(ex.prompt_ids)} != recorded {exp_prompt}"
                    )
                if exp_target is not None and ex.supervised_tokens != exp_target:
                    raise ValueError(
                        f"Record {rec.id!r}: supervised tokens {ex.supervised_tokens} != recorded {exp_target}"
                    )
            # Verify original lengths first. Only the training view gains an explicit cue.
            if explicit_formats:
                messages = training_messages(rec.messages, rec.dataset, rec.primary_intent, rec.output_format)
                if messages is not rec.messages:
                    ex = render_conversation(
                        rec.id, messages, tokenizer, dataset=rec.dataset, primary_intent=rec.primary_intent,
                        family_id=rec.family_id, max_tokens=max_tokens,
                    )
            rendered.append(ex)
        return cls(
            rendered,
            pad_id=pad_id,
            eos_id=eos_id,
            bundle_hashes=loaded.bundle_hashes,
            manifest_hashes=loaded.manifest_hashes,
            tokenizer_sha256=loaded.tokenizer_sha256,
        )

    @classmethod
    def from_records(
        cls,
        records: list[ConversationRecord],
        tokenizer: Any,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        verify_expected_tokens: bool = True,
        explicit_formats: bool = True,
    ) -> SFTDataset:
        loaded = LoadedSFTBundles(
            rows=records,
            bundle_hashes={},
            manifest_hashes={},
            tokenizer_sha256=None,
        )
        return cls.from_loaded_bundles(
            loaded,
            tokenizer,
            max_tokens=max_tokens,
            verify_expected_tokens=verify_expected_tokens,
            explicit_formats=explicit_formats,
        )

    @classmethod
    def from_v9_root(
        cls,
        data_root: Path,
        tokenizer_path: Path,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        excluded_families: set[tuple[str, str]] | set[str] | None = None,
        verify_expected_tokens: bool = True,
        explicit_formats: bool = True,
    ) -> SFTDataset:
        loaded = load_v9_bundles(
            data_root,
            tokenizer_path=tokenizer_path,
            excluded_families=excluded_families,
        )
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return cls.from_loaded_bundles(
            loaded,
            tokenizer,
            max_tokens=max_tokens,
            verify_expected_tokens=verify_expected_tokens,
            explicit_formats=explicit_formats,
        )

    @classmethod
    def from_bundles(
        cls,
        bundles: list[tuple[str, Path]],
        tokenizer_path: Path,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        excluded_families: set[tuple[str, str]] | set[str] | None = None,
        verify_expected_tokens: bool = True,
        explicit_formats: bool = True,
    ) -> SFTDataset:
        loaded = load_sft_bundles(
            bundles,
            tokenizer_path=tokenizer_path,
            excluded_families=excluded_families,
        )
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return cls.from_loaded_bundles(
            loaded,
            tokenizer,
            max_tokens=max_tokens,
            verify_expected_tokens=verify_expected_tokens,
            explicit_formats=explicit_formats,
        )

    def summary(self) -> dict[str, Any]:
        by_ds: dict[str, dict[str, int]] = {}
        for ds in sorted({ex.dataset for ex in self.examples}):
            sub = [ex for ex in self.examples if ex.dataset == ds]
            by_ds[ds] = {
                "conversations": len(sub),
                "rendered_tokens": sum(ex.total_tokens for ex in sub),
                "supervised_tokens": sum(ex.supervised_tokens for ex in sub),
                "longest": max(ex.total_tokens for ex in sub),
            }
        by_intent = dict(sorted(Counter(f"{ex.dataset}:{ex.primary_intent}" for ex in self.examples).items()))
        return {
            "conversations": len(self.examples),
            "rendered_tokens": sum(ex.total_tokens for ex in self.examples),
            "supervised_tokens": sum(ex.supervised_tokens for ex in self.examples),
            "longest": max(ex.total_tokens for ex in self.examples),
            "by_dataset": by_ds,
            "by_intent": by_intent,
            "bundle_hashes": self.bundle_hashes,
            "manifest_hashes": self.manifest_hashes,
            "tokenizer_sha256": self.tokenizer_sha256,
        }


def make_step_batch(
    examples: list[RenderedConversation],
    order: list[int],
    *,
    step_index: int,
    cursor: int,
    batch_size: int,
    microbatch_size: int,
    pad_id: int,
    pad_to_length: int | None = None,
) -> tuple[OptimizerStepBatch, int]:
    """Slice one optimizer update from `order[cursor:cursor+batch_size]` and verify supervised tokens > 0."""
    if batch_size < 1 or microbatch_size < 1:
        raise ValueError("batch_size and microbatch_size must be >= 1")
    step_indices = order[cursor : cursor + batch_size]
    if not step_indices:
        raise ValueError(f"Step {step_index}: no examples remaining at cursor={cursor}")
    step_examples = [examples[idx] for idx in step_indices]

    microbatches: list[SFTMicrobatch] = []
    for start in range(0, len(step_examples), microbatch_size):
        chunk = step_examples[start : start + microbatch_size]
        microbatches.append(collate_sft_batch(chunk, pad_id=pad_id, pad_to_length=pad_to_length))

    total_sup = sum(mb.supervised_tokens for mb in microbatches)
    if total_sup <= 0:
        raise ValueError(f"Step {step_index}: optimizer update has zero supervised tokens")
    total_pad = sum(mb.padded_tokens for mb in microbatches)
    intent_counts = dict(sorted(Counter(ex.primary_intent for ex in step_examples).items()))
    dataset_counts = dict(sorted(Counter(ex.dataset for ex in step_examples).items()))
    return (
        OptimizerStepBatch(
            step_index=step_index,
            microbatches=microbatches,
            total_supervised_tokens=total_sup,
            total_padded_tokens=total_pad,
            example_ids=[ex.id for ex in step_examples],
            intent_counts=intent_counts,
            dataset_counts=dataset_counts,
        ),
        cursor + len(step_indices),
    )


def supervised_cross_entropy_sum(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, int]:
    """Project only supervised final hidden states in chunks and return (FP32 CE sum, valid count)."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be >= 1")
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = labels.reshape(-1)
    valid_mask = flat_t != -100
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return (flat_h.sum() * 0.0).float(), 0

    sup_h = flat_h[valid_mask]
    sup_t = flat_t[valid_mask]

    total_loss = flat_h.new_zeros((), dtype=torch.float32)
    for start in range(0, valid_count, chunk_tokens):
        end = min(valid_count, start + chunk_tokens)
        logits_c = F.linear(sup_h[start:end], lm_head_weight)
        total_loss = total_loss + F.cross_entropy(logits_c.float(), sup_t[start:end], reduction="sum")
    return total_loss, valid_count


def audit_v9_dataset(
    data_root: Path,
    tokenizer_path: Path,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    excluded_families: set[tuple[str, str]] | set[str] | None = None,
) -> dict[str, Any]:
    """Full audit of the reviewed v9 SFT bundles."""
    ds = SFTDataset.from_v9_root(
        data_root,
        tokenizer_path,
        max_tokens=max_tokens,
        excluded_families=excluded_families,
        explicit_formats=False,
    )
    return ds.summary()
