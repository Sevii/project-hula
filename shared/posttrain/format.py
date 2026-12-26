"""Conversation rendering, masking, and padding for Hula SFT and evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch

CONTROL_MARKER_RE = re.compile(r"<\||</?think>|\x00", re.IGNORECASE)
DEFAULT_MAX_TOKENS = 1024


@dataclass(frozen=True)
class RenderedConversation:
    """One tokenized conversation ready for right-padded SFT batching."""

    id: str
    dataset: str
    primary_intent: str
    family_id: str
    prompt_ids: list[int]
    answer_ids: list[int]
    target_ids: list[int]
    input_ids: list[int]
    labels: list[int]
    total_tokens: int
    supervised_tokens: int


@dataclass(frozen=True)
class SFTMicrobatch:
    """Right-padded microbatch tensors and accounting metadata."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    supervised_tokens: int
    padded_tokens: int
    ids: list[str]
    intents: list[str]
    datasets: list[str]


def special_token_ids(tokenizer: Any) -> tuple[int, int, set[int], set[str]]:
    """Resolve EOS, PAD, and all added special token IDs/strings from a tokenizer."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must define both '<|eos|>' and '<|pad|>' special tokens")
    added = tokenizer.get_added_tokens_decoder()
    special_ids = {int(tid) for tid, tok in added.items() if getattr(tok, "special", False)}
    special_ids.update({int(eos_id), int(pad_id)})
    special_strs = {str(tok.content) for tok in added.values() if getattr(tok, "special", False)}
    return int(eos_id), int(pad_id), special_ids, special_strs


def validate_messages(
    record_id: str,
    messages: Any,
    *,
    expect_final_assistant: bool = True,
    special_strs: set[str] | None = None,
) -> list[dict[str, str]]:
    """Validate role alternation, content strings, and absence of control markers."""
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Record {record_id!r}: messages must be a non-empty list")
    if expect_final_assistant:
        if len(messages) < 2 or len(messages) % 2 != 0:
            raise ValueError(f"Record {record_id!r}: expected even alternating user/assistant turns")
    else:
        if len(messages) % 2 != 1:
            raise ValueError(f"Record {record_id!r}: prompt history must end with a user turn")

    out: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        expected_role = "user" if idx % 2 == 0 else "assistant"
        if not isinstance(msg, dict) or set(msg.keys()) != {"role", "content"}:
            raise ValueError(f"Record {record_id!r}: malformed message at turn {idx}")
        role = msg["role"]
        content = msg["content"]
        if role != expected_role:
            raise ValueError(f"Record {record_id!r}: turn {idx} expected role {expected_role!r}, got {role!r}")
        if not isinstance(content, str):
            raise TypeError(f"Record {record_id!r}: turn {idx} content must be a string")
        if content == "" or not content.strip():
            raise ValueError(f"Record {record_id!r}: turn {idx} has empty content")
        if CONTROL_MARKER_RE.search(content):
            raise ValueError(f"Record {record_id!r}: embedded control marker in turn {idx}")
        if special_strs:
            for tok_str in special_strs:
                if tok_str and tok_str in content:
                    raise ValueError(f"Record {record_id!r}: embedded special token {tok_str!r} in turn {idx}")
        out.append({"role": role, "content": content})
    return out


def training_messages(
    messages: list[dict[str, str]], dataset: str, intent: str, output_format: str | None,
) -> list[dict[str, str]]:
    """Make the v9 grading contract visible without rewriting the frozen bundle."""
    if dataset != "lua" or intent not in ("fix", "edit"):
        return messages
    instructions = {
        "code": "Return only raw Lua code without Markdown or explanation.",
        "sentence_and_code": "Give one explanatory sentence followed by exactly one fenced Lua code block.",
    }
    if output_format not in instructions:
        raise ValueError(f"Missing or unknown Lua {intent} output format: {output_format!r}")
    prompt = messages[-2]
    suffix = instructions[output_format]
    if prompt["content"].rstrip().endswith(suffix):
        return messages
    return [*messages[:-2], {**prompt, "content": prompt["content"] + "\n\n" + suffix}, messages[-1]]


def render_prefix(messages: list[dict[str, str]]) -> str:
    """Render visible conversation history ending with the final 'Assistant\\n' cue."""
    return "".join(f"{m['role'].title()}\n{m['content']}\n" for m in messages) + "Assistant\n"


def encode_prompt_prefix(
    record_id: str,
    visible_messages: list[dict[str, str]],
    tokenizer: Any,
) -> tuple[str, list[int]]:
    """Validate and encode visible turns ending with 'Assistant\\n' (shared by train & eval)."""
    _, _, special_ids, special_strs = special_token_ids(tokenizer)
    cleaned = validate_messages(
        record_id,
        visible_messages,
        expect_final_assistant=False,
        special_strs=special_strs,
    )
    prefix = render_prefix(cleaned)
    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False).ids)
    if not prompt_ids:
        raise ValueError(f"Record {record_id!r}: encoded prompt prefix is empty")
    if any(tid in special_ids for tid in prompt_ids):
        raise ValueError(f"Record {record_id!r}: special token ID appeared in encoded prompt")
    if tokenizer.decode(prompt_ids, skip_special_tokens=False) != prefix:
        raise ValueError(f"Record {record_id!r}: prompt prefix failed tokenizer round-trip")
    return prefix, prompt_ids


def render_conversation(
    record_id: str,
    messages: list[dict[str, str]],
    tokenizer: Any,
    *,
    dataset: str = "",
    primary_intent: str = "",
    family_id: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> RenderedConversation:
    """Render and shift one SFT conversation, supervising only the final answer and one EOS."""
    eos_id, _, special_ids, special_strs = special_token_ids(tokenizer)
    cleaned = validate_messages(
        record_id,
        messages,
        expect_final_assistant=True,
        special_strs=special_strs,
    )
    prefix = render_prefix(cleaned[:-1])
    answer = cleaned[-1]["content"]

    prompt_ids = list(tokenizer.encode(prefix, add_special_tokens=False).ids)
    answer_ids = list(tokenizer.encode(answer, add_special_tokens=False).ids)
    if not prompt_ids:
        raise ValueError(f"Record {record_id!r}: empty encoded prompt")
    if not answer_ids:
        raise ValueError(f"Record {record_id!r}: empty encoded answer")
    if any(tid in special_ids for tid in prompt_ids) or any(tid in special_ids for tid in answer_ids):
        raise ValueError(f"Record {record_id!r}: special token ID appeared in rendered text")

    decoded = tokenizer.decode(prompt_ids + answer_ids, skip_special_tokens=False)
    if decoded != prefix + answer:
        raise ValueError(f"Record {record_id!r}: conversation failed tokenizer round-trip")

    target_ids = answer_ids + [eos_id]
    total_tokens = len(prompt_ids) + len(target_ids)
    if total_tokens > max_tokens:
        raise ValueError(
            f"Record {record_id!r}: rendered length {total_tokens} exceeds max_tokens={max_tokens}"
        )

    input_ids = prompt_ids + target_ids[:-1]
    labels = [-100] * (len(prompt_ids) - 1) + target_ids
    assert len(input_ids) == len(labels) == total_tokens - 1

    return RenderedConversation(
        id=record_id,
        dataset=dataset,
        primary_intent=primary_intent,
        family_id=family_id,
        prompt_ids=prompt_ids,
        answer_ids=answer_ids,
        target_ids=target_ids,
        input_ids=input_ids,
        labels=labels,
        total_tokens=total_tokens,
        supervised_tokens=len(target_ids),
    )


def collate_sft_batch(
    examples: list[RenderedConversation],
    pad_id: int,
    *,
    pad_to_length: int | None = None,
) -> SFTMicrobatch:
    """Right-pad input_ids with PAD and labels with -100."""
    if not examples:
        raise ValueError("Cannot collate an empty microbatch")
    max_len = max(len(ex.input_ids) for ex in examples)
    if pad_to_length is not None:
        if pad_to_length < max_len:
            raise ValueError(f"pad_to_length={pad_to_length} is shorter than max example length {max_len}")
        max_len = pad_to_length

    bsz = len(examples)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    supervised = 0
    padded = 0
    for i, ex in enumerate(examples):
        seq_len = len(ex.input_ids)
        input_ids[i, :seq_len] = torch.tensor(ex.input_ids, dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(ex.labels, dtype=torch.long)
        supervised += ex.supervised_tokens
        padded += max_len - seq_len

    return SFTMicrobatch(
        input_ids=input_ids,
        labels=labels,
        supervised_tokens=supervised,
        padded_tokens=padded,
        ids=[ex.id for ex in examples],
        intents=[ex.primary_intent for ex in examples],
        datasets=[ex.dataset for ex in examples],
    )
