"""Deterministic, strictly prefix-causal visible-text interaction parser for Raptor-Memory."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

# Matches a canonical MazeEval row prefix up to the 4th view distance:
#   "(x,y) N E S W" followed by a delimiter (" " before an action or "\n" at row end).
_OBS_RE = re.compile(r"\(\d+,\d+\) \d+ \d+ \d+ \d+(?=[ \n])")
_ACTION_RE = re.compile(r" ([NESW])\n")


@dataclass(frozen=True)
class EventSpan:
    """One completed `(origin, action, outcome)` interaction located by token offsets."""

    origin_start: int
    origin_end: int
    action_start: int
    action_end: int
    outcome_start: int
    outcome_end: int
    boundary_pos: int
    doc_id: int = 0

    def __post_init__(self):
        if not (
            0 <= self.origin_start < self.origin_end
            and self.origin_end <= self.action_start < self.action_end
            and self.action_end <= self.outcome_start < self.outcome_end
            and self.boundary_pos >= self.outcome_end - 1
        ):
            raise ValueError(f"Invalid causal EventSpan: {self}")


def _char_span_to_tokens(
    char_start: int, char_end: int, tok_starts: list[int], tok_ends: list[int]
) -> tuple[int, int]:
    """Map a character range `[char_start, char_end)` to minimal covering token indices."""
    t_start = None
    t_end = None
    for idx, (s, e) in enumerate(zip(tok_starts, tok_ends, strict=True)):
        if e > char_start and s < char_end:
            if t_start is None:
                t_start = idx
            t_end = idx + 1
    assert t_start is not None and t_end is not None
    return t_start, t_end


class StreamingMazeEventParser:
    """Prefix-causal incremental parser for visible MazeEval interaction transcripts.

    Supports arbitrary chunk sizes, EOS/document resets, and exact snapshot/restore for
    rewinding or branching. Never inspects tokens beyond the currently visible prefix.
    """

    def __init__(
        self,
        decode_token: Callable[[int], str],
        *,
        eos_id: int = 1,
    ):
        self.decode_token = decode_token
        self.eos_id = int(eos_id)
        self.reset()

    def reset(self) -> None:
        self._pos = 0
        self._doc_id = 0
        self._doc_text = ""
        self._tok_starts: list[int] = []
        self._tok_ends: list[int] = []
        self._tok_abs_pos: list[int] = []
        self._cursor = 0
        self._pending_origin: tuple[int, int] | None = None
        self._pending_action: tuple[int, int] | None = None
        self._events: list[EventSpan] = []

    def _reset_episode(self) -> None:
        self._doc_text = ""
        self._tok_starts = []
        self._tok_ends = []
        self._tok_abs_pos = []
        self._cursor = 0
        self._pending_origin = None
        self._pending_action = None

    def snapshot(self) -> dict:
        return {
            "pos": self._pos,
            "doc_id": self._doc_id,
            "doc_text": self._doc_text,
            "tok_starts": list(self._tok_starts),
            "tok_ends": list(self._tok_ends),
            "tok_abs_pos": list(self._tok_abs_pos),
            "cursor": self._cursor,
            "pending_origin": self._pending_origin,
            "pending_action": self._pending_action,
            "events": copy.deepcopy(self._events),
        }

    def restore(self, snap: dict) -> None:
        self._pos = int(snap["pos"])
        self._doc_id = int(snap["doc_id"])
        self._doc_text = str(snap["doc_text"])
        self._tok_starts = list(snap["tok_starts"])
        self._tok_ends = list(snap["tok_ends"])
        self._tok_abs_pos = list(snap["tok_abs_pos"])
        self._cursor = int(snap["cursor"])
        self._pending_origin = snap["pending_origin"]
        self._pending_action = snap["pending_action"]
        self._events = copy.deepcopy(snap["events"])

    @property
    def events(self) -> list[EventSpan]:
        return list(self._events)

    def feed(self, token_ids: Sequence[int]) -> list[EventSpan]:
        """Consume visible tokens one by one and return newly completed events."""
        newly_completed: list[EventSpan] = []
        for raw_tok in token_ids:
            tok = int(raw_tok)
            cur_abs_pos = self._pos
            self._pos += 1
            if tok == self.eos_id:
                self._doc_id += 1
                self._reset_episode()
                continue

            piece = self.decode_token(tok)
            c0 = len(self._doc_text)
            self._doc_text += piece
            c1 = len(self._doc_text)
            self._tok_starts.append(c0)
            self._tok_ends.append(c1)
            self._tok_abs_pos.append(cur_abs_pos)

            # Advance parser strictly within the currently visible prefix.
            while True:
                if self._pending_origin is not None and self._pending_action is None:
                    act_match = _ACTION_RE.match(self._doc_text, self._cursor)
                    if act_match is not None:
                        a_loc0, a_loc1 = _char_span_to_tokens(
                            act_match.start(0),
                            act_match.end(1),
                            self._tok_starts,
                            self._tok_ends,
                        )
                        self._pending_action = (
                            self._tok_abs_pos[a_loc0],
                            self._tok_abs_pos[a_loc1 - 1] + 1,
                        )
                        self._cursor = act_match.end(0)
                        continue
                    # If the next non-action line began, reset pending origin.
                    if self._cursor < len(self._doc_text) and self._doc_text[self._cursor] == "\n":
                        self._cursor += 1
                        continue
                    break

                obs_match = _OBS_RE.search(self._doc_text, self._cursor)
                if obs_match is None:
                    break
                # Only match observations starting at line start (pos 0 or preceded by '\n').
                if obs_match.start() > 0 and self._doc_text[obs_match.start() - 1] != "\n":
                    self._cursor = obs_match.end()
                    continue
                o_loc0, o_loc1 = _char_span_to_tokens(
                    obs_match.start(),
                    obs_match.end(),
                    self._tok_starts,
                    self._tok_ends,
                )
                obs_span = (
                    self._tok_abs_pos[o_loc0],
                    self._tok_abs_pos[o_loc1 - 1] + 1,
                )
                self._cursor = obs_match.end()
                if self._pending_origin is not None and self._pending_action is not None:
                    # Publish at `cur_abs_pos` so if a tokenizer merge crossed the
                    # delimiter, the event becomes visible only once the full token is seen.
                    evt = EventSpan(
                        origin_start=self._pending_origin[0],
                        origin_end=self._pending_origin[1],
                        action_start=self._pending_action[0],
                        action_end=self._pending_action[1],
                        outcome_start=obs_span[0],
                        outcome_end=obs_span[1],
                        boundary_pos=max(obs_span[1] - 1, cur_abs_pos),
                        doc_id=self._doc_id,
                    )
                    self._events.append(evt)
                    newly_completed.append(evt)
                self._pending_origin = obs_span
                self._pending_action = None
        return newly_completed


def parse_maze_events(
    token_ids: Sequence[int],
    decode_token: Callable[[int], str],
    *,
    eos_id: int = 1,
) -> list[EventSpan]:
    """Deterministically extract all completed MazeEval interactions from visible tokens."""
    parser = StreamingMazeEventParser(decode_token, eos_id=eos_id)
    parser.feed(token_ids)
    return parser.events
