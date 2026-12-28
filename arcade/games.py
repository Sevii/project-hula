"""Replayable games. A policy receives only the current prompt and action alphabet."""

import json
from dataclasses import dataclass
from pathlib import Path

_source = Path(__file__).with_name("levels.js").read_text()
GAMES = json.loads(_source.split("const levels = ", 1)[1].strip().removesuffix(";"))
POSITIONS = ("start", "junction", "station")


@dataclass(frozen=True)
class Observation:
    prompt: str
    choices: str
    result: str = ""


def _crate(level, moves):
    rows = level["board"]
    width = len(rows[0])
    board = list("".join(rows))
    player, box, goal = (board.index(c) for c in "PCX")
    board[player] = board[box] = "."
    result = ""
    for move in moves:
        step = {"N": -width, "E": 1, "S": width, "W": -1}[move]
        dest = player + step
        if board[dest] == "#" or (dest == box and board[box + step] == "#"):
            continue
        player = dest
        if dest == box:
            box += step
            if box == goal:
                result = "won"
            elif "#" in (board[box - 1], board[box + 1]) and "#" in (
                board[box - width],
                board[box + width],
            ):
                result = "corner"
            if result:
                break
    board[player] = "+" if player == goal else "P"
    board[box] = "*" if box == goal else "C"
    lines = ["".join(board[i : i + width]) for i in range(0, len(board), width)]
    left = level["limit"] - len(moves)
    return (
        [*lines, f"Moves left {left}"],
        "NESW",
        result or ("timeout" if not left else ""),
    )


def _rail(level, moves):
    positions = list(level["start"])
    exit_to, flips, result = level["exit"], 1, ""
    for move in moves:
        if move == "F":
            if not flips:
                raise ValueError("No flip left")
            exit_to = "B" if exit_to == "A" else "A"
            flips -= 1
        for i, train in enumerate("AB"):
            if train != move and positions[i] < 2:
                positions[i] += 1
                if positions[i] == 2 and exit_to != train:
                    result = "misroute"
        if positions == [1, 1]:
            result = "collision"
        if positions == [2, 2] and not result:
            result = "won"
        if result:
            break
    left = level["limit"] - len(moves)

    def label(position):
        if position < 1 and min(level["start"]) < 0:
            return f"{1 - position} to junction"
        return POSITIONS[position]

    lines = [
        f"A {label(positions[0])} B {label(positions[1])}",
        f"Exit {exit_to} Flips left {flips} Ticks left {left}",
    ]
    return lines, "ABFG" if flips else "ABG", result or ("timeout" if not left else "")


def feedback(guess, secret):
    """Both inputs have distinct digits."""
    exact = sum(a == b for a, b in zip(guess, secret, strict=True))
    return exact, len(set(guess) & set(secret)) - exact


def _code(level, moves):
    guesses = [moves[i : i + 3] for i in range(0, len(moves) - 2, 3)]
    pending = moves[3 * len(guesses) :]
    if any(len(set(g)) != len(g) for g in [*guesses, pending]):
        raise ValueError("Digits must be distinct")
    lines = ["Guess Exact Misplaced"]
    for guess in level["clues"] + guesses:
        exact, misplaced = feedback(guess, level["secret"])
        lines.append(f"{guess} {exact} {misplaced}")
    left = level["limit"] - len(guesses)
    lines.append(f"Current {pending.ljust(3, '_')} Guesses left {left}")
    result = "won" if level["secret"] in guesses else "timeout" if not left else ""
    return lines, "".join(d for d in "12345" if d not in pending), result


def _shell(level, moves):
    ball = level["start"]
    for a, b in level["swaps"]:
        if ball in (a, b):
            ball = b if ball == a else a
    lines = [f"Start {level['start']}", "Swaps " + " ".join(level["swaps"])]
    return lines, "ABCD", ("won" if moves == ball else "miss") if moves else ""


def _forge(level, moves):
    value, target = level["start"], level["target"]
    for move in moves:
        candidate = {"A": value + 5, "B": value - 3, "C": value * 2, "D": value / 2}[
            move
        ]
        if 1 <= candidate <= 99 and int(candidate) == candidate:
            value = int(candidate)
        if value == target:
            break
    left = level["limit"] - len(moves)
    lines = [f"Value {value} Target {target} Moves left {left}"]
    return lines, "ABCD", "won" if value == target else "timeout" if not left else ""


_GAMES = {
    "crate": _crate,
    "rail": _rail,
    "code": _code,
    "shell": _shell,
    "forge": _forge,
}


def puzzle_state(game, level, moves=""):
    """Render a supplied level after a legal prefix, using the same rules as the demos."""
    rule = GAMES[game]["rule"]
    if game == "rail" and min(level["start"]) < 0:
        rule = rule.replace(
            "moves start -> junction -> selected station.",
            "moves one step toward the junction or from the junction to the selected station.",
        )
    lines, alphabet, result = _GAMES[game](level, moves)
    if result:
        return Observation("", "", result)
    prompt = "\n".join([rule, *lines, "Choose one of " + " ".join(alphabet)])
    return Observation(prompt, alphabet)


def _state(game, stage, moves):
    return puzzle_state(game, GAMES[game]["rounds"][stage], moves)


def observe(game: str, stage: int, moves: str = "") -> Observation:
    """Replay a prefix, rejecting extra inputs after termination or unavailable actions."""
    if not 0 <= stage < len(GAMES[game]["rounds"]):
        raise ValueError("Unknown stage")
    state = _state(game, stage, "")
    for i, action in enumerate(moves):
        if action not in state.choices:
            raise ValueError(f"Unavailable action {action!r} at turn {i + 1}")
        state = _state(game, stage, moves[: i + 1])
    return state


def play(game, stage, policy):
    """Run one episode. Never send the stage name, private level, or score to the policy."""
    moves = ""
    state = observe(game, stage)
    while not state.result:
        action = policy(state.prompt, state.choices)
        if len(action) != 1 or action not in state.choices:
            raise ValueError(f"Expected one of {state.choices}, got {action!r}")
        moves += action
        state = _state(game, stage, moves)
    return {"game": game, "stage": stage, "moves": moves, "result": state.result}
