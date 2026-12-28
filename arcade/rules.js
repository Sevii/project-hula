"use strict";
// The offline player and Python runner replay the same short action prefixes.
// Cross-language tests compare the public prompt, choices and outcome on each step.
const engines = {
  crate(level, moves) {
    const width = level.board[0].length, cells = [...level.board.join("")];
    let player = cells.indexOf("P"), box = cells.indexOf("C"), result = "", blocked = false;
    const goal = cells.indexOf("X"), wall = pos => cells[pos] === "#";
    cells[player] = cells[box] = ".";
    for (const move of moves) {
      const delta = {N:-width, E:1, S:width, W:-1}[move], next = player + delta;
      blocked = wall(next) || (next === box && wall(box + delta));
      if (blocked) continue;
      player = next;
      if (player === box) {
        box += delta;
        if (box === goal) result = "won";
        else if ((wall(box-1) || wall(box+1)) && (wall(box-width) || wall(box+width))) result = "corner";
        if (result) break;
      }
    }
    cells[player] = player === goal ? "+" : "P";
    cells[box] = box === goal ? "*" : "C";
    const left = level.limit - moves.length;
    const lines = level.board.map((_, i) => cells.slice(i*width,(i+1)*width).join(""));
    lines.push("Moves left " + left);
    return {lines, choices:"NESW", result:result || (!left ? "timeout" : ""),
            cells, width, player, box, goal, left, blocked};
  },
  rail(level, moves) {
    const pos = [...level.start], names = ["start", "junction", "station"];
    let exit = level.exit, flips = 1, result = "", wrong = -1;
    for (const move of moves) {
      if (move === "F") {
        exit = exit === "A" ? "B" : "A";
        flips--;
      }
      for (let i=0; i<2; i++) {
        if (move !== "AB"[i] && pos[i] < 2 && ++pos[i] === 2 && exit !== "AB"[i]) {
          result = "misroute";
          wrong = i;
        }
      }
      if (pos[0] === 1 && pos[1] === 1) result = "collision";
      if (pos.every(p => p === 2) && !result) result = "won";
      if (result) break;
    }
    const left = level.limit - moves.length;
    const lines = ["A " + names[pos[0]] + " B " + names[pos[1]],
                   "Exit " + exit + " Flips left " + flips + " Ticks left " + left];
    return {lines, choices:flips ? "ABFG" : "ABG", result:result || (!left ? "timeout" : ""),
            pos, exit, flips, wrong, left};
  },
  code(level, moves) {
    const guessed = moves.match(/.{3}/g) || [], pending = moves.slice(3*guessed.length);
    const left = level.limit - guessed.length, lines = ["Guess Exact Misplaced"];
    const rows = level.clues.concat(guessed).map(digits => {
      const exact = [...digits].filter((d,i) => level.secret[i] === d).length;
      const misplaced = [...digits].filter(d => level.secret.includes(d)).length - exact;
      lines.push([digits, exact, misplaced].join(" "));
      return {digits, exact, misplaced};
    });
    lines.push("Current " + pending.padEnd(3,"_") + " Guesses left " + left);
    const result = guessed.includes(level.secret) ? "won" : !left ? "timeout" : "";
    return {lines, choices:[..."12345"].filter(d => !pending.includes(d)).join(""),
            result, rows, pending, left};
  },
  shell(level, moves) {
    let ball = level.start;
    const path = [ball];
    for (const pair of level.swaps) {
      if (pair.includes(ball)) ball = pair[1-pair.indexOf(ball)];
      path.push(ball);
    }
    return {lines:["Start " + level.start, "Swaps " + level.swaps.join(" ")],
            choices:"ABCD", result:moves ? (ball === moves ? "won" : "miss") : "",
            path:moves ? path : [], ball:moves ? ball : "", left:moves ? 0 : 1};
  },
  forge(level, moves) {
    let value = level.start, invalid = false;
    const path = [value];
    for (const move of moves) {
      const next = {A:value+5, B:value-3, C:value*2, D:value/2}[move];
      invalid = next < 1 || next > 99 || !Number.isInteger(next);
      if (!invalid) value = next;
      path.push(value);
      if (value === level.target) break;
    }
    const left = level.limit - moves.length;
    const lines = ["Value " + value + " Target " + level.target + " Moves left " + left];
    return {lines, choices:"ABCD", result:value === level.target ? "won" : !left ? "timeout" : "",
            value, path, left, invalid};
  }
};

function observe(game, stage, moves = "") {
  const spec = levels[game], level = spec.rounds[stage];
  let state = engines[game](level, "");
  for (let i = 0; i < moves.length; i++) {
    if (state.result || !state.choices.includes(moves[i])) throw Error("Unavailable action");
    state = engines[game](level, moves.slice(0, i+1));
  }
  if (state.result) state.choices = "";
  state.prompt = state.result ? "" :
    [spec.rule, ...state.lines, "Choose one of " + [...state.choices].join(" ")].join("\n");
  return state;
}

function checkReplay(run) {
  if (run.version !== "arcade-demo-1" || !Array.isArray(run.episodes)) throw Error("Unknown replay format");
  const required = new Set(Object.keys(levels).flatMap(g => levels[g].rounds.map((_, i) => g + "/" + i)));
  for (const {game, stage, moves, result} of run.episodes) {
    if (typeof game !== "string" || !Number.isInteger(stage) || !required.delete(game + "/" + stage) ||
        typeof moves !== "string" || moves.length > 32 || !result || observe(game, stage, moves).result !== result)
      throw Error("Invalid episode");
  }
  if (required.size) throw Error("Missing episodes");
  return run;
}
