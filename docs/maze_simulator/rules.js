// Rules for the browser version of shared.evaluation.maze. Each action is one cell.
const compass = "NESW";
const bearings = ["North", "East", "South", "West"];

class Run {
  constructor([tiles, start, goal, prefix]) {
    this.n = Math.sqrt(tiles.length);
    this.delta = [-this.n, 1, this.n, -1];
    this.tiles = Array.from(tiles, c => parseInt(c, 16));
    this.start = this.pos = start;
    this.goal = goal;
    this.budget = 2 * tiles.length;
    this.prefix = prefix;
    this.log = [];
    this.visits = new Uint8Array(tiles.length);
    this.visits[start] = 1;
    this.hits = this.revisits = 0;
    this.stop = "";
    this.visible = new Set();
    this.observe();
    for (const d of prefix) this.move(compass.indexOf(d));
  }

  xy(p) { return [p % this.n, Math.floor(p / this.n)]; }
  coord(p) { return "(" + this.xy(p).join(", ") + ")"; }

  observe() {
    // Sight reveals a straight passage, never the side exits of an unvisited cell.
    this.visible.add(this.pos);
    this.view = this.delta.map((step, d) => {
      let p = this.pos, distance = 0;
      while (this.tiles[p] & (1 << d)) {
        p += step;
        this.visible.add(p);
        distance++;
      }
      return distance;
    });
  }

  move(d) {
    if (this.stop || !Number.isInteger(d) || d < 0 || d > 3) return;
    const from = this.pos;
    const hit = !this.view[d];
    if (hit) this.hits++;
    else {
      this.pos += this.delta[d];
      if (this.visits[this.pos]) this.revisits++;
    }
    const turn = { from, to: this.pos, view: this.view, d, hit };
    this.log.push(turn);
    this.visits[this.pos]++;
    this.observe();
    if (this.pos === this.goal) this.stop = "goal";
    else if (this.visits[this.pos] >= 4) this.stop = "loop";
    else if (this.log.length >= this.budget) this.stop = "budget";
    return turn;
  }

  // Find the shortest route from the playable starting position for the debrief.
  solution() {
    const origin = this.log[this.prefix.length]?.from ?? this.pos;
    const parent = new Map([[origin, null]]);
    const queue = [origin];
    for (const p of queue) {
      if (p === this.goal) break;
      this.delta.forEach((step, d) => {
        const next = p + step;
        if ((this.tiles[p] & (1 << d)) && !parent.has(next)) {
          parent.set(next, p);
          queue.push(next);
        }
      });
    }
    const path = [];
    for (let p = this.goal; p != null; p = parent.get(p)) path.push(p);
    return path.reverse();
  }
}

// Free play uses new depth-first spanning trees, independent of the frozen levels.
function randomBoard(n, random = Math.random) {
  const cells = new Uint8Array(n * n);
  const stack = [0], delta = [-n, 1, n, -1];
  while (stack.length) {
    const p = stack.at(-1);
    const open = [p >= n, p % n < n - 1, p < cells.length - n, p % n > 0];
    const options = [0, 1, 2, 3].filter(d => open[d] && !cells[p + delta[d]]);
    if (!options.length) {
      stack.pop();
      continue;
    }
    const d = options[Math.floor(random() * options.length)], next = p + delta[d];
    cells[p] |= 1 << d;
    cells[next] |= 1 << ((d + 2) % 4);
    stack.push(next);
  }
  return [Array.from(cells, x => x.toString(16)).join(""), 0, n * n - 1, ""];
}
