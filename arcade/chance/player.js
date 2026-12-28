"use strict";

const $ = (selector) => document.querySelector(selector);
let game = "orchard", tier = 0, twin = 0, world = 0;
let node, moves, previous;

function current() {
  const [row, ...links] = DECK.links[node];
  const [rule, summary, options, values] = DECK.states[row];
  return {rules: DECK.rules[rule], summary, choices: DECK.choices[options], values, links};
}

function start() {
  const entry = DECK.games[game];
  node = entry.roots[tier][twin][world];
  moves = "";
  previous = null;
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-pressed", b.dataset.game === game));
  document.querySelectorAll("#rounds button").forEach((b, i) => b.setAttribute("aria-pressed", i === twin));
  $("#skill").textContent = entry.skill;
  $("#title").textContent = entry.name;
  $("#picture").innerHTML = scene(game);
  $("#level").value = tier + 1;
  render();
}

function act(index) {
  const before = current();
  if (!before.choices[index]) return;
  moves += before.choices[index][0];
  previous = {before, index};
  node = before.links[index];
  render();
}

function review() {
  const area = $("#review");
  area.replaceChildren();
  if (!previous) {
    area.textContent = "Choose an action to see how its expected score compares.";
    return;
  }
  const {before: {choices, values}, index} = previous;
  const best = Math.max(...values);
  const bestLabel = choices[values.indexOf(best)][1];
  const verdict = document.createElement("strong");
  if (values[index] !== best) {
    verdict.className = "missed";
    verdict.textContent = choices[index][1] + " chosen. " + bestLabel + " had higher value.";
  } else {
    verdict.textContent = choices[index][1] + (choices.length === 1 ? " was the only option." : " was optimal.");
  }
  const scores = document.createElement("code");
  const format = x => Number(x.toFixed(4)).toString();
  scores.textContent = choices.map(([key], i) => key + " " + format(values[i])).join(" · ");
  const caption = document.createElement("small");
  caption.textContent = "Expected final scores before this move, assuming optimal play afterward.";
  area.append(verdict, scores, caption);
}

function render() {
  const {rules, summary, choices} = current();
  const done = !choices.length;
  const total = DECK.games[game].roots[tier][twin].length;
  $("#budget").textContent = `Deal ${world + 1}/${total} · ${done ? "Finished" : "Turn " + (moves.length + 1)}`;
  $("#status").textContent = summary;
  $("#status").classList.toggle("long", summary.split("\n").length > 5);
  $("#prompt").textContent = done ? summary :
    rules + "\n" + summary + "\nPick " + choices.map(option => option.join(" ")).join("  ");
  $("#goal").textContent = done ? previous.before.rules : rules;
  $("#log").textContent = moves || "—";
  $("#keys").replaceChildren();
  $("#outcome").hidden = !done;
  $("#keys").hidden = done;
  if (done) {
    $("#result").textContent = summary;
    $("#other").textContent = "Try Twin " + (twin ? "A" : "B") + " →";
  }
  choices.forEach(([key, label], i) => {
    const button = document.createElement("button");
    const kbd = document.createElement("kbd");
    kbd.textContent = key;
    button.append(kbd, label);
    button.onclick = () => act(i);
    $("#keys").append(button);
  });
  review();
}

for (const [id, {name}] of Object.entries(DECK.games)) {
  const button = document.createElement("button");
  button.dataset.game = id;
  button.innerHTML = badge(id) + "<span>" + name + "</span>";
  button.onclick = () => { game = id; start(); };
  $("nav").append(button);
}
$("#level").onchange = e => { tier = Number(e.target.value) - 1; start(); };
document.querySelectorAll("#rounds button").forEach((b, i) => {
  b.onclick = () => { twin = i; start(); };
});
$("#again").onclick = $("#retry").onclick = start;
$("#deal").onclick = () => {
  world = (world + 1) % DECK.games[game].roots[tier][twin].length;
  start();
};
$("#other").onclick = () => { twin = 1 - twin; start(); };
for (const id of ["board", "text"]) {
  $("#" + id).onclick = () => {
    $("#scene").hidden = id !== "board";
    $("#prompt").hidden = id !== "text";
    $("#text").setAttribute("aria-pressed", id === "text");
    $("#board").setAttribute("aria-pressed", id === "board");
  };
}
document.addEventListener("keydown", event => {
  if (event.altKey || event.metaKey || event.ctrlKey || event.repeat) return;
  const i = current().choices.findIndex(([key]) => key === event.key.toUpperCase());
  if (i >= 0) {
    event.preventDefault();
    act(i);
  }
});
start();
