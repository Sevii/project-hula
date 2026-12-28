"use strict";
const $ = id => document.getElementById(id);
let level="tiny", board, seed, moves="", display="board", replay=null, timer=null, current, imported;
const modes=["board","text","brief"];
const names={tiny:"Tiny",easy:"Easy",medium:"Medium",hard:"Hard",expert:"Expert"};
const actions={N:"North",E:"East",S:"South",W:"West",F:"Forecast"};
const buttons=[...document.querySelectorAll("[data-key]")];

function island(s) {
  const box=s.map.length*66+12;
  let content="";
  const base=`<rect x="1" y="3" width="62" height="62" rx="10" fill="#b68853"/>
    <rect x="1" y="0" width="62" height="60" rx="10" fill="#efd38b"/>
    <path d="M6 17v-5q0-7 7-7h9" fill="none" stroke="#fff0bc" stroke-width="3" stroke-linecap="round"/>
    <path d="M49 51h5m-9-4h3" fill="none" stroke="#c6a767" stroke-width="2"/>`;
  const water=`<rect x="1" y="2" width="62" height="61" rx="10" fill="#14799a"/>
    <path d="M10 22q5 6 11 0t11 0 11 0 11 0m-44 15q5 6 11 0t11 0 11 0 11 0" fill="none" stroke="#8ce8f4" stroke-width="4" stroke-linecap="round"/>`;
  const rock=`<path d="M5 50 9 29 22 15 44 12 57 29 60 51 45 57 19 57Z" fill="#617b88" stroke="#0c3146" stroke-width="3"/>
    <path d="M9 29 22 15 44 12 51 24 32 40 16 38Z" fill="#93a7ac"/>
    <path d="M32 40 51 24 59 48 46 55 31 55Z" fill="#4b6579"/>
    <path d="m18 26 8-7 11-2" stroke="#ccd3c6" stroke-width="3" fill="none" stroke-linecap="round"/>`;
  const camp=`<path d="M7 51 27 14h14l17 37Z" fill="#d05838" stroke="#583428" stroke-width="2.4" stroke-linejoin="round"/>
    <path d="M7 51 27 14l18 37Z" fill="#ff8851" stroke="#583428" stroke-width="2"/>
    <path d="M18 51 27 31l8 20Z" fill="#402d31"/><path d="M34 15V2" stroke="#573128" stroke-width="2.6"/>
    <path d="M35 2h15l-5 5 5 4H35Z" fill="#fc623e"/>`;
  const figure=`<ellipse cx="32" cy="53" rx="22" ry="6" fill="#102b4460"/>
    <g stroke="#0a283f" stroke-width="2.5" stroke-linejoin="round">
      <rect x="19" y="35" width="26" height="17" rx="6" fill="#4b78d7"/>
      <path d="M23 50v5m18-5v5" stroke-width="6"/>
      <rect x="12" y="14" width="40" height="28" rx="9" fill="#84f2da"/>
      <rect x="19" y="23" width="26" height="12" rx="5" fill="#102e45"/>
      <path d="M11 20 20 8h24l9 12Z" fill="#fc9151"/>
      <path d="M7 20h50" stroke-width="4" stroke-linecap="round"/>
    </g><path d="M26 26v6m12-6v6" stroke="white" stroke-width="3.5"/>`;
  for(let y=0;y<s.map.length;y++) for(let x=0;x<s.map.length;x++) {
    const tile=s.map[y][x], here=x+1===s.x && y+1===s.y;
    let art=tile==="#" ? rock : tile==="~" ? water : base;
    if (tile==="H" && !here) art+=camp;
    if (tile==="?") art+=`<path d="M5 24Q1 9 19 10 28-4 42 8 63 6 58 24 68 34 55 44 55 61 38 54 23 64 14 52 0 50 8 37 0 33 5 24Z" fill="#33825c" stroke="#175543" stroke-width="2.6"/>
      <text x="32" y="45" font-size="39" font-weight="800" text-anchor="middle" fill="#fff9dc">?</text>`;
    if (/[1-9]/.test(tile)) art+=`<rect x="10" y="9" width="44" height="43" rx="8" fill="#c67b35" stroke="#6e4027" stroke-width="2.6"/>
      <path d="M11 25h42" stroke="#6e4027" stroke-width="3"/><circle cx="32" cy="31" r="17" fill="#ffe478" stroke="#7c4b20" stroke-width="2"/>
      <text x="32" y="41" text-anchor="middle" font-size="28" font-weight="800" fill="#41241b">${tile}</text>`;
    if (here) art+=figure+(tile==="H"?`<circle cx="54" cy="51" r="10" fill="#a23825"/><text x="54" y="56" fill="white" text-anchor="middle" font-size="14" font-weight="800">H</text>`:"");
    content+=`<g transform="translate(${7+x*66} ${7+y*66})">${art}</g>`;
  }
  return `<svg role="img" aria-label="Island map. ${s.map.join(" / ")}. At column ${s.x}, row ${s.y}." viewBox="0 0 ${box} ${box}">${content}</svg>`;
}

function pause(){clearInterval(timer);timer=null}
function start(next,run=null) {
  pause();
  level=next; replay=run; moves="";
  board=run ? run.map : islands[level][1];
  const worlds = 2 ** board.join("").split("?").length;
  seed=run ? run.seed : Math.floor(Math.random()*worlds);
  if (!run) $("player").value="you";
  for (const b of document.querySelectorAll("[data-level]"))
    b.setAttribute("aria-pressed",b.dataset.level===level);
  render();
}

function render(){
  const ticks=replay ? budget(replay) : islands[level][0];
  const s=current=trip(board,ticks,seed,moves), done=s.status!=="playing";
  $("scene").hidden=display!=="board";
  $("prompt").hidden=display==="board";
  $("prompt").textContent=observation(s,display==="brief");
  $("scene").innerHTML=island(s);
  for (const mode of modes) $(mode).setAttribute("aria-pressed",display===mode);
  $("budget").textContent=s.t+(s.t===1?" tick":" ticks")+" left";
  $("legend").textContent=display==="board" ? "H camp  ·  # rock  ·  ~ ford  ·  ? unexplored" : "Column x  ·  Row y  ·  Ticks t";
  $("mode").textContent=names[level]+"  /  "+(replay ? "Replay" : "Expedition");
  $("title").textContent=done ? (s.status==="home"?"Home · "+s.score+" points":"Too late · 0 points") : "Bring supplies home";
  $("loot").textContent=s.loot;
  $("fee").textContent=s.fee;
  $("sky").textContent=s.sky==="?"?"Unknown":s.sky;
  $("controls").hidden=done || !!replay;
  for(const b of buttons) b.disabled=!s.actions.includes(b.dataset.key);
  $("buy").hidden=!s.actions.includes("F");
  $("watch").hidden=!replay;
  $("log").textContent=[...moves].join(" ");
  let message="Fords cost 1 tick in sun or 3 in a storm. Both are equally likely. Each ? hides 8 supplies or a rock with equal odds.";
  if (s.sky!=="?") message=s.sky==="sun"?"Clear skies. Fords take 1 tick.":"Storm. Fords take 3 ticks.";
  if (moves.length && !done) {
    const last=trip(board,ticks,seed,moves.slice(0,-1));
    const action=moves.at(-1);
    if (last[action]==="?") message=(last.loot===s.loot?"Rock found. Lost 1 tick. ":"Found 8 supplies. ")+message;
  }
  if (done) message=s.status==="home"?"Banked "+s.loot+" supplies minus "+s.fee+" in fees.":"You needed to reach camp by the final tick.";
  $("info").textContent=message;
  if (replay) {
    const end=moves.length===replay.moves.length;
    if (end) pause();
    $("step").disabled=end;
    $("play").disabled=!replay.moves.length;
    $("play").textContent=timer?"Pause":end?"Play again":moves?"Resume":"Play replay";
    $("scrub").max=replay.moves.length;
    $("scrub").value=moves.length;
    $("frame").textContent="Step "+moves.length+" of "+replay.moves.length+(end?"":" · Next "+actions[replay.moves[moves.length]]);
  }
  $("announce").textContent=observation(s,true);
}

function act(d){
  if (replay || d.length!==1 || !current.actions.includes(d)) return;
  moves+=d;render();
}
for (const [id,[ticks,rows]] of Object.entries(islands)){
  const button=document.createElement("button");
  button.dataset.level=id;
  button.innerHTML=names[id]+`<small>${rows.length}×${rows.length}</small>`;
  button.onclick=()=>start(id);
  document.querySelector("nav").append(button);
}
for (const b of buttons){
  if(b.dataset.key!=="F") b.style.gridArea=b.dataset.key;
  b.onclick=()=>act(b.dataset.key);
}
for (const mode of modes) $(mode).onclick=()=>{display=mode;render()};
$("retry").onclick=()=>{pause();moves="";render()};
$("new").onclick=()=>start(level);
$("player").onchange=()=>{
  const id=$("player").value;
  if(id==="you") return start(level);
  const run=id==="imported"?imported:verify(recordings[id]);
  start(run.level,run);
};
function advance(){
  if (!replay || moves.length>=replay.moves.length) return;
  moves+=replay.moves[moves.length];
  render();
}
$("play").onclick=()=>{
  if(timer) pause();
  else {
    if(moves.length===replay.moves.length) moves="";
    timer=setInterval(advance,850);
  }
  render();
};
$("step").onclick=()=>{pause();advance()};
$("scrub").oninput=()=>{pause();moves=replay.moves.slice(0,+$("scrub").value);render()};
$("load").onclick=()=>$("file").click();
$("file").onchange=async ()=>{
  const file=$("file").files[0];
  if(!file) return;
  try{
    if(file.size>65536) throw Error("Too large");
    imported=verify(JSON.parse(await file.text()));
    let option=$("player").querySelector('[value="imported"]');
    if(!option){option=new Option("Imported","imported");$("player").add(option)}
    option.textContent=file.name;
    $("player").value="imported";
    start(imported.level,imported);
  }catch{
    alert("Select an Expedition replay saved with --out.");
  }
  $("file").value="";
};
document.addEventListener("keydown",e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches("select,input")||replay) return;
  const d={ArrowUp:"N",ArrowRight:"E",ArrowDown:"S",ArrowLeft:"W"}[e.key]||e.key.toUpperCase();
  if(d.length===1 && current.actions.includes(d)){e.preventDefault();act(d)}
});
start("tiny");
