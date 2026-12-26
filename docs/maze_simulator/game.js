"use strict";
const $ = id => document.getElementById(id);
const pad = [...document.querySelectorAll(".dpad button")];
const dialog = $("modal");
const screen = $("board").getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const titles = [
  "First Steps","Mossy Bend","Little Lantern","Amber Turn",
  "Echo Fork","Twin Tunnels","Lunar Crossing","Glimmer Cave",
  "Quiet Passage","Quartz Corner","Briar Bend","Twilight Way",
  "Crystal Hollow","Hidden Hollow","Deep Grotto","Ember Cavern",
  "Sunken Ruins","The Long Way","Moonstone Mine","Last Light"
];
let completed = {}, soundOn = false;
try {
  completed = JSON.parse(localStorage.getItem("burrow.v1.solved") || "{}") || {};
  soundOn = localStorage.getItem("burrow.v1.sound") === "1";
} catch { /* Storage is optional when opened as a local file. */ }
function save() {
  try {
    localStorage.setItem("burrow.v1.solved", JSON.stringify(completed));
    localStorage.setItem("burrow.v1.sound", soundOn ? "1" : "0");
  } catch { /* The game can still be played for this session. */ }
}
let audio;
function beep(kind) {
  if (!soundOn || !window.AudioContext) return;
  audio ||= new AudioContext();
  if(audio.state==="suspended") audio.resume().catch(()=>{});
  const osc = audio.createOscillator(), vol = audio.createGain();
  const start = audio.currentTime;
  const [a,b,duration] = {
    step:[420,300,.055],wall:[130,55,.13],win:[380,1100,.32],end:[270,85,.34]
  }[kind];
  osc.type="triangle";
  osc.frequency.setValueAtTime(a,start);
  osc.frequency.exponentialRampToValueAtTime(b,start+duration);
  vol.gain.setValueAtTime(.08,start);
  vol.gain.exponentialRampToValueAtTime(.001,start+duration);
  osc.connect(vol); vol.connect(audio.destination);
  osc.start(); osc.stop(start+duration);
}
function icon(button,id) { $(button).querySelector("use").setAttribute("href","#"+id); }
function soundToggle() {
  icon("audio",soundOn?"sound":"quiet");
  $("audio").setAttribute("aria-pressed",String(soundOn));
}
$("audio").onclick=()=>{ soundOn=!soundOn; soundToggle(); save(); beep("step"); };

let level, definition, run, revealed, assisted, solution, motion, toastTimeout;
function pack() { return level<0 ? "free" : level<20 ? "tiny" : "fuel"; }
const digits = n => String(n).padStart(2,"0");
function load(index, custom) {
  level=index;
  definition=custom || boards[level];
  run=new Run(definition);
  motion=null;
  revealed=assisted=solution=false;
  const fuel=pack()==="fuel";
  $("number").textContent = level<0 ? "Free play" :
    fuel ? "Loop Fuel " + digits(level-19) + " / 24" : "Maze " + digits(level+1) + " / 20";
  $("title").textContent = level<0 ? "Wild Cavern" : fuel ?
    "Junction " + (Math.floor((level-20)/2)+1) + (level%2?"B":"A") : titles[level];
  $("size").textContent=run.n+" × "+run.n;
  $("toast").hidden=true;
  pad.forEach(b=>b.classList.remove("pressed","denied"));
  if(dialog.open) dialog.close();
  refresh();
}
function next() {
  if (level<0) load(-1,randomBoard(run.n));
  else if (level===19 || level===43) openPicker();
  else load(level+1);
}
function restart() { load(level,definition); }
$("restart").onclick=restart;
$("reveal").onclick=()=>{
  if(run.stop) solution=!solution;
  else {
    revealed=!revealed;
    if(revealed) assisted=true;
  }
  refresh();
};

function draw(time) {
  let offset=[0,0];
  if(motion && !reduced.matches) {
    const progress=Math.max(0,Math.min(1,(time-motion.start)/135));
    const [x,y]=Art.point(run,motion.from), [u,v]=Art.point(run,run.pos);
    offset=[Math.round((x-u)*(1-progress)**2),Math.round((y-v)*(1-progress)**2-3*Math.sin(Math.PI*progress))];
    if(progress>=1)motion=null;
  }
  Art.paint(screen,run,reduced.matches?0:time,offset);
}
let lastDraw=0;
function animate(t) {
  if(!reduced.matches && (motion || t-lastDraw>65)) { draw(t); lastDraw=t; }
  requestAnimationFrame(animate);
}

function act(d) {
  if(dialog.open || run.stop) return;
  const turn=run.move(d);
  if(!turn)return;
  const key=pad.find(b=>Number(b.dataset.d)===d);
  key.classList.add(turn.hit?"denied":"pressed");
  setTimeout(()=>key.classList.remove("pressed","denied"),165);
  clearTimeout(toastTimeout);
  $("toast").hidden=true;
  if(turn.hit) {
    $("stage").classList.remove("flash");
    void $("stage").offsetWidth;
    $("stage").classList.add("flash");
    $("toast").textContent="Wall hit · "+run.visits[run.pos]+" of 4 visits";
    $("toast").hidden=!!run.stop;
    toastTimeout=setTimeout(()=>$("toast").hidden=true,1150);
  }
  if(!turn.hit && !reduced.matches) motion={from:turn.from,start:performance.now()};
  if(run.stop) {
    if(run.stop==="goal" && level>=0 && !assisted) {
      const moves=run.log.length-run.prefix.length;
      completed[level]=Math.min(completed[level] || Infinity,moves);
      save();
    }
    finish();
  }
  refresh(turn);
  beep(run.stop==="goal"?"win":run.stop?"end":turn.hit?"wall":"step");
}

function finish() {
  const win=run.stop==="goal", moves=run.log.length-run.prefix.length, best=run.solution().length-1;
  $("outcome").textContent=win?(assisted?"Map assisted":"Goal reached"):"Round over";
  $("result").textContent=win?(best===moves?"Perfect route!":"You made it!") :
    run.stop==="loop"?"Caught in a loop":"Out of moves";
  $("detail").textContent=win ?
    moves+" moves · "+best+" optimal · "+Math.round(100*best/moves)+"% efficiency" :
    (run.stop==="loop"?"You visited "+run.coord(run.pos)+" four times. ":"")+
    "The shortest route takes "+best+" moves.";
  $("detail").textContent+=run.prefix?" Counted from the junction.":"";
  const nextLabel=level<0?"New maze":level===19||level===43?"Choose a maze":"Next maze";
  $("advance").textContent=win?nextLabel:"Try again";
  $("alternate").textContent=win?"Play again":nextLabel;
  $("advance").onclick=win?next:restart;
  $("alternate").onclick=win?restart:next;
}

function refresh(turn) {
  const stop=Boolean(run.stop), visits=run.visits[run.pos];
  $("controls").hidden=stop;
  $("finish").hidden=!stop;
  $("count").textContent=$("log-count").textContent=run.log.length;
  $("cap").textContent=" / "+run.budget;
  $("count").classList.toggle("danger",run.budget-run.log.length<3);
  $("hits").textContent=run.hits;
  $("visits").textContent=visits;
  $("visits").classList.toggle("danger",visits>=3);
  $("you").textContent=run.coord(run.pos);
  $("goal").textContent=run.coord(run.goal);
  $("hint").textContent=assisted?"Map assisted":run.prefix && run.log.length===run.prefix.length ?
    "Check the move log. Which branch is new?" :visits===3?"One more visit here ends the run.":"";
  const toggle=stop?solution:revealed;
  $("reveal").querySelector("span").textContent=stop?(solution?"Hide route":"Best route"):(revealed?"Hide map":"Reveal map");
  icon("reveal",toggle?"hide":"eye");
  $("reveal").setAttribute("aria-pressed",String(toggle));
  const distances=[];
  for(const key of pad) {
    const d=Number(key.dataset.d), left=run.view[d];
    const label=left ? left+(left===1?" cell":" cells") : "Wall";
    key.querySelector("span").textContent=label;
    key.classList.toggle("open",Boolean(left));
    key.setAttribute("aria-label",bearings[d]+", "+label);
    distances.push(bearings[d]+" "+label);
  }
  const status="You are at "+run.coord(run.pos)+". Goal "+run.coord(run.goal)+". "+
    (stop?$("result").textContent:distances.join(", ")+". Visits "+visits+" of 4.");
  $("board").setAttribute("aria-label",status);
  $("announce").textContent=(turn?.hit?"Wall hit. ":"")+status;
  Art.terrain(run,stop||revealed,solution);
  draw(performance.now());
}

function modal(page,title) {
  for(const id of ["instructions","choose","log"]) $(id).hidden=id!==page;
  $("modal-title").textContent=title;
  dialog.showModal();
  dialog.scrollTop=0;
}
function showLog() {
  const line=(i,pos,view,label,cls)=>"<tr class='"+cls+"'><td>"+i+"</td><td>"+run.coord(pos)+
    "</td>"+view.map(n=>"<td>"+n+"</td>").join("")+"<td>"+label+"</td></tr>";
  $("rows").innerHTML=line("Now",run.pos,run.view,"–","now") + run.log.map((t,i)=>
    line(i+1,t.from,t.view,compass[t.d]+(t.hit?" ×":""),t.hit?"danger":i<run.prefix.length?"old":"")
  ).reverse().join("");
  $("log-status").textContent="Open cells before each move, newest first. × marks a wall hit."+
    (run.prefix.length?" The first "+run.prefix.length+" moves came with this challenge.":"");
  modal("log","Move log");
}
function collection(name) {
  document.querySelectorAll("[data-pack]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.pack===name)));
  const host=$("levels");
  host.replaceChildren();
  const text=document.createElement("p");
  host.append(text);
  if(name==="free") {
    text.textContent="Choose a size to generate a new maze. The same move and visit limits apply.";
    const choices=document.createElement("div");
    choices.className="choices";
    for(const n of [5,7,9,12]) {
      const b=document.createElement("button");
      b.textContent=n+" × "+n;
      b.onclick=()=>load(-1,randomBoard(n));
      choices.append(b);
    }
    host.append(choices);
    return;
  }
  const isFuel=name==="fuel";
  const first=isFuel?20:0, count=isFuel?24:20;
  const cleared=boards.slice(first,first+count).filter((_,i)=>completed[first+i]).length;
  text.textContent=(isFuel?"Pick a pair. You take over at a junction after a different side trip in A and B. ":"Play the same 20 mazes as the models. ")+cleared+" of "+count+" cleared without revealing the map.";
  let n=0,group;
  for(let i=0;i<count;i++) {
    const index=first+i, cells=Math.sqrt(boards[index][0].length);
    if(cells!==n) {
      n=cells;
      const header=document.createElement("h3");
      header.textContent=n+" × "+n+"  ·  "+(isFuel? (boards[index][3].length-4)+" shared moves" :
        n===2?"First turns":n===3?"Forks":"Detours");
      group=document.createElement("div");
      group.className="choices";
      host.append(header,group);
    }
    const button=document.createElement("button");
    button.textContent=isFuel?(Math.floor(i/2)+1)+(i%2?"B":"A"):digits(i+1);
    if(index===level) button.setAttribute("aria-current","true");
    button.title=isFuel?"Junction "+button.textContent:titles[index];
    if(completed[index]) {
      const check=document.createElement("small");
      check.textContent="✓";
      button.append(check);
      button.title+=" · best "+completed[index]+" moves";
    }
    button.onclick=()=>load(index);
    group.append(button);
  }
}
function openPicker() { collection(pack()); modal("choose","Choose a maze"); }
$("picker").onclick=openPicker;
$("guide").onclick=()=>modal("instructions","How to play");
$("history").onclick=showLog;
$("got-it").onclick=$("close-modal").onclick=()=>dialog.close();
dialog.onclick=e=>{
  const rect=dialog.getBoundingClientRect();
  if(e.target===dialog && (e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom))dialog.close();
};
document.querySelectorAll("[data-pack]").forEach(b=>b.onclick=()=>collection(b.dataset.pack));
pad.forEach(b=>b.onclick=()=>act(Number(b.dataset.d)));
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||dialog.open)return;
  const key=e.key.toLowerCase();
  const d=["arrowup","arrowright","arrowdown","arrowleft"].indexOf(key);
  const dir=d===-1 ? ["w","d","s","a"].indexOf(key):d;
  if(dir>=0) {
    e.preventDefault();
    if(!e.repeat)act(dir);
  } else if(!e.repeat) {
    if(key==="r") restart();
    if(key==="m") $("reveal").click();
    if(key==="l") showLog();
  }
});
// A tap on any aligned tile takes a single step, just like the keys.
$("board").onclick=e=>{
  const rect=$("board").getBoundingClientRect();
  const toCell=value=>Math.floor((value*320-24)*run.n/272);
  const x=toCell((e.clientX-rect.left)/rect.width), y=toCell((e.clientY-rect.top)/rect.height);
  if(x<0||y<0||x>=run.n||y>=run.n)return;
  const [u,v]=run.xy(run.pos);
  if(x===u && y!==v)act(y<v?0:2);
  else if(y===v && x!==u)act(x<u?3:1);
};
Art.brand();
Art.backdrop();
window.addEventListener("resize",Art.backdrop);
soundToggle();
load(12);
requestAnimationFrame(animate);
