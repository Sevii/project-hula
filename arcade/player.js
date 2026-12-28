"use strict";
const $ = id => document.getElementById(id);
const games = Object.keys(levels);
const titles = ["Warm-up","Twin A","Twin B"];
const descriptions = {
  crate: {
    skill:"Spatial planning",
    goal:"Push the orange crate onto the marked dock. You can’t pull it back. Walking into a wall costs a move.",
    keys:{N:"↑",E:"→",S:"↓",W:"←"},
    hint:"Use the arrow keys or tap a direction.",
    legend:() => [["You",mint],["Crate","#ef924c"],["Dock ×",gold]]
  },
  rail: {
    skill:"Timing & coordination",
    goal:"Get A and B to their matching stations. Each tick, hold one train, flip the exit, or let both go. Unheld trains advance one stop. Only one can occupy the junction.",
    keys:{A:"Hold A",B:"Hold B",F:"Flip exit",G:"Go"},
    hint:"A flip takes effect before the trains move.",
    legend:s => [["Exit " + s.exit,gold],[s.flips+" flip"+(s.flips===1?"":"s")+" left",mint]]
  },
  code: {
    skill:"Logical deduction",
    goal:"Find three different digits using 1–5. Exact means the right spot. Misplaced means the right digit in the wrong spot. The top two rows are clues.",
    keys:{"1":"1","2":"2","3":"3","4":"4","5":"5"},
    hint:"The third digit submits your guess.",
    legend:() => [["Correct spot",mint],["Wrong spot",gold]]
  },
  shell: {
    skill:"Tracking swaps",
    goal:"The letters mark fixed positions. Follow the numbered swaps in order, then pick the position hiding the ball.",
    keys:{A:"A",B:"B",C:"C",D:"D"},
    hint:"Each swap exchanges the contents of two positions.",
    legend:s => s.path.length ? s.path.join(" → ") : "One pick after the last swap"
  },
  forge: {
    skill:"Arithmetic planning",
    goal:"Reach the target using the four operations. Keep every result a whole number between 1 and 99. An invalid operation still costs a move.",
    keys:{A:"+5",B:"−3",C:"×2",D:"÷2"},
    hint:"You can repeat operations.",
    legend:s => "Start at "+s.path[0]+"  ·  Whole numbers only"
  }
};
const outcomes = {
  won:["Round solved",""],
  corner:["Crate stuck","Two walls block the crate in a corner. It can’t be pushed out."],
  collision:["Collision","Both trains occupied the junction on the same tick."],
  misroute:["Wrong station","A train left the junction through the wrong exit."],
  miss:["Wrong cup",""],
  timeout:["Out of moves",""]
};
let game="crate", stage=0, textMode=false, current, timer=null, frame=0, imported=null;
const sessions = {};
const key = () => game+"/"+stage;
function run() {return $("mode").value==="sample" ? shrew16 : $("mode").value==="custom" ? imported : null}
function episode() {return run()?.episodes.find(row => row.game === game && row.stage === stage)}
function stop() {clearInterval(timer); timer=null}
function choose(g,i) {
  stop();
  game=g; stage=i; frame=0;
  const main = descriptions[game];
  $("skill").textContent=main.skill;
  $("title").textContent=levels[game].name;
  $("goal").textContent=main.goal;
  for (const button of document.querySelectorAll("[data-game]"))
    button.setAttribute("aria-pressed", button.dataset.game === game);
  for (const button of $("rounds").children)
    button.setAttribute("aria-pressed", +button.dataset.stage === stage);
  $("keys").className=game;
  $("keys").replaceChildren();
  for (const [action,name] of Object.entries(main.keys)) {
    const button=document.createElement("button");
    button.dataset.move=action;
    if (game==="crate") {
      button.style.gridArea=action;
      button.setAttribute("aria-label",{N:"North",E:"East",S:"South",W:"West"}[action]);
    }
    if (game==="rail" || game==="forge") {
      const kbd = document.createElement("kbd");
      kbd.textContent = action;
      button.append(kbd);
    }
    button.append(name);
    button.onclick=() => act(action);
    $("keys").append(button);
  }
  render();
}

function render() {
  const replay=episode(), moves=replay ? replay.moves.slice(0,frame) : (sessions[key()] || "");
  const s=current=observe(game,stage,moves), level=levels[game].rounds[stage], main=descriptions[game];
  const done=Boolean(s.result);
  const unit=({rail:"tick",code:"guess",shell:"pick"})[game] || "move";
  const remaining=s.left+" "+unit+(s.left===1?"":unit==="guess"?"es":"s")+" left";
  $("budget").textContent=done ? (s.result==="won"?"Solved":"Round over") : remaining;
  $("board").setAttribute("aria-pressed",!textMode);
  $("text").setAttribute("aria-pressed",textMode);
  $("scene").hidden=textMode;
  $("prompt").hidden=!textMode;
  $("scene").innerHTML=draw[game]({...s,chosen:moves},level,moves);
  $("prompt").textContent=s.prompt || "Round over · "+outcomes[s.result][0];
  const legend=main.legend(s);
  if (textMode) $("legend").textContent=done ? "No further action" : "Text sent as the user message";
  else if (typeof legend==="string") $("legend").textContent=legend;
  else $("legend").innerHTML=legend.map(([title,color]) =>
    `<span class="legendItem"><span class="dot" style="background:${color}"></span>${title}</span>`).join("");
  $("log").textContent=game==="code" ? (moves.match(/.{1,3}/g)||[]).join("  ·  ") : [...moves].join(" ");
  $("logTitle").textContent=game==="code"?"Guesses":game==="shell"?"Pick":"Moves";
  $("keys").hidden=done || !!replay;
  for(const button of $("keys").children) button.disabled=!s.choices.includes(button.dataset.move);
  $("watch").hidden=!replay;
  $("hint").hidden=done || !!replay;
  $("hint").textContent=s.blocked?"Blocked. That move still counts.":s.invalid?"Invalid operation. The number stays the same.":main.hint;
  $("hint").classList.toggle("warn",!!(s.blocked || s.invalid));
  $("outcome").hidden=!done;
  if (done) {
    const [title,detail]=outcomes[s.result];
    $("result").textContent=title;
    $("detail").textContent=game==="code"?"The code was "+level.secret+".":game==="shell"?"The ball finished at "+s.ball+".":
      detail || (s.result==="won" ? "Solved in "+moves.length+" "+unit+(moves.length===1?"":"s")+"." : "The turn limit was reached.");
    $("next").textContent=stage===2 ? "Next game →" : "Next round →";
    $("again").hidden=!!replay;
    $("next").hidden=!!replay;
  }
  if (replay) {
    if (done) stop();
    $("play").textContent=timer?"Pause":done?"Replay again":frame?"Resume":"Play replay";
    $("step").disabled=done;
    $("scrub").max=replay.moves.length;
    $("scrub").value=frame;
    $("frame").textContent="Step "+frame+" of "+replay.moves.length+(done ? "" : "  ·  Next action "+replay.moves[frame]);
  }
  $("announce").textContent=levels[game].name+" "+titles[stage]+". "+(done ?
    $("result").textContent+" "+$("detail").textContent : s.lines.join(". "));
}
function act(action) {
  if (episode() || !current.choices.includes(action)) return;
  sessions[key()]=(sessions[key()] || "")+action;
  render();
}
function retry() {
  stop(); frame=0;
  if (!episode()) delete sessions[key()];
  render();
}
function togglePlay() {
  if (!episode()) return;
  if (timer) stop();
  else {
    if (current.result) frame=0;
    timer=setInterval(() => {frame++; render()},850);
  }
  render();
}

for (const g of games) {
  const button=document.createElement("button");
  button.dataset.game=g;
  const title = levels[g].name.replace("Codebreaker", "Code<wbr>breaker").replace("Switchyard","Switch<wbr>yard");
  button.setAttribute("aria-label",levels[g].name);
  button.innerHTML=icon(g)+"<span>"+title+"</span>";
  button.onclick=() => choose(g,g===game ? stage : 0);
  document.querySelector("nav").append(button);
}
for (const button of $("rounds").children) button.onclick=() => choose(game,+button.dataset.stage);
$("mode").onchange=() => choose(game,stage);
$("retry").onclick=$("again").onclick=retry;
$("next").onclick=() => stage===2 ? choose(games[(games.indexOf(game)+1)%games.length],0) : choose(game,stage+1);
$("board").onclick=() => {textMode=false;render()};
$("text").onclick=() => {textMode=true;render()};
$("play").onclick=togglePlay;
$("step").onclick=() => {stop();if (!current.result) frame++;render()};
$("scrub").oninput=() => {stop(); frame=Number($("scrub").value);render()};
$("import").onclick=() => $("file").click();
$("file").onchange=async () => {
  const file=$("file").files[0];
  if (!file) return;
  try {
    if (file.size>1000000) throw Error("File too large");
    imported=checkReplay(JSON.parse(await file.text()));
    let option=$("mode").querySelector('[value="custom"]');
    if (!option) {
      option=document.createElement("option");
      option.value="custom";
      $("mode").append(option);
    }
    option.textContent=file.name.replace(/\.json$/i,"");
    $("mode").value="custom";
    choose(game,stage);
  } catch {
    alert("Choose a complete arcade-demo-1 replay from python -m arcade --out.");
  }
  $("file").value="";
};
document.addEventListener("keydown",event => {
  if (event.ctrlKey || event.altKey || event.metaKey || event.target.matches("select, input")) return;
  if (event.key.toUpperCase()==="R") {retry();return}
  const direction=game==="crate" && {ArrowUp:"N",ArrowDown:"S",ArrowLeft:"W",ArrowRight:"E"}[event.key];
  const action=direction || event.key.toUpperCase();
  if (!episode() && action.length===1 && current.choices.includes(action)) {
    event.preventDefault();
    act(action);
  }
});
choose(game,stage);
