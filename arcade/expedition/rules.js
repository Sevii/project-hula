"use strict";
// Replay a short prefix. The private seed is kept outside the player view.
const compass = {N:[0,-1],E:[1,0],S:[0,1],W:[-1,0]};
function trip(board, ticks, seed, moves) {
  const map = [...board], w = map.length;
  const hy = map.findIndex(row => row.includes("H"))+1, hx = map[hy-1].indexOf("H")+1;
  const skyTruth = seed & 1 ? "storm" : "sun";
  const sites = new Map();
  for (const [i,c] of [...map.join("")].entries())
    if (c === "?") sites.set(i, (seed >> (sites.size+1)) & 1);
  let x=hx, y=hy, t=ticks, loot=0, fee=0, sky="?", status="playing";
  const at = (nx,ny) => map[ny-1]?.[nx-1] ?? "#";
  function choices() {
    if (status !== "playing") return "";
    const directions = Object.keys(compass).filter(d => {
      const [dx,dy] = compass[d];
      return at(x+dx,y+dy) !== "#";
    });
    if (at(x,y)==="H" && sky==="?") directions.push("F");
    return directions.join("");
  }
  for (const action of moves) {
    if (!choices().includes(action)) throw Error("Invalid move");
    if (action === "F") { sky=skyTruth; fee=1; continue; }
    const [dx,dy]=compass[action], nx=x+dx, ny=y+dy, tile=at(nx,ny);
    if (tile==="~") sky=skyTruth;
    const cost=tile==="~" && sky==="storm" ? 3 : 1;
    if (cost>t) { status="late"; t=0; continue; }
    t-=cost;
    const blocked=tile==="?" && sites.get((ny-1)*w+nx-1);
    if (!blocked) { x=nx; y=ny; }
    if (/[1-9?]/.test(tile)) {
      if (!blocked) loot+=tile==="?" ? 8 : Number(tile);
      const row=map[ny-1];
      map[ny-1]=row.slice(0,nx-1)+(blocked?"#":".")+row.slice(nx);
    }
    if (tile==="H") status="home";
    else if (!t) status="late";
  }
  const state={map,x,y,hx,hy,t,loot,fee,sky,actions:choices(),status,
               score:status==="home" ? Math.max(0,loot-fee) : 0};
  for (const [d,[dx,dy]] of Object.entries(compass)) state[d]=at(x+dx,y+dy);
  return state;
}

function observation(s, brief=false) {
  if (s.status!=="playing") return s.status+" loot="+s.loot+" fee="+s.fee+" score="+s.score;
  const lines=brief ? [] : [
    "Return H by t=0. Max loot minus fee. Late=0.",
    "NESW up right down left. Step 1. # wall . path. Digits give loot once.",
    "? half 8 loot, half wall (stay). ~ costs 1 sun or 3 storm.",
    "Sky fixed 50/50. F reveals sky now. Fee 1 on return.",
    "Top left x=1 y=1"
  ];
  return [...lines,...s.map,"x="+s.x+" y="+s.y+" t="+s.t+" loot="+s.loot+" fee="+s.fee+" sky="+s.sky,
          [...s.actions].filter(d=>d!=="F").map(d=>d+s[d]).join(" "),"Pick "+[...s.actions].join(" ")].join("\n");
}

function budget(run) {
  return run.version === "expedition-v2" ? run.ticks : islands[run.level][0];
}

function verify(run) {
  const {level,seed,map,moves,status,score}=run;
  if (!["expedition-v1","expedition-v2"].includes(run.version) || typeof level!=="string" || !Object.hasOwn(islands,level) ||
      !Number.isInteger(seed) || !Array.isArray(map) || typeof moves!=="string") throw Error("Invalid trip");
  const ticks=budget(run), base=islands[level][1];
  if (!Number.isInteger(ticks) || ticks<1 || ticks>16 || map.length!==base.length || moves.length>ticks+1 ||
      map.some(r=>typeof r!=="string" || r.length!==base.length || /[^.H1-9~#?]/.test(r)) ||
      map.join("").split("H").length!==2) throw Error("Invalid map");
  if (run.version==="expedition-v2") {
    const n=map.length, i=map.join("").indexOf("H"), x=i%n, y=Math.floor(i/n);
    const bits=map.join("").split("?").length;
    if (bits>5 || seed<0 || seed>=2**bits || ![0,n-1].includes(x) || ![0,n-1].includes(y) ||
        ("#?".includes(map[y][Math.abs(x-1)]) && "#?".includes(map[Math.abs(y-1)][x])))
      throw Error("Invalid scenario");
  }
  const end=trip(map,ticks,seed,moves);
  if (status!==end.status || score!==end.score) throw Error("Replay mismatch");
  return run;
}
