"use strict";
const ink = "#101c31", mint = "#79f2cf", gold = "#ffca65", white = "#f2f7ff", dull = "#bccde5";
const svg = (w,h,content,label) => `<svg role="img" aria-label="${label}" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${content}</svg>`;
const label = (x,y,t,size=18,fill=white,weight=600) =>
  `<text x="${x}" y="${y}" font-family="ui-monospace,monospace" font-weight="${weight}" font-size="${size}" text-anchor="middle" fill="${fill}">${t}</text>`;
const group = (x,y,content) => `<g transform="translate(${x} ${y})">${content}</g>`;

function icon(game) {
  const symbols = {
    crate:`<rect x="4" y="4" width="24" height="24" rx="3" fill="#ef914d"/><path d="M8 8h16v16H8z" fill="#ffd178"/><path d="m8 8 16 16M8 24 24 8"/>`,
    rail:`<path d="m9 23-4 6m18-6 4 6M8 27h16"/><rect x="5" y="3" width="22" height="21" rx="5" fill="${mint}"/><rect x="9" y="7" width="14" height="7" rx="1" fill="white"/><path d="M16 7v7m-6 5h2m8 0h2"/>`,
    code:`<path d="M9 15V9a7 7 0 0 1 14 0v7" stroke="#93a6cc" stroke-width="5"/><rect x="4" y="12" width="24" height="17" rx="4" fill="#ffacba"/><circle cx="16" cy="19" r="2.4" fill="${ink}"/><path d="M16 20v4"/>`,
    shell:`<path d="M5 21 9 5Q16 1 23 5l4 16" fill="#beadff"/><rect x="3" y="19" width="26" height="5" rx="2" fill="#e5dfff"/><circle cx="21" cy="24" r="5" fill="${gold}"/>`,
    forge:`<rect x="5" y="2" width="22" height="28" rx="4" fill="${gold}"/><rect x="9" y="6" width="14" height="7" rx="1" fill="#fffae8"/><path d="M10 19h5m-2.5-2.5v5M19 19h3m-12 6h5m4 0h3"/>`
  };
  return `<svg class="badge" aria-hidden="true" viewBox="0 0 32 32" fill="none" stroke="${ink}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">${symbols[game]}</svg>`;
}

function warehouse(s) {
  const wall = `<rect y="2" width="54" height="52" rx="6" fill="#37496b"/>
    <rect y="-3" width="54" height="49" rx="6" fill="#7387aa"/>
    <path d="M6 0h42" stroke="#a2b5cd" stroke-width="3" stroke-linecap="round"/>
    <rect x="6" y="5" width="42" height="34" rx="3" fill="#637799"/>
    <path d="M10 35 44 9M22 35 44 18" stroke="#6e82a4" stroke-width="5"/>`;
  const tile = `<rect x="1" y="1" width="52" height="52" rx="5" fill="#324561"/>
    <path d="M7 7h3M44 47h3" stroke="#526788" stroke-width="2"/>`;
  const dock = `<rect x="4" y="4" width="46" height="46" rx="6" fill="#574a46" stroke="${gold}" stroke-width="3" stroke-dasharray="7 4"/>
    <path d="m17 17 20 20m0-20L17 37" stroke="${gold}" stroke-width="5" stroke-linecap="round"/>`;
  const bot = `<ellipse cx="27" cy="44" rx="23" ry="8" fill="#18253d"/>
    <g stroke="${ink}" stroke-width="2.4"><rect x="11" y="32" width="12" height="15" rx="4" fill="#53b9ae"/>
    <rect x="31" y="32" width="12" height="15" rx="4" fill="#53b9ae"/>
    <path d="M27 6v9"/><circle cx="27" cy="5" r="4" fill="${gold}"/>
    <rect x="5" y="10" width="44" height="30" rx="10" fill="${mint}"/>
    <rect x="12" y="18" width="30" height="14" rx="6" fill="${ink}"/></g>
    <path d="M20 22v6m14-6v6" stroke="white" stroke-width="4" stroke-linecap="round"/>`;
  const box = `<rect x="3" y="2" width="48" height="49" rx="5" fill="#b85c37" stroke="${ink}" stroke-width="2"/>
    <rect x="3" y="-2" width="48" height="45" rx="5" fill="${gold}" stroke="#a34c2b" stroke-width="2"/>
    <rect x="10" y="5" width="34" height="31" rx="1" fill="#e58040"/>
    <path d="m10 5 34 31m0-31L10 36" stroke="#ffda82" stroke-width="6"/>
    <path d="M6 2h42" stroke="#ffeaaf" stroke-width="2"/>`;
  const cells = s.cells.map((c,i) => group(5+(i%s.width)*56,9+Math.floor(i/s.width)*56,
    c === "#" ? wall : tile + (i === s.goal ? dock : "") + (i === s.box ? box : "") + (i === s.player ? bot : ""))).join("");
  return svg(400,407,cells,"Warehouse. " + s.lines.slice(0,-1).join(" / "));
}

function railway(s) {
  let rails = "";
  for (const dir of [-1,1]) {
    for (const side of [-1,1]) {
      const track = `M240 148 L${240+side*110} ${148+dir*84}h${side*83}`;
      const lit = side === 1 && s.exit === (dir === -1 ? "A" : "B");
      rails += `<path d="${track}" stroke="#6c6671" stroke-width="29" stroke-dasharray="6 10"/>
      <path d="${track}" stroke="${lit ? gold : '#94a6c4'}" stroke-width="17"/>
      <path d="${track}" stroke="#253450" stroke-width="10"/>`;
    }
  }
  const train = (x,y,id) => group(x,y,`<g stroke="${ink}" stroke-width="3">
    <rect x="-38" y="-18" width="77" height="39" rx="10" fill="${id==='A'?mint:gold}"/>
    <path d="M-31-18v-19h38l10 19" fill="${id==='A'?mint:gold}"/>
    <path d="M-18-32h20l6 12h-26z" fill="#30415d"/><path d="M-34-37h42" stroke="#f3f7ff" stroke-width="5" stroke-linecap="round"/>
    <rect x="22" y="-28" width="10" height="10" fill="#e0eaff"/>
    <circle cx="-22" cy="21" r="9" fill="#98acc3"/><circle cx="21" cy="21" r="9" fill="#98acc3"/></g>${label(0,11,id,27,ink,800)}`);
  const station = (y,id) => group(424,y,`<rect x="-36" y="-38" width="72" height="76" rx="13" fill="${ink}" stroke="${id==='A'?mint:gold}" stroke-width="3" stroke-dasharray="7 4"/>${label(0,11,id,34,id==='A'?mint:gold)}`);
  let parts = `<g stroke-linejoin="round" fill="none">${rails}</g>` + station(64,"A") + station(232,"B");
  parts += `<circle cx="240" cy="148" r="28" fill="#355073" stroke="#afc1df" stroke-width="3"/>`;
  parts += label(240,42,"Exit " + s.exit,23,gold);
  parts += group(297,s.exit==="A"?105:191,`<g transform="rotate(${s.exit==="A"?-37:37})"><path d="M-14 -12 9 0 -14 12" fill="none" stroke="${gold}" stroke-width="8" stroke-linecap="round"/></g>`);
  if (s.result === "collision") {
    parts += group(240,148,`<circle r="34" fill="#ff9886"/>${label(0,13,"×",44,ink)}`);
  } else {
    s.pos.forEach((p,i) => {
      const line = s.wrong === i ? 1-i : i;
      const overlap = s.wrong === i && s.pos[line] === 2;
      parts += train(overlap ? 340 : [61,240,424][p],p===1 ? 148 : [64,232][line],"AB"[i]);
    });
  }
  return svg(480,299,parts,s.lines.join(". "));
}

function ledger(s, level) {
  let parts = label(106,27,"Guess",19,dull)+label(250,27,"Exact",19,mint)+label(382,27,"Misplaced",19,gold);
  const count = level.limit + level.clues.length;
  for (let i=0; i<count; i++) {
    const row = s.rows[i], current = i === s.rows.length && !s.result, y = 73+i*69;
    const digits = row ? row.digits : current ? s.pending : "";
    let part = "";
    for (let j=0; j<3; j++) {
      const x = 51+55*j;
      part += `<rect x="${x-23}" y="-25" width="46" height="50" rx="9" fill="${row?'#35496a':'#101e35'}" stroke="${current && s.pending.length === j ? mint : '#556b8d'}" stroke-width="2"/>`;
      part += label(x,10,digits[j] || "·",29, digits[j] ? white : dull);
    }
    part += label(250,10,row ? row.exact : "–",28,row ? mint : dull) + label(382,10,row ? row.misplaced : "–",28,row ? gold : dull);
    if (i === level.clues.length-1) part += `<path d="M23 34h417" stroke="#7385a1" stroke-dasharray="6 5" stroke-width="2"/>`;
    parts += group(0,y,part);
  }
  return svg(462,49+count*69,parts,s.lines.join(". "));
}

function shells(s,level) {
  let parts = label(230,28,"Ball starts at " + level.start,22,mint);
  const n = level.swaps.length, cols = Math.min(n,4);
  level.swaps.forEach(([a,b],i) => {
    const x = 230 + (i%cols-(cols-1)/2)*107, y=70+Math.floor(i/cols)*48;
    const content = `<rect x="-49" y="-20" width="98" height="40" rx="9" fill="#324663"/>`+
      label(-35,6,i+1,15,dull)+label(10,7,a+"↔"+b,21,white);
    parts += group(x,y,content);
  });
  for (const [i,id] of [..."ABCD"].entries()) {
    const lifted = s.ball === id || s.result === "miss" && s.ball !== id && s.chosen === id;
    let art = `<ellipse cx="0" cy="0" rx="47" ry="11" fill="#0c192e"/>`;
    if (s.ball === id) art += `<circle cy="-13" r="15" fill="${gold}"/><circle cx="-4" cy="-19" r="5" fill="#fff3ba"/>`;
    art += group(0,lifted ? -45 : -3,`<path d="M-43-6 -31-75Q-30-87 0-87T31-75L43-6Z" fill="#9f96ff" stroke="#0e1831" stroke-width="3"/>
      <path d="M14-83 25-6H40L29-76Z" fill="#7869d7"/><path d="M-19-68 -25-26" stroke="#d8d4ff" stroke-width="7" stroke-linecap="round"/>
      <ellipse cy="-78" rx="30" ry="8" fill="#c0bbff"/><rect x="-46" y="-14" width="92" height="17" rx="8" fill="#ccc6ff" stroke="#18253d" stroke-width="3"/>`);
    parts += group(65+i*110,286,art+label(0,36,id,25,s.ball===id ? gold : white));
  }
  return svg(460,334,parts,s.lines.join(". ")+(s.ball ? ". Ball under "+s.ball : ""));
}

function furnace(s,level,moves) {
  const display = (x,name,number,color) => group(x,100,
    `<rect x="-89" y="-75" width="178" height="150" rx="18" fill="#0e1b31" stroke="${color}" stroke-width="3"/>`+
    label(0,-35,name,20,color)+label(0,45,number,72,white,800));
  let parts = display(106,"Current",s.value,mint)+display(358,"Target",level.target,gold);
  parts += `<path d="M213 100h38m-14-14 14 14-14 14" stroke="${dull}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;
  const ops={A:"+5",B:"−3",C:"×2",D:"÷2"};
  for (let i=0; i<=level.limit; i++) {
    const x=232+(i-level.limit/2)*100, active=i===s.path.length-1;
    if (i>0) {
      parts += `<path d="M${x-71} 253h42" stroke="#7d92b1" stroke-width="3"/>`;
      parts += label(x-50,237,ops[moves[i-1]] || "",20,dull);
    }
    parts += `<circle cx="${x}" cy="253" r="28" fill="${active ? mint : '#2c3d59'}" stroke="${active ? mint : '#667d9f'}" stroke-width="2"/>`;
    parts += label(x,261,s.path[i] ?? "?",24,active ? ink : white);
  }
  return svg(464,301,parts,s.lines.join(". "));
}
const draw = {crate:warehouse, rail:railway, code:ledger, shell:shells, forge:furnace};
