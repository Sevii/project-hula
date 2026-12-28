// Original vector sprites. Use the same landmarks in the game picker and the board.
const sprites = {
  orchard: `
    <path fill="#d98a56" d="M43 88l3-45h10l4 45z"/>
    <path fill="#46c591" d="M27 66a19 19 0 0 1-8-36 22 22 0 0 1 36-16 19 19 0 0 1 25 17 18 18 0 0 1-6 35 19 19 0 0 1-26-1q-10 9-21 1z"/>
    <path fill="none" stroke="#baffac" d="M28 34q2-14 17-13M15 48l3-5"/>
    <g fill="#ff7864"><circle cx="34" cy="47" r="7"/><circle cx="61" cy="32" r="7"/><circle cx="73" cy="51" r="6"/></g>`,
  lantern: `
    <path fill="none" stroke="#ef9953" d="M36 27V16a14 14 0 0 1 28 0v11"/>
    <path fill="#ffc459" d="M24 35h52l-7 42H31z"/>
    <path fill="#fff3bd" d="M52 41q-31 30-3 32 21-1 11-21l-6 8z"/>
    <path fill="#f38255" d="M17 35l14-15h38l14 15zM23 78h54l4 10H19z"/>
    <path fill="none" stroke="#fff1a0" d="M9 51h6m70 0h6M7 67l7-4m72 0 7 4"/>`,
  ferry: `
    <path fill="#ff8d65" d="M52 36V11h15v25z"/>
    <path fill="#fff4d9" d="M23 56V32h56v24z"/>
    <path stroke-width="8" d="M35 44h2m13 0h2m13 0h2"/>
    <path fill="#5de0da" d="M4 56h92L76 82H24z"/>
    <path stroke="#e4ffff" d="M22 65h56"/>
    <path fill="none" stroke="#6cadff" d="M7 85q10-8 21 0t22 0 22 0 21 0"/>`,
  beacon: `
    <path fill="#ffc45f" stroke="none" d="M42 28L0 13v28zm16 0 42-15v28z"/>
    <path fill="#fff7df" d="M28 88l9-51h26l9 51z"/>
    <path fill="#ff7762" d="M33 62l4-18 26 10 5 18zM27 21 50 4l23 17z"/>
    <path fill="#ffdc7b" d="M34 21h32v17H34z"/>
    <path d="M27 38h46M50 88V77m-33 12h66"/>`,
  scout: `
    <path fill="#ffc05c" d="M11 51V36q0-16 16-16h46q16 0 16 16v15z"/>
    <path fill="#e48648" d="M11 51h78v32H11z"/>
    <path fill="#ffdc79" d="M24 21h9v62h-9zm43 0h9v62h-9z"/>
    <path fill="#fffbbe" d="M41 44h18v18H41z"/>
    <path d="M50 51v4"/>`,
  towers: `
    <path fill="#a2c5f7" d="M25 89l23-55h4l23 55H62L50 56 38 89z"/>
    <path fill="none" stroke="#91eed3" d="M32 15q-14 17 0 34m36 0q14-17 0-34M21 6Q0 32 21 58m58 0Q100 32 79 6"/>
    <circle fill="#ffb857" cx="50" cy="32" r="10"/>
    <path d="M18 89h64"/>`
};

function landmark(id, x, y, size) {
  return `<g transform="translate(${x} ${y}) scale(${size / 100})" stroke="#101c31"
      stroke-linejoin="round" stroke-linecap="round" stroke-width="4">${sprites[id]}</g>`;
}

function badge(id) {
  return `<svg class="badge" viewBox="0 0 100 100" aria-hidden="true">${landmark(id,0,0,100)}</svg>`;
}

function scene(id) {
  const water = id === "beacon" || id === "ferry";
  const sky = `
    <circle fill="#ffe18c" cx="342" cy="58" r="30"/>
    <path fill="#445c96" d="M19 160l99-91 49 46 62-59 101 85 68-35 66 54z"/>
    <path fill="#85a5cb" d="M186 97l43-41 53 45-44-19-13 11-12-8zM90 95l28-26 32 30-34-13z"/>
    <path fill="#294974" d="M8 162l70-45 40 10 54-21 53 27 90-19 39 9 53-33 66 72z"/>
    <g fill="#b0ebff">
      <path d="M78 37l3 8 9 3-9 3-3 9-3-9-9-3 9-3zm207-19 2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>
      <circle cx="127" cy="18" r="2"/><circle cx="395" cy="40" r="3"/><circle cx="43" cy="100" r="2"/>
    </g>`;
  const terrain = water ? `
    <path fill="#3277b4" d="M8 160h464l-30 29H38z"/>
    <path stroke="#74e4ed" stroke-width="5" d="M68 168h58m-16 12h40m115-4h58m48-6h41"/>` : `
    <path fill="#327b7e" d="M8 162q75-39 165-21t143-4q92-18 156 25l-34 26H42z"/>
    <path fill="#48b59c" d="M27 171q88-20 162-5t166-6q43-7 104 10l-28 18H52z"/>
    <ellipse fill="#1d5860" cx="240" cy="173" rx="129" ry="10"/>`;
  let subject = landmark(id,153,19,174);
  if (id === "orchard" || id === "towers") {
    subject = landmark(id,84,53,134) + landmark(id,236,11,182);
  }
  if (id === "scout") {
    subject = landmark(id,93,41,145).replace("#e48648","#ff675d") +
      landmark(id,242,41,145).replace("#e48648","#549bff");
  }
  if (id === "beacon") {
    subject = landmark(id,154,8,178) + landmark("ferry",66,112,65);
  }
  return `<svg viewBox="0 0 480 200" stroke-linecap="round">${sky}${terrain}${subject}</svg>`;
}
