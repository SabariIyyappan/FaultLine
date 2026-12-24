import layout from "../data/faulty.json";

type State = keyof typeof layout.states;

const valley = document.querySelector<HTMLElement>("[data-valley]")!;
const faulty = valley.querySelector<HTMLElement>("[data-faulty]")!;
const cube = valley.querySelector<HTMLElement>("[data-cube]")!;
const capsule = valley.querySelector<HTMLElement>("[data-capsule]")!;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

function show(state: State, frame: number) {
  faulty.style.setProperty("--frame", String(layout.states[state].start + frame));
}

// Each new action takes a ticket. An older action sees that its ticket is stale and stops.
let ticket = 0;

async function loop(state: State, frames: number[], ms: number, mine: number, times = 1) {
  for (let i = 0; i < times * frames.length && mine === ticket; i++) {
    show(state, frames[i % frames.length]);
    await wait(ms);
  }
}

async function idle(mine: number) {
  show("idle", 0);
  if (calm.matches) return;
  while (mine === ticket) await loop("idle", [0, 1, 0, 1, 0, 1, 0, 2], 420, mine);
}

/** Distances are in art pixels, so moves are scaled the same way as the sprites. */
function move(element: HTMLElement, steps: [number, number][], duration: number, easing = "linear") {
  const frames = steps.map(([x, y]) => ({
    transform: `translate(calc(${x} * var(--px)), calc(${y} * var(--px)))`,
  }));
  return element.animate(frames, { duration, easing }).finished;
}

/** Faulty balances a cube, it falls into the crack, and it comes back sealed in a capsule. */
async function drop() {
  const mine = ++ticket;
  if (calm.matches) {
    show("cheer", 0);
    await wait(900);
    if (mine === ticket) void idle(mine);
    return;
  }
  capsule.dataset.busy = "";
  cube.hidden = false;
  void loop("drop", [0, 1], 380, mine, 3);
  await move(cube, [[0, 0], [2, 0], [-1, 0], [2, 0], [0, 0], [4, 0]], 2280, "steps(12)");
  if (mine === ticket) {
    show("drop", 2);
    await move(cube, [[4, 0], [24, 2], [46, 22], [60, 58], [50, 84], [38, 122]], 950, "steps(18)");
  }
  cube.hidden = true;
  await loop("confused", [0, 1], 380, mine, 2);
  delete capsule.dataset.busy;
  void move(capsule, [[0, 80], [0, -4], [0, 0]], 900, "steps(14)");
  await loop("cheer", [0, 1], 260, mine, 5);
  if (mine === ticket) void idle(mine);
}

let busy = false;

async function replay() {
  if (busy) return;
  busy = true;
  await drop();
  busy = false;
}

faulty.addEventListener("click", async () => {
  if (busy) return;
  const mine = ++ticket;
  await loop("poked", [0, 1, 0, 1], 200, mine);
  if (mine === ticket) void idle(mine);
});

capsule.addEventListener("click", replay);

let queued = false;
addEventListener(
  "scroll",
  () => {
    if (queued || calm.matches) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      valley.style.setProperty("--scroll", String(Math.min(scrollY, innerHeight)));
    });
  },
  { passive: true },
);

if (calm.matches) show("idle", 0);
else void replay();
