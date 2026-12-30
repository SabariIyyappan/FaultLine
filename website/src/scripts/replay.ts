import logo from "../assets/logo.svg?url";
import data from "../data/replay.json";

type Path = typeof data.original;

const SIZE = 208; // canvas pixels
const UNITS = 2; // PushT units per canvas pixel
// The part of PushT's 512 by 512 board that these runs use, plus a small margin.
const LEFT = 28;
const TOP = 62;
const STEPS_PER_SECOND = 30;
// The T block in its own coordinates, from gym-pusht: a bar and a stem.
const BAR = [[-60, 30], [60, 30], [60, 0], [-60, 0]];
const STEM = [[-15, 30], [-15, 120], [15, 120], [15, 30]];
const COLORS = {
  light: { board: "#fdf3df", goal: "#b9dca6", block: "#625c6b", trail: "#e8694a" },
  dark: { board: "#2a2533", goal: "#4d7a4a", block: "#b3abbd", trail: "#f0906f" },
};
const GOAL = { x: 256, y: 256, angle: Math.PI / 4 };

const root = document.querySelector<HTMLElement>("[data-replay]")!;
const play = root.querySelector<HTMLButtonElement>("[data-play]")!;
const jump = root.querySelector<HTMLButtonElement>("[data-jump]");
const slider = root.querySelector<HTMLInputElement>("[data-step]")!;
const label = root.querySelector<HTMLElement>("[data-label]")!;
const views = [...root.querySelectorAll<HTMLElement>("[data-view]")].map((element) => ({
  path: data[element.dataset.view as "original" | "rerun" | "seedOnly"] as Path,
  context: element.querySelector("canvas")!.getContext("2d")!,
  status: element.querySelector<HTMLElement>("[data-status]")!,
  bar: element.querySelector<HTMLElement>("[data-bar]")!,
}));
const last = Math.max(...views.map(({ path }) => path.agentX.length)) - 1;

const column = (x: number) => Math.round((x - LEFT) / UNITS);
const row = (y: number) => Math.round((y - TOP) / UNITS);

const robot = new Image();
robot.src = logo;

/** Fill a rotated rectangle pixel by pixel, because canvas shapes would come out blurred. */
function rect(
  context: CanvasRenderingContext2D, corners: number[][], x: number, y: number, angle: number,
) {
  const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
  const xs = corners.map(([a]) => a);
  const ys = corners.map(([, b]) => b);
  const [left, right] = [Math.min(...xs), Math.max(...xs)];
  const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
  const world = corners.map(([a, b]) => [x + a * cos - b * sin, y + a * sin + b * cos]);
  const range = (axis: number, origin: number) => {
    const values = world.map((point) => (point[axis] - origin) / UNITS);
    return [Math.floor(Math.min(...values)), Math.ceil(Math.max(...values))];
  };
  const [x0, x1] = range(0, LEFT);
  const [y0, y1] = range(1, TOP);
  for (let py = y0; py <= y1; py++) {
    for (let px = x0; px <= x1; px++) {
      const dx = (px + 0.5) * UNITS + LEFT - x;
      const dy = (py + 0.5) * UNITS + TOP - y;
      const a = dx * cos + dy * sin;
      const b = -dx * sin + dy * cos;
      if (a >= left && a <= right && b >= top && b <= bottom) context.fillRect(px, py, 1, 1);
    }
  }
}

function tee(context: CanvasRenderingContext2D, color: string, x: number, y: number, angle: number) {
  context.fillStyle = color;
  rect(context, BAR, x, y, angle);
  rect(context, STEM, x, y, angle);
}

function draw(step: number) {
  const colors = COLORS[document.documentElement.dataset.theme === "dark" ? "dark" : "light"];
  for (const { path, context, status, bar } of views) {
    const end = path.agentX.length - 1;
    const at = Math.min(step, end);
    context.fillStyle = colors.board;
    context.fillRect(0, 0, SIZE, SIZE);
    tee(context, colors.goal, GOAL.x, GOAL.y, GOAL.angle);
    tee(context, colors.block, path.blockX[at], path.blockY[at], path.angle[at]);
    context.fillStyle = colors.trail;
    for (let i = Math.max(0, at - 40); i < at; i += 2) {
      context.fillRect(column(path.agentX[i]), row(path.agentY[i]), 2, 2);
    }
    if (robot.complete) {
      context.drawImage(robot, column(path.agentX[at]) - 8, row(path.agentY[at]) - 8, 16, 16);
    }
    const covered = path.coverage[at];
    bar.style.width = `${covered * 100}%`;
    // Rounded down, so a near miss never reads as reaching the goal.
    const percent = `${Math.floor(covered * 100)}% covered`;
    const done = step >= end;
    status.textContent = done ? `${path.success ? "Succeeded" : "Timed out"}, ${percent}` : percent;
    status.dataset.tone = done ? (path.success ? "good" : "bad") : "";
  }
  slider.value = String(step);
  slider.setAttribute("aria-valuetext", `Step ${step + 1} of ${last + 1}`);
  label.textContent = `Step ${step + 1} of ${last + 1}`;
}

let step = last;
let playing = false;

function stop() {
  playing = false;
  play.textContent = step >= last ? "Play" : "Resume";
}

function start() {
  if (step >= last) step = 0;
  playing = true;
  play.textContent = "Pause";
  const from = step;
  const began = performance.now();
  const tick = (now: number) => {
    if (!playing) return;
    step = Math.min(last, from + Math.floor(((now - began) / 1000) * STEPS_PER_SECOND));
    draw(step);
    if (step >= last) stop();
    else requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

play.addEventListener("click", () => (playing ? stop() : start()));
slider.addEventListener("input", () => {
  step = Number(slider.value);
  stop();
  draw(step);
});
jump?.addEventListener("click", () => {
  step = Number(jump.dataset.jump);
  stop();
  draw(step);
});

addEventListener("themechange", () => draw(step));

slider.max = String(last);
root.querySelector<HTMLElement>("[data-controls]")!.hidden = false;
robot.addEventListener("load", () => draw(step));
draw(step);
