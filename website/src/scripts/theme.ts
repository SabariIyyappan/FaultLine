const root = document.documentElement;
const toggle = document.querySelector<HTMLButtonElement>("[data-theme-toggle]")!;
const system = matchMedia("(prefers-color-scheme: dark)");

function apply(theme: string) {
  root.dataset.theme = theme;
  toggle.setAttribute("aria-pressed", String(theme === "dark"));
  document
    .querySelector('meta[name="theme-color"]')!
    .setAttribute("content", theme === "dark" ? "#1b1820" : "#fbf8f2");
  // Each theme has its own video, and the one now hidden must not keep playing.
  for (const video of document.querySelectorAll("video")) video.pause();
  dispatchEvent(new Event("themechange"));
}

// The documentation uses the same key, so one choice holds for the whole site.
// Storage can be blocked. The choice then lasts only for this visit.
function saved() {
  try {
    return localStorage.getItem("starlight-theme");
  } catch {
    return null;
  }
}

toggle.addEventListener("click", () => {
  const theme = root.dataset.theme === "dark" ? "light" : "dark";
  apply(theme);
  try {
    localStorage.setItem("starlight-theme", theme);
  } catch {}
});

system.addEventListener("change", () => {
  if (!saved()) apply(system.matches ? "dark" : "light");
});

toggle.setAttribute("aria-pressed", String(root.dataset.theme === "dark"));
toggle.hidden = false;
