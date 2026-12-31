// Fails if a page of the built site links to a page, file or heading that does not exist.
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const dist = new URL("../dist/", import.meta.url).pathname;
const base = (process.env.SITE_BASE ?? "").replace(/\/$/, "");
const pages = readdirSync(dist, { recursive: true }).filter((file) => file.endsWith(".html"));
const html = new Map(pages.map((file) => [file, readFileSync(join(dist, file), "utf8")]));
const problems = [];
let checked = 0;

for (const [file, text] of html) {
  if (file === "404.html") continue;
  const here = new URL(`http://site${base}/${file.replace(/index\.html$/, "")}`);
  for (const [, raw] of text.matchAll(/<a\s[^>]*?href="([^"]*)"/g)) {
    const link = new URL(raw.replaceAll("&amp;", "&"), here);
    if (link.host !== "site") continue;
    checked += 1;
    const path = decodeURIComponent(link.pathname);
    let target = `${path}/`.startsWith(`${base}/`) ? join(dist, path.slice(base.length)) : "";
    if (target && existsSync(target) && statSync(target).isDirectory()) target = join(target, "index.html");
    if (!target || !existsSync(target)) {
      problems.push(`${file}: ${raw} does not exist`);
    } else if (link.hash.length > 1) {
      const id = decodeURIComponent(link.hash.slice(1));
      const page = html.get(relative(dist, target)) ?? "";
      if (!page.includes(` id="${id}"`)) problems.push(`${file}: ${raw} has no such heading`);
    }
  }
}

if (problems.length) {
  console.error([...new Set(problems)].join("\n"));
  process.exit(1);
}
console.log(`${checked} internal links on ${html.size} pages are fine`);
