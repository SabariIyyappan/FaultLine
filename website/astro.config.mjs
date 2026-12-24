import { defineConfig } from "astro/config";

// Served from the root by default. GitHub Pages needs SITE_BASE=/FaultLine.
export default defineConfig({
  site: "https://sabariiyyappan.github.io",
  base: process.env.SITE_BASE ?? "/",
  output: "static",
});
