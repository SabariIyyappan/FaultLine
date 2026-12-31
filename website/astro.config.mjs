import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";

const repo = "https://github.com/SabariIyyappan/FaultLine";
const page = (slug) => (slug ? `docs/${slug}` : "docs");

// Served from the root by default. GitHub Pages needs SITE_BASE=/FaultLine.
export default defineConfig({
  site: "https://sabariiyyappan.github.io",
  base: process.env.SITE_BASE ?? "/",
  output: "static",
  integrations: [
    // The documentation, under /docs/. The home page is src/pages/index.astro.
    starlight({
      title: "FaultLine",
      description: "Documentation for FaultLine: capture, replay and fix robot-policy failures.",
      logo: { src: "./src/assets/logo.svg", alt: "" },
      favicon: "/favicon.svg",
      social: [{ icon: "github", label: "GitHub", href: repo }],
      editLink: { baseUrl: `${repo}/edit/main/website/` },
      customCss: ["./src/styles/docs.css"],
      sidebar: [
        {
          label: "Get started",
          items: [page(""), page("install"), page("quickstart"), page("tutorial")],
        },
        {
          label: "Guides",
          items: [
            "record-failures",
            "connect-your-stack",
            "replay-and-diagnose",
            "confirm-and-find-the-cause",
            "prepare-training-data",
            "compare-policies",
            "gate-in-ci",
          ].map((name) => page(`guides/${name}`)),
        },
        {
          label: "Concepts",
          items: ["capsules", "reproduction-levels", "life-of-a-failure", "how-faultline-decides"].map(
            (name) => page(`concepts/${name}`),
          ),
        },
        {
          label: "Reference",
          items: ["commands", "python-api", "github-action", "settings", "stacks"].map((name) =>
            page(`reference/${name}`),
          ),
        },
        {
          label: "Help",
          items: [
            page("help/troubleshooting"),
            page("help/questions"),
            { label: "Changelog", link: `${repo}/blob/main/CHANGELOG.md` },
          ],
        },
      ],
    }),
  ],
});
