# FaultLine website

The home page and the documentation, built with [Astro](https://astro.build) and
[Starlight](https://starlight.astro.build). It is separate from the Python
workspace and needs Node 22.23.4 or newer.

```bash
npm ci
npm run dev        # local server with live reload
npm run check      # type-check
npm run build      # static output in dist/, and a check of all internal links
```

The site is served from `/` by default. To build for GitHub Pages, set the base path:

```bash
SITE_BASE=/FaultLine npm run build
```

## Documentation

Pages are Markdown files in `src/content/docs/docs`, served under `/docs/`. The sidebar is in `astro.config.mjs`.

- `reference/commands.md` and `reference/python-api.md` are written by `scripts/docs_reference.py` in the repository root.
  Do not edit them by hand.
- Tests run the Python examples and follow the quickstart and the tutorial. Real output is pasted into the pages, so
  update it when it changes.
- Pages name the released version, for example in install commands. Change it together with the version numbers.

## Recorded data

The page shows real output, stored in `src/data/`:

- `terminal.json`: the terminal text, copied from `faultline` runs on the toy stack.
- `replay.json`: the replay demo, written by `scripts/export_replay.py` from PushT capsules. That
  script needs the PushT stack installed and takes several minutes, because the policy really runs.
  Its header explains how the example is chosen.
- `clip.json` and `src/assets/clip-*`: the robot-arm clip. `scripts/film_libero.py` runs and films the
  policy, which needs the LIBERO stack, and `scripts/edit_clip.py` cuts the footage. The edit also
  writes the GIF in the main README.
- `results.json`: the drift bench totals, copied from `docs/results/drift-bench.md`.

## Publishing

`.github/workflows/website.yml` checks and builds the site on every pull request. After a merge to
`main`, it also publishes to GitHub Pages. The repository's Pages source must be set to
**GitHub Actions**.
