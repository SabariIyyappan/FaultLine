# Changelog

All notable changes to FaultLine are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow the policy in
[ADR 0004](docs/adr/0004-license-and-versioning-policy.md).

## [Unreleased]

### Added

- `faultline experiment reproduction` reports progress and the time left after every episode and capsule, and
  `--resume` continues an interrupted run with the same settings.
- The reproduction report records the result of every seed-only and fresh-noise attempt.

### Changed

- `faultline experiment reproduction` gives every failure its own policy noise seeds; before, all
  failures shared one set. Runs started with an older version cannot be resumed.

## [0.1.0] - 2026-12-18

First usable release: plan steps A to D, end to end on a toy MuJoCo reference stack.

### Added

- Public contracts as pydantic models with generated JSON Schemas: capsule manifest, step and
  inference records, perturbation spaces, construction recipes, capabilities, reproduction
  results, divergence reports, calibrations, and conformance reports.
- Content-addressed, immutable failure capsules with safe loading (checksums, path containment,
  no pickle) and a SQLite index with aliases, lifecycle states, links, and attempt history.
- Adapter protocols for policies, environments, runners, oracles, failure sources, repair
  backends, trackers, and artifact stores; stacks are discovered through entry points.
- Capture with two-sided join validation, a ring buffer, scene snapshots, captured policy noise,
  and per-step perturbation draws (`faultline capture`).
- Action replay, policy rerun with captured or fresh noise, and a seed-only baseline, with
  reproduction levels capped by capabilities and Wilson intervals (`faultline replay`, `rerun`).
- Divergence diagnosis: per-channel calibration, causal-order first divergence, and confirmation
  by substitution (`faultline calibrate`, `diff`).
- Adapter conformance kit that measures capabilities and gates CI (`faultline adapter check`).
- Capsule vs seed-only reproduction experiment (`faultline experiment reproduction`) and the first
  toy-stack results.
- `faultline-mujoco`: a vision-based, chunked, stochastic toy pushing stack with camera, lighting,
  and observation-noise perturbations.

[0.1.0]: https://github.com/SabariIyyappan/FaultLine/releases/tag/v0.1.0
