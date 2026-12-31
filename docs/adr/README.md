# Architecture decision records

Each ADR records one significant decision: its context, the decision, alternatives considered, and
consequences. ADRs are immutable once accepted; a later ADR supersedes an earlier one explicitly.

"Plan section" in an older ADR means the original
[project plan](https://github.com/SabariIyyappan/FaultLine/blob/v0.3.0/faultline-plan.md), which the short
[roadmap](../../ROADMAP.md) replaced.

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-workspace-layout-and-core-boundary.md) | Workspace layout and core/adapter boundary | Accepted |
| [0002](0002-contracts-as-pydantic-and-json-schema.md) | Contracts as pydantic models and JSON Schema | Accepted |
| [0003](0003-capsule-file-formats-and-safe-loading.md) | Capsule file formats and safe loading | Accepted |
| [0004](0004-license-and-versioning-policy.md) | License and versioning policy | Accepted |
| [0005](0005-heavy-adapters-outside-the-workspace-lock.md) | Heavy stack adapters live outside the workspace lock | Accepted |
| [0006](0006-libero-restore-state.md) | State needed to restore a LIBERO scene exactly | Accepted |
| [0007](0007-connect-through-recorder-and-adapters.md) | Connect company stacks through a recorder and adapters | Accepted |
| [0008](0008-record-external-test-loops.md) | Record external test loops | Accepted |
| [0009](0009-shared-engine-layers.md) | Shared engine layers under benchmark adapters | Proposed |
| [0010](0010-one-tool-and-proof-under-drift.md) | One tool, and proof under drift first | Accepted |
| [0011](0011-reset-check.md) | Check the environment's own reset, and separate explained from reproduced | Accepted |
| [0012](0012-validation-rule.md) | When a failure counts as confirmed | Accepted |
| [0013](0013-failure-modes-beyond-the-outcome.md) | Failure modes beyond how the episode ended | Accepted |
| [0014](0014-minimize-and-promote.md) | Minimize a confirmed failure, and promote it | Accepted |
| [0015](0015-repair-plan-and-verification.md) | A repair plan fixed before training, and paired verification | Accepted |
| [0016](0016-gate.md) | Gate a checkpoint on fixed failures | Accepted |
| [0017](0017-report-and-accept.md) | Verification reports, and the team decides | Accepted |
| [0018](0018-demonstrations.md) | The team writes its demonstrations, FaultLine chooses the copies | Accepted |
| [0019](0019-smaller-core.md) | Keep only what teams use in the core | Accepted |
