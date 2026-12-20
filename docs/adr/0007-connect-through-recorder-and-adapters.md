# ADR 0007: Connect company stacks through a recorder and adapters

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

FaultLine exists so that robotics teams can use it with their own policy and benchmark. The plan
said so in section 12, but other sections treated one evaluation harness, vla-eval, as the default
way to run everything. That pointed the next milestone at an adapter for a single third-party tool.

Teams also differ in how much they can connect. Many already have a test loop and will not hand it
over, and writing two adapters before seeing any value is a high first step.

## Decision

Teams connect at one of two levels:

- **Level 1, Record:** the team keeps its own test loop and calls a FaultLine recorder at episode
  start, inference, step, and episode end. It gets failure capsules and can inspect them.
- **Level 2, Connect:** the team implements `PolicyAdapter` and `EnvAdapter` and passes
  `faultline adapter check`. This enables replay, reruns, divergence, validation, and verification,
  limited by the measured capabilities.

Repair is optional on top of Level 2. FaultLine prepares repair data, hands it to the team's trainer
through `RepairBackend`, and verifies the new checkpoint. It does not train models itself.

Simulation comes first. Real robots come later, with recording and measured recurrence but no claim
of exact replay.

There is no first-party vla-eval adapter. vla-eval is one of many loops a user could connect.

## Alternatives considered

- **First-party vla-eval adapter next:** serves users of one harness and does not test whether
  another team can connect its own stack.
- **Adapters only:** already built, but teams see no value until both adapters work.
- **Recorder only:** easy to adopt, but FaultLine could not replay failures or verify fixes.
- **A language-neutral protocol now:** useful for stacks that are not Python, but there is no user
  to design it with yet. It is deferred.

## Consequences

- This supersedes the `faultline-vlaeval` package named in ADR 0001. The rest of ADR 0001 stands.
- The Level 1 recorder is not built yet. `CaptureSession` currently needs full adapter objects; the
  recorder must reuse it rather than add a second capture path.
- Level 1 capsules alone support evidence inspection, not reproduction claims.
- The contracts must be proven by connecting a second, different stack using only the public guide.
