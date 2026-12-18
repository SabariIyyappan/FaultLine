# faultline

Core package of [FaultLine](https://github.com/SabariIyyappan/FaultLine): failure capsules, capsule store,
capture, replay, rerun, and divergence analysis for learned robot policies.

The core is stack-agnostic. Robot stacks (simulators, policies, runners) integrate through adapter
packages such as `faultline-mujoco`.
