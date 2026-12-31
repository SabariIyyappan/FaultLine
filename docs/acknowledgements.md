# Acknowledgements

FaultLine takes in ideas from other open-source projects. This page credits each idea and says
where FaultLine implements it. Code copied from another project is listed separately, with its
license and the changes made, in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

The rules are in [ADR 0010](adr/0010-one-tool-and-proof-under-drift.md). Ideas are added here when
they are implemented, not when they are planned.

| Project | License | Idea | Where in FaultLine |
| --- | --- | --- | --- |
| [Hugging Face LeRobot](https://github.com/huggingface/lerobot) | Apache-2.0 | Policies, processors, datasets and trainer, used as a library; its LIBERO guidance on matched initial states and hard resets | `faultline-lerobot`, `faultline-libero`, `faultline-pusht` |
| [ManiSkill3](https://github.com/haosulab/ManiSkill) | Apache-2.0 | Simulator and tasks, used as a library; the PPO settings of its state-based PushCube baseline | `faultline-maniskill` |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | MIT | The single-file PPO design, reimplemented | `faultline_maniskill.train` |

## Related projects

Several open-source projects solve parts of the same problem well, and we plan to take in ideas from them. As
checked on 2026-12-20, none of them puts a simulator back in a recorded state, reruns the policy with its
recorded noise, checks that a restore really works, or finds where a rerun first differed.

| Project | Strength | Re-executes a failure? | Locates first divergence? | Checks restore works? |
| --- | --- | --- | --- | --- |
| [Inspect Robots](https://github.com/robocurve/inspect-robots) | Eval framework, schema-versioned records, real robots | No | No | No |
| [vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) | Reproducible VLA benchmark runs | No | No | No |
| [Provael](https://github.com/provael/provael) | Red-teaming with paired statistics | No | No | No |
| [robogate](https://github.com/davore/PhysicalAIInfra) | Incident-to-regression gate | Open loop, actions only | No | No |
| [policy-diff](https://github.com/saksham18kukreja/policy-diff) | Paired policy comparison | No | No | No |
| [Rollout Doctor](https://github.com/VaishGajaraj/rollout-doctor) | Diagnostics on eval recordings | No | No | No |
