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

Planned, from [plan section 9](../faultline-plan.md#9-learning-from-other-open-source-tools):
Provael, Inspect Robots, Rollout Doctor, policy-diff, robogate (PhysicalAIInfra), and AllenAI's
vla-evaluation-harness.
