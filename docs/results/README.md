# Results

What we tested, and what came out, including what failed. Each page links to its raw data. From the drift bench
on, the rules were committed before the runs, in the `protocol.md` of each folder.

| Question | Answer |
| --- | --- |
| [Does a capsule bring back SmolVLA failures on LIBERO?](libero-smolvla-reproduction-seed0.md) | Yes, 20 of 20 exactly. The seed alone brought back 76% of clean failures, and all failures caused by a changed setting. |
| [Can a second stack be connected with only the guide?](pusht-diffusion.md) | Yes, Diffusion Policy on PushT, by an AI agent. Every evaluated failure came back exactly; from the seed alone, 64%. |
| [Does it still work after something changed?](drift-bench.md) | Yes, narrowly by our rules. FaultLine reproduced or explained 71 of 72 failures, a hand-built setup 54. |
| [Are captured PushT failures more than chance?](pusht-validation.md) | Not shown. Two of three were rejected, and one is flaky. |
| [Can it capture failures other than timeouts?](libero-drops.md) | Partly. Dropped objects on LIBERO replayed exactly, but none was confirmed. |
| [Can a failure be fixed with its data? First attempt](pusht-repair.md) | Not shown. The failure fell from 33 to 12 of 40, but normal episodes got worse by more than our rule allowed. |
| [Second attempt, with longer training](pusht-repair-2.md) | Yes, by the same rule: 33 to 11 of 40, with normal episodes unchanged. |
| [Is it FaultLine's data that helps?](pusht-data-comparison.md) | Yes, in this case: 28 of 100 episodes failed, against 87 with the same amount of ordinary data. |
| [Does the gate stop the old failure?](pusht-gate.md) | Yes. It blocked the original policy and passed the repaired one. |

The last four use one failure that we caused ourselves, on one task.

The `experiment` commands behind some of these results were removed after
[v0.3.0](https://github.com/SabariIyyappan/FaultLine/tree/v0.3.0). Install that version to repeat them.
