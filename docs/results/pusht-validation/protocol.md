# Validating PushT failures: protocol

Committed before any run. Results: [pusht-validation.md](../pusht-validation.md). The decision rule is fixed in
[ADR 0012](../../adr/0012-validation-rule.md).

- **Question:** are captured Diffusion Policy failures on PushT more than the policy's normal failures?
- **Capsules:** the first three the drift bench captured on the Mac, by capture time: `a507d0c65170`,
  `5917f862dac7`, `4b6ef5df4de0`. Three, because each may need 40 reruns of about 75 seconds.
- **Baseline:** 50 clean episodes, seeds from 1,000,000, 300 steps each.
- **Rule:** the defaults. 5% error, 10-point margin, looks at 5, 10, 20, and 40 attempts, and
  Benjamini-Hochberg over the three.
- **Setup:** the Apple M5 Mac that captured them, model on `mps`, with a copy of the bench's store.
- **Expected:** few or none are validated. The policy failed 7 of 15 clean episodes earlier, and
  captured failures came back in 16 of 25 reruns with fresh noise.
- **Reporting:** every capsule's verdict is published, whatever it is. A run that breaks off is
  continued with `--resume`, not restarted.
