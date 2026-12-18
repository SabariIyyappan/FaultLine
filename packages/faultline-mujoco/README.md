# faultline-mujoco

A small, honest MuJoCo reference stack for [FaultLine](https://github.com/SabariIyyappan/FaultLine).

A planar pusher must push a red block onto a target. The policy is vision-based: it segments the
block in an overhead camera image using the *nominal* camera calibration, plans an action chunk, and
adds explicitly supplied noise. Camera, lighting, and sensor-noise perturbations therefore cause
genuine perception failures, the same kinds that break real vision-language-action policies.

The stack runs on a laptop CPU and doubles as:

- the fixture that exercises every FaultLine feature in tests and CI;
- a worked example of writing FaultLine adapters for a non-reference stack.
