export const site = {
  name: "FaultLine",
  tagline: "Replayable failure capsules for learned robot policies",
  description:
    "FaultLine captures a robot policy failure with everything needed to replay it, rerun it, and find where reproduction first diverges.",
  headline: "Replay the robot failure that vanished when you reran the seed.",
  intro:
    "FaultLine captures a failed rollout as a capsule holding the policy, environment, scene state and randomness needed to reproduce it. Then you can replay it, rerun it, and find where reproduction first diverges.",
  repo: "https://github.com/SabariIyyappan/FaultLine",
  status: "v0.3 alpha",
  license: "Apache-2.0",
  docs: "https://github.com/SabariIyyappan/FaultLine/blob/main/docs/connect-your-stack.md",
  results: "https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/drift-bench.md",
  comparison: "https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/pusht-data-comparison.md",
  gate: "https://github.com/SabariIyyappan/FaultLine/blob/main/docs/results/pusht-gate.md",
  quickstart: [
    "git clone https://github.com/SabariIyyappan/FaultLine.git",
    "cd FaultLine && uv sync",
    "uv run faultline adapter check --stack mujoco-toy",
  ],
} as const;
