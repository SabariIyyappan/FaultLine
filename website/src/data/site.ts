export const site = {
  name: "FaultLine",
  tagline: "Replayable failure capsules for learned robot policies",
  description:
    "FaultLine captures a robot policy failure with everything needed to replay it, rerun it, and find where reproduction first diverges.",
  repo: "https://github.com/SabariIyyappan/FaultLine",
  status: "v0.1 alpha",
  quickstart: [
    "git clone https://github.com/SabariIyyappan/FaultLine.git",
    "cd FaultLine && uv sync",
    "uv run faultline adapter check --stack mujoco-toy",
  ],
} as const;
