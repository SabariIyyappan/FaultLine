"""ManiSkill3 environment and PPO policy adapters for FaultLine.

Settings come from the environment:

``FAULTLINE_MANISKILL_BACKEND``   ``physx_cuda`` (GPU physics) or ``physx_cpu``; default: CUDA if present
``FAULTLINE_MANISKILL_BATCH``     scenes simulated together; the episode is scene 0 (default 1)
``FAULTLINE_POLICY_DEVICE``       device for the policy network (default: CUDA if present, else CPU)
"""

__version__ = "0.1.0"

TASK = "PushCube-v1"
CONTROL_MODE = "pd_joint_delta_pos"
MAX_STEPS = 50  # ManiSkill's own limit for PushCube
OBS_DIM = 35
ACTION_DIM = 8
