# faultline-lerobot

FaultLine policy adapter for [LeRobot](https://github.com/huggingface/lerobot) policies whose
`predict_action_chunk` accepts explicit flow-matching noise, such as SmolVLA and pi0.

```python
from faultline_lerobot.policy import LeRobotPolicy

policy = LeRobotPolicy(
    "lerobot/smolvla_libero", revision="1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
)
```

The inference path is the one `lerobot-eval` uses (environment preprocessor, policy preprocessor,
`predict_action_chunk`, policy postprocessor, environment postprocessor), except that FaultLine
supplies the noise. A capsule therefore holds the exact noise behind every action chunk, which is
what makes policy reruns exact instead of statistical.

- **Identity:** checkpoint, the resolved Hub commit, chunking, processor revision, library versions,
  and GPU/CUDA details.
- **Channels:** normalized state the model receives, the supplied noise, and the predicted chunk.
- **Determinism:** CUDA inference is declared non-deterministic unless `deterministic=True`, which
  enables PyTorch's deterministic kernels. `faultline adapter check` measures it either way.
- **Not yet supported:** policies with relative-action processors.

Requires Python 3.12 or newer (LeRobot 0.7). This package lives outside the development workspace
lock ([ADR 0005](../../docs/adr/0005-heavy-adapters-outside-the-workspace-lock.md)).
