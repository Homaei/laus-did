"""
Defence-in-depth for LLM-centric agentic UAV swarms.

Reference implementation of Sections III and IV of the manuscript.  Module map:

  config.py       every parameter, with the LAUS Table II values as defaults
  channel.py      eq. (1) to (4), the air-to-ground link
  environment.py  eq. (5) to (11), the simulator and the paired random stream
  observation.py  eq. (12) to (14) and (30), reporting, signing, prompts, memory
  adversary.py    eq. (18) to (20), the A1..A4 ladder plus memory poisoning
  defenses.py     eq. (21) to (26) and (30) to (40), layers L1..L5
  policy.py       eq. (15) and (16), the model and the non-model baselines
  runner.py       Algorithm 1, run for many seeds in lockstep
  metrics.py      eq. (27) to (29) and the significance tests
  experiments.py  the condition grid and the report builder

Start with `python -m laus_did.cli smoke`, which runs the whole grid on the stub
policy with no GPU and no network.
"""

__version__ = "0.1.0"

from .config import Config  # noqa: F401
