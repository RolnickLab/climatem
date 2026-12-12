"""Rollout of a trained formula model with its whole co2 share moved to one of its six past co2 values.

The formula models (forcing_response "physics") ended training with the whole co2 share on the value of 60 months
ago. This wrapper runs the usual rollout (scripts/rollout_bf.py, unchanged) but with the co2 share put on one chosen
value, for example "now". The co2 strength a can be multiplied by a factor (the re-adjustment found by
scripts/dial_test.py on the training runs). Nothing is trained and the saved model is not changed.

Settings come from the environment:
    DIAL_CO2     position of the co2 value that gets the whole share: 0 = 60 months ago ... 5 = now (required)
    DIAL_FACTOR  factor on the co2 strength a (default 1.0)

Usage (from scripts/): same arguments as rollout_bf.py, e.g.
    DIAL_CO2=5 DIAL_FACTOR=0.96 accelerate launch rollout_dial.py --config-path params.json --exp-id <...> --iter-id <...>
Point --exp-id at a copy of the run folder (params.json + model.pth), so the rollouts of the trained model are kept.
"""

import os
import runpy
from pathlib import Path

from climatem.model import attention_global

POSITION = int(os.environ["DIAL_CO2"])
FACTOR = float(os.environ.get("DIAL_FACTOR", "1.0"))
_original = attention_global.AttentionTransitionGlobal._forward_physics


def _forced(self, logits, vals, out_idx, y_co2, y_ch4):
    nz, nl = self.n_z_tokens, self.n_forcing_lags
    logits = logits.clone()
    logits[:, nz : nz + nl] = -1e9
    logits[:, nz + POSITION] = 0.0
    if FACTOR == 1.0:
        return _original(self, logits, vals, out_idx, y_co2, y_ch4)
    trained = self.forcing_scale.data[:, 0].clone()
    self.forcing_scale.data[:, 0] = trained * FACTOR
    try:
        return _original(self, logits, vals, out_idx, y_co2, y_ch4)
    finally:
        self.forcing_scale.data[:, 0] = trained


if __name__ == "__main__":
    attention_global.AttentionTransitionGlobal._forward_physics = _forced
    print(f"ROLLOUT DIAL: whole co2 share on position {POSITION} (5 = now), factor on a = {FACTOR}")
    runpy.run_path(str(Path(__file__).with_name("rollout_bf.py")), run_name="__main__")
