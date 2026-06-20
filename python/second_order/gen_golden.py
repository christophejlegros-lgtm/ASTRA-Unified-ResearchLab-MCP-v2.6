"""Generate the TS↔NumPy equivalence golden fixture from the verified NumPy
active-inference core. Run in CI; the TS test asserts the TypeScript core
reproduces these numbers within 1e-9. Keep in sync via `npm run golden:check`.

© 2026 Christophe Jean Legros — Geneva
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from active_inference_loop import ActiveInferenceCore

NUM_OBS, NUM_STATES, NUM_CTRL, GAMMA, LR = 5, 5, 2, 4.0, 1.0
C = [0.0, 0.5, 1.0, 1.5, 2.0]
SEQ = [4, 4, 2, 0, 3, 3, 1, 4, 2, 4, 4, 0]  # fixed observation sequence

ag = ActiveInferenceCore(NUM_OBS, NUM_STATES, NUM_CTRL, GAMMA, LR)
steps = []
for o in SEQ:
    r = ag.step(o, C)
    steps.append({
        "obs": o,
        "freeEnergy": round(r["freeEnergy"], 10),
        "expectedFreeEnergy": [round(g, 10) for g in r["expectedFreeEnergy"]],
        "pragmatic": round(r["pragmatic"], 10),
        "epistemic": round(r["epistemic"], 10),
        "action": r["action"],
    })

golden = {"config": {"numObs": NUM_OBS, "numStates": NUM_STATES,
                     "numControls": NUM_CTRL, "gamma": GAMMA, "lr": LR},
          "C": C, "sequence": SEQ, "steps": steps}

out = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "aif_golden.json")
out = os.path.normpath(out)
with open(out, "w") as f:
    json.dump(golden, f, indent=2)
print("wrote", out, "with", len(steps), "steps")
