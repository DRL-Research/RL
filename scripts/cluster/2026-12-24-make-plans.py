"""Run plans of docs/reports/2026-12-24/2026-12-24-preregistration-labels.md (deterministic).

  python scripts/cluster/2026-12-24-make-plans.py

Every arm trains with both label types (arrival order and the hand-built scheduler), like the main method.
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "2026-12-23-make-plans-round2.py"))
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)
r2.OUT, r2.DATE = os.path.join(r2.R, "docs/reports/2026-12-24"), "2026-12-24"
MAPS = r2.C7["q_both"]
QMIX = r2.C7["qmix"] + " --agent-aux 1.0 --aux-target both"

if __name__ == "__main__":
    os.makedirs(r2.OUT, exist_ok=True)
    r2.write("LB10", "SC10RW", {"qmix_labels": (QMIX, range(770, 780)), "copa_k4": (MAPS + " --z-period 4", range(780, 790)),
                                "command": (MAPS + " --z-discrete 2", range(790, 810))},
             analyse="labels", reference=["C7", "q_both", list(range(70, 100))])
    r2.write("LB12", "SC12RW", {"qmix_labels": (QMIX, range(810, 820)), "command": (MAPS + " --z-discrete 2", range(820, 840))},
             analyse="labels", reference=["C8", "q_both", list(range(100, 120))])
