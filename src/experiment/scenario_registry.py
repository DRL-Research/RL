"""
Stable scenario identifiers for the resubmission evaluation protocol.

Every configuration the env can sample gets a ``scenario_id`` that does not
depend on list position, plus the index the env accepts as
``force_scenario_index``. Split manifests (scripts/make_splits.py) and the eval
job (scripts/eval_job.py) only ever refer to configs through this registry.

Layouts covered so far: ``S`` (single intersection, 3 controlled + 2
background, 18 base × 4 rotations = 72). Roundabout / double intersection are
TODO (their env classes still use the 6-car pools).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, asdict
from typing import List

from src.experiment.scenarios import base_complete_scenarios_3_cars

ROTATIONS = 4
TURN_CODE = {"left": "L", "straight": "S", "right": "R", "same_arm": "U"}


def turn_label(start_lane: tuple, destination: str) -> str:
    """Same convention as scenario_geometry._turn_label (outer arm index arithmetic)."""
    origin = int(start_lane[0][-1])
    diff = (int(destination[-1]) - origin) % 4
    return {2: "straight", 1: "right", 3: "left"}.get(diff, "same_arm")


@dataclass(frozen=True)
class ScenarioConfig:
    layout: str
    scenario_index: int      # value for env config "force_scenario_index"
    base_idx: int
    rotation: int
    turns: str               # per controlled car, in index order, e.g. "RRS"
    turn_combo: str          # order-free multiset, e.g. "RRS" sorted → "RRS"
    offsets: str             # controlled-car spawn offsets, e.g. "0|0|-25"
    n_controlled: int
    n_background: int

    @property
    def scenario_id(self) -> str:
        return f"{self.layout}:{self.base_idx:02d}:r{self.rotation}:{self.turn_combo}"

    def env_seed(self, rep: int) -> int:
        """Paired-design env seed: identical for every method and training seed."""
        return (zlib.crc32(self.scenario_id.encode()) % 10_000_000) * 10 + int(rep)

    def as_row(self) -> dict:
        d = asdict(self)
        d["scenario_id"] = self.scenario_id
        return d


def list_configs(layout: str = "S") -> List[ScenarioConfig]:
    if layout != "S":
        raise NotImplementedError(f"layout {layout!r} not ported to the 3-car protocol yet")
    out = []
    for b, base in enumerate(base_complete_scenarios_3_cars):
        # Turn labels are rotation invariant, so compute them on the base scenario.
        turns = "".join(TURN_CODE[turn_label(lane, dest)] for lane, dest, _ in base["agents"])
        offsets = "|".join(str(off) for _, _, off in base["agents"])
        for r in range(ROTATIONS):
            out.append(ScenarioConfig(
                layout="S",
                # IntersectionEnv builds all_scenarios as [base, rot1, rot2, rot3] per base.
                scenario_index=b * ROTATIONS + r,
                base_idx=b,
                rotation=r,
                turns=turns,
                turn_combo="".join(sorted(turns)),
                offsets=offsets,
                n_controlled=len(base["agents"]),
                n_background=len(base["static"]),
            ))
    return out


def by_id(layout: str = "S") -> dict:
    return {c.scenario_id: c for c in list_configs(layout)}
