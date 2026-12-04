"""E5 rule baselines: reservation logic of the FCFS manager and the fixed-time light."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.baseline.common import N_CTRL, N_SLOTS  # noqa: E402
from src.baseline import fcfs as F  # noqa: E402
from src.baseline.traffic_light import FixedTimeLightPolicy, axis_of, phase_green  # noqa: E402


def make_gs(cars):
    """cars: {slot: (x, y, vx, vy)} in metres / m/s -> normalised Master state."""
    g = np.zeros((N_SLOTS, 5), np.float32)
    for k, (x, y, vx, vy) in cars.items():
        g[k, :4] = (x / 100, y / 100, vx / 20, vy / 20)
    return g.reshape(-1)


ALL = np.ones(N_CTRL, bool)


# ── helpers ──────────────────────────────────────────────────────────────────

def test_overlap_margin():
    assert F.overlaps((0, 2), (1, 3), 0.0)
    assert not F.overlaps((0, 2), (2.5, 3), 0.0)
    assert F.overlaps((0, 2), (2.5, 3), 1.0)        # within the margin
    assert not F.overlaps((5, 6), (0, 2), 1.0)


def test_ray_box_background():
    # straight along -x from x=50 at 10 m/s, box 11: front enters at 3.9 s, rear leaves at (50+11+5)/10
    iv = F.ray_box_interval(np.array([50.0, 2.0]), np.array([-10.0, 0.0]), 11.0)
    assert iv == pytest.approx((3.9, 6.6))
    assert F.ray_box_interval(np.array([50.0, 20.0]), np.array([-10.0, 0.0]), 11.0) is None   # misses
    assert F.ray_box_interval(np.array([-30.0, 2.0]), np.array([-10.0, 0.0]), 11.0) is None   # already left


def test_rollout_go_faster_than_crawl():
    go = F.rollout_times(40.0, 67.0, 10.0, lambda k: +1)
    crawl = F.rollout_times(40.0, 67.0, 10.0, lambda k: -1)
    yld = F.rollout_times(40.0, 67.0, 10.0, lambda k: -1 if k == 0 else +1)
    assert go[0] < yld[0] < crawl[0] and go[1] < yld[1] < crawl[1]
    # crawl tends to 5 m/s: 40 m takes clearly longer than 40/10 = 4 s
    assert crawl[0] > 6.0 and go[0] < 4.0


def test_arm_and_lane():
    assert F.arm_of((50, 2)) == 0 and F.arm_of((-2, 60)) == 1 and F.arm_of((-70, -2)) == 2
    lane, gap = F.same_lane(np.array([50.0, 2.0]), np.array([-10.0, 0.0]), np.array([40.0, 2.0]))
    assert lane and gap == pytest.approx(10.0)


# ── manager ──────────────────────────────────────────────────────────────────

def test_first_come_gets_reservation_later_yields():
    """Two controlled cars from crossing arms with overlapping box slots: the one that
    arrives first is granted, the other yields."""
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    gs = make_gs({0: (40.0, 2.0, -10.0, 0.0),       # east arm, 29 m to the box
                  1: (-2.0, 45.0, 0.0, -10.0)})     # north arm, 34 m to the box
    acts = pol.decide(gs, ALL)
    assert acts[0] == 1 and acts[1] == 0
    assert pol.granted == [0]
    assert pol.last_decision["state"][1] == "yield"


def test_no_conflict_both_go():
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    gs = make_gs({0: (25.0, 2.0, -10.0, 0.0), 1: (-2.0, 95.0, 0.0, -10.0)})   # far apart in time
    assert pol.decide(gs, ALL)[:2] == [1, 1]


def test_same_arm_does_not_conflict_in_table_but_follow_rule_applies():
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    # car 1 right behind car 0 in the same lane and faster -> FOLLOW slows it
    gs = make_gs({0: (30.0, 2.0, -6.0, 0.0), 1: (42.0, 2.0, -12.0, 0.0)})
    acts = pol.decide(gs, ALL)
    assert acts[0] == 1 and acts[1] == 0
    assert pol.last_decision["state"][1] == "granted"   # the table itself granted both


def test_background_has_priority_and_revokes_grant():
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    ctrl = {0: (40.0, 2.0, -10.0, 0.0)}
    assert pol.decide(make_gs(ctrl), ALL)[0] == 1 and pol.granted == [0]
    # a background car (slot N_CTRL) now arrives from the north at the same time: grant revoked
    gs = make_gs({**ctrl, N_CTRL: (-2.0, 40.0, 0.0, -10.0)})
    assert pol.decide(gs, ALL)[0] == 0 and pol.granted == []


def test_inside_box_always_goes_and_blocks_others():
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    gs = make_gs({0: (0.0, 2.0, -10.0, 0.0),        # inside the box
                  1: (-2.0, 13.0, 0.0, -10.0)})     # about to enter from the north
    acts = pol.decide(gs, ALL)
    assert acts[0] == 1 and acts[1] == 0


def test_rear_rule_overrides_yield():
    pol = F.FCFSReservationPolicy(margin=0.5, box=11.0)
    gs = make_gs({0: (40.0, 2.0, -10.0, 0.0), 1: (-2.0, 45.0, 0.0, -10.0),
                  N_CTRL: (-2.0, 60.0, 0.0, -10.0)})   # background closing behind car 1, 15 m back
    acts = pol.decide(gs, ALL)
    assert acts[1] == 1


def test_inactive_cars_ignored_and_reset():
    pol = F.FCFSReservationPolicy()
    gs = make_gs({0: (40.0, 2.0, -10.0, 0.0)})
    active = np.array([True] + [False] * (N_CTRL - 1))
    assert pol.decide(gs, active)[0] == 1
    pol.episode_reset()
    assert pol.granted == [] and pol.arm == {}


# ── traffic light ────────────────────────────────────────────────────────────

def test_phase_schedule():
    assert phase_green(0, 10, 0.5) == (0, 5.0)
    assert phase_green(6, 10, 0.5) == (1, 4.0)
    assert phase_green(10, 10, 0.3) == (0, 3.0)
    assert axis_of((2, 50)) == 0 and axis_of((50, 2)) == 1


def test_light_red_slows_green_goes():
    pol = FixedTimeLightPolicy(cycle=20, split=0.5)
    gs = make_gs({0: (-2.0, 20.0, 0.0, -10.0),      # N arm, green at t = 0, enters in < 1 s
                  1: (20.0, 2.0, -10.0, 0.0)})      # E arm, red at t = 0
    acts = pol.decide(gs, ALL)
    assert acts[0] == 1 and acts[1] == 0
    assert pol.t == 1
    pol.episode_reset()
    assert pol.t == 0
