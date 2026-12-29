





# ──────────────────────────────────────────────────────────────────────────────
# 6-car scenarios (no static vehicles).
# Agents 0-2 → Local Master 1 | Agents 3-5 → Local Master 2
#
# Lane convention: o0=south, o1=west, o2=north, o3=east (approaches)
# offset: positive → closer to intersection (s = BASE_LONG(40) + offset)
# Same-lane pairs always have ≥25 unit gap to guarantee safe separation.
# ──────────────────────────────────────────────────────────────────────────────

# Scenario indices (0-99) that are structurally near-impossible to solve:
# even with a diverse mixed policy (some SLOW, some FAST, some RANDOM),
# these scenarios crashed ≥70% of the time — meaning the timing window is
# too tight for RL to reliably learn coordination.
# Empirically determined by audit_scenarios.py (April 2026).
#
# 1 truly unavoidable (≥93%): [6]
# 20 very hard (70-93%): [1,2,3,5,7,13,14,15,16,18,21,25,27,37,67,71,73,74,75,81]
EXCLUDED_SCENARIO_INDICES = frozenset([
    6,                                   # truly unavoidable (93%+)
    1, 2, 3, 5, 7,                       # base 0 (rots 1-3) & base 1 (rots 1,3)
    13, 14, 15,                          # base 3 (rots 1-3)
    16, 18,                              # base 4 (rots 0,2)
    21,                                  # base 5 (rot 1)
    25, 27,                              # base 6 (rots 1,3)
    37,                                  # base 9 (rot 1)
    67,                                  # base 16 (rot 3)
    71,                                  # base 17 (rot 3)
    73, 74, 75,                          # base 18 (rots 1-3)
    81,                                  # base 20 (rot 1)
])
# After exclusion: 79 scenarios remain for training.

# ── Held-out test scenarios (never seen during training) ──────────────────────
# 5 scenarios spread across different base configurations, all verified safe
# (not in EXCLUDED_SCENARIO_INDICES). Used for final evaluation after training.
HELD_OUT_SCENARIO_INDICES = frozenset([
    4,    # base 1,  rot 0
    11,   # base 2,  rot 3
    24,   # base 6,  rot 0
    50,   # base 12, rot 2
    88,   # base 22, rot 0
])

base_complete_scenarios_6_cars = [
    # S1: All-four cross + 2 right turns (staggered, safe)
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o0', 'ir0', 0), "o1", -30), (('o1', 'ir1', 0), "o2", -30),
    ], "static": []},
    # S2: All-four cross + 2 right turns (different pair)
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o2', 'ir2', 0), "o3", -30), (('o3', 'ir3', 0), "o0", -30),
    ], "static": []},
    # S3: All left turns + 2 straight (staggered)
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o1", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o0', 'ir0', 0), "o2", -30), (('o2', 'ir2', 0), "o0", -30),
    ], "static": []},
    # S4: All right turns + 2 extra straight
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o2", 0),   (('o2', 'ir2', 0), "o3", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o0', 'ir0', 0), "o2", -30), (('o3', 'ir3', 0), "o2", -30),
    ], "static": []},
    # S5: Mixed turns
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o3", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o1', 'ir1', 0), "o3", -30), (('o3', 'ir3', 0), "o2", -30),
    ], "static": []},
    # S6: Mixed left + straight extra
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o2', 'ir2', 0), "o1", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o0', 'ir0', 0), "o1", -30), (('o2', 'ir2', 0), "o0", -30),
    ], "static": []},
    # S7: Two cars per lane (front+back) on two lanes + two on separate lanes
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o0', 'ir0', 0), "o1", 25),  (('o2', 'ir2', 0), "o0", 0),
        (('o2', 'ir2', 0), "o3", 25),  (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
    ], "static": []},
    # S8: All-four cross + N/E stagger
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o1', 'ir1', 0), "o0", -25), (('o3', 'ir3', 0), "o2", -25),
    ], "static": []},
    # S9: Mixed straight+right + stagger
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o3", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o0', 'ir0', 0), "o2", -25), (('o2', 'ir2', 0), "o0", -25),
    ], "static": []},
    # S10: Left+straight combos
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o1', 'ir1', 0), "o0", -30), (('o2', 'ir2', 0), "o1", -30),
    ], "static": []},
    # S11: Platooning pattern (two groups in convoy)
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o0', 'ir0', 0), "o3", -30), (('o2', 'ir2', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", -30), (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
    ], "static": []},
    # S12: E-W corridor + N-S corridor + extras
    {"agents": [
        (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),   (('o0', 'ir0', 0), "o2", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o1', 'ir1', 0), "o2", -25), (('o3', 'ir3', 0), "o0", -25),
    ], "static": []},
    # S13: Two convoys on perpendicular lanes
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o0', 'ir0', 0), "o3", 25),  (('o2', 'ir2', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", 25),  (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
    ], "static": []},
    # S14: Back-pairs on two approaches
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o0', 'ir0', 0), "o3", -25), (('o1', 'ir1', 0), "o3", 0),
        (('o1', 'ir1', 0), "o0", -25), (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
    ], "static": []},
    # S15: Back-pairs on N and E
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", -25), (('o3', 'ir3', 0), "o1", 0),   (('o3', 'ir3', 0), "o2", -25),
    ], "static": []},
    # S16: Left-turn focus
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o0', 'ir0', 0), "o2", -30), (('o1', 'ir1', 0), "o3", -30),
    ], "static": []},
    # S17: Right-turn focus + left stagger
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o2", 0),   (('o2', 'ir2', 0), "o3", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o0', 'ir0', 0), "o3", -25), (('o2', 'ir2', 0), "o1", -25),
    ], "static": []},
    # S18: Three converging to north
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o2", 0),   (('o3', 'ir3', 0), "o2", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o2', 'ir2', 0), "o3", -30), (('o3', 'ir3', 0), "o1", -30),
    ], "static": []},
    # S19: Convoy on S+W, singles elsewhere
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o0', 'ir0', 0), "o1", -30),
        (('o1', 'ir1', 0), "o2", -30), (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
    ], "static": []},
    # S20: Criss-cross left+right
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", -25), (('o3', 'ir3', 0), "o1", -25),
    ], "static": []},
    # S21: Mixed all directions + straight stagger
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o1", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o0', 'ir0', 0), "o2", -30), (('o2', 'ir2', 0), "o0", -30),
    ], "static": []},
    # S22: All left turns + stagger
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o2", 0),   (('o2', 'ir2', 0), "o1", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o0', 'ir0', 0), "o1", -25), (('o2', 'ir2', 0), "o3", -25),
    ], "static": []},
    # S23: Close-front convoy (offset +25) + opposites
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o0', 'ir0', 0), "o2", 25),  (('o3', 'ir3', 0), "o1", 25),
    ], "static": []},
    # S24: Left+right mix + stagger on N+E
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o1", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o0', 'ir0', 0), "o2", -30), (('o2', 'ir2', 0), "o0", -30),
    ], "static": []},
    # S25: Diverse mixed destinations
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o3", 0),
        (('o3', 'ir3', 0), "o1", 0),   (('o0', 'ir0', 0), "o1", -30), (('o2', 'ir2', 0), "o3", -30),
    ], "static": []},
]

base_complete_scenarios_3_cars = [
    # Scenario 0: Heavy north-south flow
    # {
    #     "agents": [
    #         (('o0', 'ir0', 0), "o2", 0),
    #         (('o1', 'ir1', 0), "o3", 0),
    #         (('o0', 'ir0', 0), "o2", -50)  # Moved from static
    #     ],
    #     "static": [
    #         (('o2', 'ir2', 0), "o0", -35),
    #         (('o0', 'ir0', 0), "o1", -70)
    #     ]
    # },
    # Scenario 1: All cars turning right
    {
        "agents": [
            (('o0', 'ir0', 0), "o1", 0),
            (('o1', 'ir1', 0), "o2", 0),
            (('o2', 'ir2', 0), "o3", -25)
        ],
        "static": [
            (('o3', 'ir3', 0), "o0", -35),
            (('o0', 'ir0', 0), "o1", -15)
        ]
    },
    # Scenario 2: Crossing patterns
    # {
    #     "agents": [
    #         (('o0', 'ir0', 0), "o3", 0),
    #         (('o2', 'ir2', 0), "o1", 0),
    #         (('o1', 'ir1', 0), "o0", -20)
    #     ],
    #     "static": [
    #         (('o3', 'ir3', 0), "o2", -30),
    #         (('o0', 'ir0', 0), "o2", -40)
    #     ]
    # },
    # Scenario 3: East-west corridor
    {
        "agents": [
            (('o1', 'ir1', 0), "o3", 0),
            (('o3', 'ir3', 0), "o1", 0),
            (('o1', 'ir1', 0), "o3", -30)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -25),
            (('o2', 'ir2', 0), "o1", -35)
        ]
    },
    # Scenario 4: Complex multi-direction
    {
        "agents": [
            (('o2', 'ir2', 0), "o0", 0),
            (('o1', 'ir1', 0), "o2", 0),
            (('o0', 'ir0', 0), "o3", -45)
        ],
        "static": [
            (('o1', 'ir1', 0), "o2", -30),
            (('o2', 'ir2', 0), "o0", -20)
        ]
    },
    # Scenario 5: Same origin dispersal
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o0', 'ir0', 0), "o1", 20),
            (('o0', 'ir0', 0), "o2", -50)
        ],
        "static": [
            (('o1', 'ir1', 0), "o3", -30),
            (('o2', 'ir2', 0), "o0", -25)
        ]
    },
    # Scenario 6: Convergence to same destination
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o1', 'ir1', 0), "o2", 0),
            (('o3', 'ir3', 0), "o2", -40)
        ],
        "static": [
            (('o2', 'ir2', 0), "o1", -30),
            (('o0', 'ir0', 0), "o3", -50)
        ]
    },
    # Scenario 7: Minimum conflict scenario
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o2', 'ir2', 0), "o0", 0),
            (('o1', 'ir1', 0), "o3", -40)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -35),
            (('o0', 'ir0', 0), "o1", -60)
        ]
    },
    # Scenario 8: Rush hour challenge
    {
        "agents": [
            (('o3', 'ir3', 0), "o1", 0),
            (('o0', 'ir0', 0), "o2", 0),
            (('o1', 'ir1', 0), "o3", -20)
        ],
        "static": [
            (('o2', 'ir2', 0), "o0", -15),
            (('o3', 'ir3', 0), "o2", -45)
        ]
    },
    # Scenario 13: Complex intersection
    {
        "agents": [
            (('o0', 'ir0', 0), "o1", 0),
            (('o3', 'ir3', 0), "o0", 0),
            (('o1', 'ir1', 0), "o2", -25)
        ],
        "static": [
            (('o2', 'ir2', 0), "o3", -30),
            (('o0', 'ir0', 0), "o3", -60)
        ]
    },
    # Scenario 14: Parallel lanes
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o0', 'ir0', 0), "o2", -30),
            (('o2', 'ir2', 0), "o0", -60)
        ],
        "static": [
            (('o1', 'ir1', 0), "o3", -55),
            (('o3', 'ir3', 0), "o1", -65)
        ]
    },
    # Scenario 15: Cross traffic
    {
        "agents": [
            (('o1', 'ir1', 0), "o3", 0),
            (('o2', 'ir2', 0), "o0", 0),
            (('o0', 'ir0', 0), "o2", -30)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -25),
            (('o1', 'ir1', 0), "o0", -50)
        ]
    },
    # Scenario 16: Left turn conflict
    {
        "agents": [
            (('o0', 'ir0', 0), "o3", 0),
            (('o1', 'ir1', 0), "o0", 0),
            (('o2', 'ir2', 0), "o1", -35)
        ],
        "static": [
            (('o3', 'ir3', 0), "o2", -40),
            (('o0', 'ir0', 0), "o1", -55)
        ]
    },
    # Scenario 17: Right turn priority
    {
        "agents": [
            (('o0', 'ir0', 0), "o1", 0),
            (('o2', 'ir2', 0), "o3", 0),
            (('o1', 'ir1', 0), "o2", -50)
        ],
        "static": [
            (('o3', 'ir3', 0), "o0", -55),
            (('o0', 'ir0', 0), "o2", -55)
        ]
    },
    # Scenario 18: Staggered timing
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o1', 'ir1', 0), "o3", -40),
            (('o2', 'ir2', 0), "o0", -50)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -35),
            (('o0', 'ir0', 0), "o1", -20)
        ]
    },
    # Scenario 20: Opposite directions
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o2', 'ir2', 0), "o0", 0),
            (('o1', 'ir1', 0), "o3", -30)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -35),
            (('o0', 'ir0', 0), "o1", -10)
        ]
    },
    # Scenario 21: Diagonal crossing
    {
        "agents": [
            (('o0', 'ir0', 0), "o3", 0),
            (('o1', 'ir1', 0), "o2", 0),
            (('o2', 'ir2', 0), "o1", -25)
        ],
        "static": [
            (('o3', 'ir3', 0), "o0", -30),
            (('o0', 'ir0', 0), "o2", -35)
        ]
    },
    # Scenario 22: Sequential turns
    {
        "agents": [
            (('o0', 'ir0', 0), "o1", 0),
            (('o1', 'ir1', 0), "o2", 0),
            (('o2', 'ir2', 0), "o3", -50)
        ],
        "static": [
            (('o3', 'ir3', 0), "o0", -55),
            (('o0', 'ir0', 0), "o3", -65)
        ]
    },
    # Scenario 23: Wide spacing
    {
        "agents": [
            (('o0', 'ir0', 0), "o2", 0),
            (('o1', 'ir1', 0), "o3", 50),
            (('o2', 'ir2', 0), "o0", -60)
        ],
        "static": [
            (('o3', 'ir3', 0), "o1", -45),
            (('o0', 'ir0', 0), "o1", -75)
        ]
    },
    # Scenario 24: Mixed patterns
    {
        "agents": [
            (('o2', 'ir2', 0), "o3", 0),
            (('o3', 'ir3', 0), "o2", 15),
            (('o0', 'ir0', 0), "o1", -30)
        ],
        "static": [
            (('o1', 'ir1', 0), "o0", -35),
            (('o2', 'ir2', 0), "o0", -50)
        ]
    }
]


# ── Layout "SC": conflict-requiring 3-car pool (scenario_set "3_cars_conflict") ──
# Same structure as base_complete_scenarios_3_cars (3 controlled + 2 constant-speed
# background cars, ×4 rotations in IntersectionEnv), but every template was
# generated and filtered by scripts/build_conflict_pool.py so that always-go
# crashes, always-yield fails, and at least 3 open-loop delay plans (vehicle i
# yields k_i in {0,1,2,3,4,6} steps, then goes) succeed. Per-template statistics
# (successful plans, best plan, team time) are in eval_manifests/SC/pool_build.json.
# Background cars drive straight through (kinematic Vehicle, route unused), so
# their destination is written as the straight-through exit.
# DO NOT EDIT BY HAND: regenerate with the script (scenario ids depend on order).
conflict_scenarios_3_cars = [
    # SC:00  LLL (LLL)  cc_conflict=True  delay plans solving it (r0/r1): 92/216 best (1, 0, 0) T=8 / 92/216 best (1, 0, 0) T=8
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -5), (('o1', 'ir1', 0), 'o0', -15), (('o2', 'ir2', 0), 'o1', -35)],
        "static": [(('o2', 'ir2', 0), 'o0', -60), (('o1', 'ir1', 0), 'o3', -50)],
    },
    # SC:01  LLL (LLL)  cc_conflict=True  delay plans solving it (r0/r1): 35/216 best (1, 0, 0) T=7 / 28/216 best (1, 0, 0) T=7
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -20), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o0', -5)],
        "static": [(('o3', 'ir3', 0), 'o1', -30), (('o1', 'ir1', 0), 'o3', -20)],
    },
    # SC:02  LLR (LLR)  cc_conflict=True  delay plans solving it (r0/r1): 42/216 best (0, 1, 0) T=7 / 36/216 best (0, 1, 0) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -10), (('o2', 'ir2', 0), 'o3', -30)],
        "static": [(('o0', 'ir0', 0), 'o2', -20), (('o3', 'ir3', 0), 'o1', -30)],
    },
    # SC:03  LRL (LLR)  cc_conflict=True  delay plans solving it (r0/r1): 44/216 best (1, 0, 0) T=7 / 36/216 best (1, 0, 0) T=7
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -20), (('o0', 'ir0', 0), 'o3', 0)],
        "static": [(('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o0', -40)],
    },
    # SC:04  SLL (LLS)  cc_conflict=True  delay plans solving it (r0/r1): 51/216 best (0, 0, 1) T=7 / 66/216 best (0, 0, 1) T=7
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -30), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -15)],
        "static": [(('o0', 'ir0', 0), 'o2', -50), (('o2', 'ir2', 0), 'o0', -30)],
    },
    # SC:05  SLL (LLS)  cc_conflict=True  delay plans solving it (r0/r1): 48/216 best (0, 1, 0) T=7 / 48/216 best (0, 1, 0) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -30), (('o3', 'ir3', 0), 'o2', -15), (('o1', 'ir1', 0), 'o0', -5)],
        "static": [(('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -50)],
    },
    # SC:06  RRL (LRR)  cc_conflict=True  delay plans solving it (r0/r1): 36/216 best (0, 0, 1) T=8 / 30/216 best (0, 0, 1) T=8
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -10), (('o2', 'ir2', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', -35)],
        "static": [(('o1', 'ir1', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -30)],
    },
    # SC:07  RLR (LRR)  cc_conflict=True  delay plans solving it (r0/r1): 50/216 best (0, 1, 0) T=7 / 50/216 best (0, 1, 0) T=7
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -40), (('o2', 'ir2', 0), 'o1', -10), (('o1', 'ir1', 0), 'o2', -25)],
        "static": [(('o2', 'ir2', 0), 'o0', -60), (('o1', 'ir1', 0), 'o3', -40)],
    },
    # SC:08  RSL (LRS)  cc_conflict=True  delay plans solving it (r0/r1): 54/216 best (0, 0, 1) T=7 / 45/216 best (0, 0, 1) T=7
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -35), (('o0', 'ir0', 0), 'o2', -25), (('o2', 'ir2', 0), 'o1', -10)],
        "static": [(('o2', 'ir2', 0), 'o0', -40), (('o1', 'ir1', 0), 'o3', -50)],
    },
    # SC:09  LRS (LRS)  cc_conflict=True  delay plans solving it (r0/r1): 34/216 best (0, 1, 0) T=8 / 29/216 best (0, 1, 0) T=8
    {
        "agents": [(('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o1', -20), (('o1', 'ir1', 0), 'o3', -35)],
        "static": [(('o3', 'ir3', 0), 'o1', -20), (('o1', 'ir1', 0), 'o3', -50)],
    },
    # SC:10  LSS (LSS)  cc_conflict=True  delay plans solving it (r0/r1): 36/216 best (1, 0, 0) T=7 / 36/216 best (1, 0, 0) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o2', -5), (('o1', 'ir1', 0), 'o3', -30)],
        "static": [(('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o0', -40)],
    },
    # SC:11  SSL (LSS)  cc_conflict=True  delay plans solving it (r0/r1): 53/216 best (0, 0, 1) T=7 / 44/216 best (0, 0, 1) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -40), (('o2', 'ir2', 0), 'o0', 0), (('o3', 'ir3', 0), 'o2', -20)],
        "static": [(('o0', 'ir0', 0), 'o2', -50), (('o3', 'ir3', 0), 'o1', -40)],
    },
    # SC:12  RRR (RRR)  cc_conflict=True  delay plans solving it (r0/r1): 88/216 best (1, 0, 0) T=8 / 87/216 best (1, 0, 0) T=8
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o0', 'ir0', 0), 'o1', -5), (('o3', 'ir3', 0), 'o0', -35)],
        "static": [(('o3', 'ir3', 0), 'o1', -60), (('o1', 'ir1', 0), 'o3', -30)],
    },
    # SC:13  RRR (RRR)  cc_conflict=False  delay plans solving it (r0/r1): 36/216 best (0, 0, 1) T=9 / 29/216 best (0, 0, 1) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o3', -25)],
        "static": [(('o1', 'ir1', 0), 'o3', -30), (('o2', 'ir2', 0), 'o0', -10)],
    },
    # SC:14  SRR (RRS)  cc_conflict=True  delay plans solving it (r0/r1): 30/216 best (0, 0, 1) T=7 / 40/216 best (0, 0, 1) T=7
    {
        "agents": [(('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o0', -30), (('o0', 'ir0', 0), 'o1', -10)],
        "static": [(('o3', 'ir3', 0), 'o1', -60), (('o0', 'ir0', 0), 'o2', -30)],
    },
    # SC:15  RRS (RRS)  cc_conflict=True  delay plans solving it (r0/r1): 31/216 best (0, 0, 1) T=7 / 49/216 best (0, 0, 1) T=7
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -15), (('o1', 'ir1', 0), 'o3', -5)],
        "static": [(('o2', 'ir2', 0), 'o0', -60), (('o0', 'ir0', 0), 'o2', -30)],
    },
    # SC:16  SSR (RSS)  cc_conflict=True  delay plans solving it (r0/r1): 45/216 best (0, 0, 1) T=7 / 46/216 best (0, 0, 1) T=7
    {
        "agents": [(('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -25), (('o2', 'ir2', 0), 'o3', -10)],
        "static": [(('o0', 'ir0', 0), 'o2', -60), (('o0', 'ir0', 0), 'o2', -40)],
    },
    # SC:17  SSS (SSS)  cc_conflict=False  delay plans solving it (r0/r1): 55/216 best (0, 4, 0) T=13 / 42/216 best (1, 0, 0) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -35), (('o3', 'ir3', 0), 'o1', -25), (('o2', 'ir2', 0), 'o0', -25)],
        "static": [(('o0', 'ir0', 0), 'o2', -10), (('o3', 'ir3', 0), 'o1', -10)],
    },
]


# Layouts "SC4" (4 controlled + 2 background, scenario_set "4_cars_conflict") and
# "SC6" (6 controlled, no background, scenario_set "6_cars_conflict"): conflict-
# requiring pools built by scripts/build_conflict_pool_n.py with the SC selection
# rule, but the delay-plan search uses a fixed seeded subset of the k-grid^N plans.
# Per-template statistics are in eval_manifests/SC4|SC6/pool_build.json.
# DO NOT EDIT BY HAND: regenerate with the script (scenario ids depend on order).
conflict_scenarios_4_cars = [
    # SC4:00  LLLL (LLLL)  cc_conflict=True  delay plans solving it (r0/r1): 79/200 best (0, 0, 2, 0) T=8 / 79/200 best (0, 0, 2, 0) T=8
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -35)],
        "static": [(('o1', 'ir1', 0), 'o3', -60), (('o3', 'ir3', 0), 'o1', -50)],
    },
    # SC4:01  LLLL (LLLL)  cc_conflict=True  delay plans solving it (r0/r1): 33/200 best (1, 0, 0, 0) T=7 / 31/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -10), (('o2', 'ir2', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', -35)],
        "static": [(('o2', 'ir2', 0), 'o0', -30), (('o2', 'ir2', 0), 'o0', -50)],
    },
    # SC4:02  LLRL (LLLR)  cc_conflict=True  delay plans solving it (r0/r1): 51/200 best (1, 0, 0, 0) T=8 / 43/200 best (1, 0, 0, 0) T=8
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -25), (('o3', 'ir3', 0), 'o2', -15), (('o0', 'ir0', 0), 'o1', -40), (('o1', 'ir1', 0), 'o0', -10)],
        "static": [(('o3', 'ir3', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', -60)],
    },
    # SC4:03  LRLL (LLLR)  cc_conflict=True  delay plans solving it (r0/r1): 29/200 best (1, 0, 0, 0) T=7 / 51/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -5)],
        "static": [(('o1', 'ir1', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -50)],
    },
    # SC4:04  LSLL (LLLS)  cc_conflict=True  delay plans solving it (r0/r1): 26/200 best (1, 0, 0, 0) T=7 / 26/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -20), (('o0', 'ir0', 0), 'o2', -5), (('o3', 'ir3', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -20)],
        "static": [(('o0', 'ir0', 0), 'o2', -60), (('o0', 'ir0', 0), 'o2', -40)],
    },
    # SC4:05  LSLL (LLLS)  cc_conflict=True  delay plans solving it (r0/r1): 45/200 best (0, 0, 2, 0) T=9 / 45/200 best (0, 0, 2, 0) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -5), (('o1', 'ir1', 0), 'o3', -35), (('o0', 'ir0', 0), 'o3', -30), (('o1', 'ir1', 0), 'o0', -20)],
        "static": [(('o3', 'ir3', 0), 'o1', -20), (('o3', 'ir3', 0), 'o1', -50)],
    },
    # SC4:06  LLRR (LLRR)  cc_conflict=True  delay plans solving it (r0/r1): 52/200 best (1, 0, 0, 0) T=8 / 39/200 best (1, 0, 0, 0) T=8
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -25), (('o1', 'ir1', 0), 'o0', -15), (('o2', 'ir2', 0), 'o3', -15), (('o0', 'ir0', 0), 'o1', -40)],
        "static": [(('o2', 'ir2', 0), 'o0', -60), (('o1', 'ir1', 0), 'o3', -40)],
    },
    # SC4:07  LRLR (LLRR)  cc_conflict=True  delay plans solving it (r0/r1): 38/200 best (0, 1, 1, 1) T=10 / 39/200 best (0, 1, 1, 1) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o0', -40), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -10)],
        "static": [(('o3', 'ir3', 0), 'o1', -20), (('o2', 'ir2', 0), 'o0', -60)],
    },
    # SC4:08  LSLR (LLRS)  cc_conflict=True  delay plans solving it (r0/r1): 48/200 best (1, 0, 0, 0) T=7 / 47/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -10), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -20), (('o0', 'ir0', 0), 'o1', -5)],
        "static": [(('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -40)],
    },
    # SC4:09  LSLR (LLRS)  cc_conflict=True  delay plans solving it (r0/r1): 26/200 best (1, 0, 0, 0) T=7 / 41/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o1', -10), (('o0', 'ir0', 0), 'o1', -20)],
        "static": [(('o2', 'ir2', 0), 'o0', -30), (('o0', 'ir0', 0), 'o2', -60)],
    },
    # SC4:10  SLSL (LLSS)  cc_conflict=True  delay plans solving it (r0/r1): 56/200 best (1, 0, 0, 0) T=8 / 35/200 best (1, 0, 0, 0) T=8
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -25), (('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o0', -40), (('o3', 'ir3', 0), 'o2', -25)],
        "static": [(('o1', 'ir1', 0), 'o3', -20), (('o3', 'ir3', 0), 'o1', -40)],
    },
    # SC4:11  LSSL (LLSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/200 best (1, 0, 0, 0) T=7 / 18/200 best (1, 0, 0, 0) T=7
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -10), (('o1', 'ir1', 0), 'o3', -30), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o3', -20)],
        "static": [(('o1', 'ir1', 0), 'o3', -50), (('o0', 'ir0', 0), 'o2', -40)],
    },
    # SC4:12  RLRR (LRRR)  cc_conflict=False  delay plans solving it (r0/r1): 32/200 best (1, 0, 0, 0) T=10 / 40/200 best (0, 1, 1, 1) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -15), (('o1', 'ir1', 0), 'o0', -30), (('o2', 'ir2', 0), 'o3', -40), (('o0', 'ir0', 0), 'o1', -10)],
        "static": [(('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -10)],
    },
    # SC4:13  LRRR (LRRR)  cc_conflict=True  delay plans solving it (r0/r1): 43/200 best (0, 1, 1, 1) T=10 / 50/200 best (0, 1, 1, 1) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -15), (('o2', 'ir2', 0), 'o3', -40), (('o2', 'ir2', 0), 'o3', -25), (('o0', 'ir0', 0), 'o1', -20)],
        "static": [(('o2', 'ir2', 0), 'o0', -10), (('o0', 'ir0', 0), 'o2', -60)],
    },
    # SC4:14  SRLR (LRRS)  cc_conflict=True  delay plans solving it (r0/r1): 46/200 best (2, 0, 1, 0) T=8 / 24/200 best (2, 0, 1, 0) T=8
    {
        "agents": [(('o3', 'ir3', 0), 'o1', 0), (('o2', 'ir2', 0), 'o3', -10), (('o1', 'ir1', 0), 'o0', -5), (('o0', 'ir0', 0), 'o1', -20)],
        "static": [(('o3', 'ir3', 0), 'o1', -50), (('o1', 'ir1', 0), 'o3', -20)],
    },
    # SC4:15  LRSS (LRSS)  cc_conflict=True  delay plans solving it (r0/r1): 43/200 best (0, 1, 3, 0) T=12 / 49/200 best (1, 0, 0, 0) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o0', -25), (('o1', 'ir1', 0), 'o3', -10)],
        "static": [(('o3', 'ir3', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', -10)],
    },
    # SC4:16  RRRR (RRRR)  cc_conflict=True  delay plans solving it (r0/r1): 23/200 best (0, 0, 2, 0) T=8 / 40/200 best (0, 0, 2, 0) T=8
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -40), (('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o2', -5), (('o2', 'ir2', 0), 'o3', -5)],
        "static": [(('o2', 'ir2', 0), 'o0', -50), (('o1', 'ir1', 0), 'o3', -40)],
    },
    # SC4:17  RRRS (RRRS)  cc_conflict=True  delay plans solving it (r0/r1): 11/200 best (0, 1, 1, 1) T=8 / 13/200 best (0, 1, 1, 1) T=8
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -15), (('o3', 'ir3', 0), 'o0', -40), (('o2', 'ir2', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -30)],
        "static": [(('o2', 'ir2', 0), 'o0', -20), (('o3', 'ir3', 0), 'o1', -60)],
    },
    # SC4:18  RSRS (RRSS)  cc_conflict=True  delay plans solving it (r0/r1): 29/200 best (0, 3, 0, 0) T=9 / 35/200 best (0, 3, 0, 0) T=9
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -10), (('o1', 'ir1', 0), 'o2', -20), (('o2', 'ir2', 0), 'o0', -35)],
        "static": [(('o2', 'ir2', 0), 'o0', -60), (('o1', 'ir1', 0), 'o3', -60)],
    },
    # SC4:19  SSSR (RSSS)  cc_conflict=False  delay plans solving it (r0/r1): 87/200 best (0, 1, 1, 1) T=9 / 62/200 best (0, 1, 1, 1) T=9
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -15), (('o1', 'ir1', 0), 'o3', -35), (('o1', 'ir1', 0), 'o3', -10), (('o3', 'ir3', 0), 'o0', -25)],
        "static": [(('o3', 'ir3', 0), 'o1', -10), (('o2', 'ir2', 0), 'o0', -60)],
    },
]

conflict_scenarios_6_cars = [
    # SC6:00  LRLSLL (LLLLRS)  cc_conflict=True  delay plans solving it (r0/r1): 133/200 best (2, 0, 1, 1, 0, 0) T=8 / 125/200 best (2, 0, 1, 1, 0, 0) T=8
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o2', -5), (('o3', 'ir3', 0), 'o2', -35), (('o3', 'ir3', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -25)],
        "static": [],
    },
    # SC6:01  SLLLLR (LLLLRS)  cc_conflict=True  delay plans solving it (r0/r1): 135/200 best (0, 0, 1, 0, 4, 1) T=10 / 136/200 best (0, 0, 1, 0, 4, 1) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', -40), (('o2', 'ir2', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', -25), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o3', -35)],
        "static": [],
    },
    # SC6:02  LLLSLS (LLLLSS)  cc_conflict=True  delay plans solving it (r0/r1): 137/200 best (1, 1, 3, 1, 0, 2) T=9 / 136/200 best (1, 1, 3, 1, 0, 2) T=9
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', -25), (('o2', 'ir2', 0), 'o1', -5), (('o0', 'ir0', 0), 'o2', -40), (('o3', 'ir3', 0), 'o2', -40), (('o1', 'ir1', 0), 'o3', -40)],
        "static": [],
    },
    # SC6:03  LLSSLL (LLLLSS)  cc_conflict=True  delay plans solving it (r0/r1): 146/200 best (2, 0, 1, 1, 0, 0) T=9 / 143/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o0', 0), (('o1', 'ir1', 0), 'o3', -5), (('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o3', -40)],
        "static": [],
    },
    # SC6:04  LRRLLR (LLLRRR)  cc_conflict=True  delay plans solving it (r0/r1): 116/200 best (2, 0, 1, 1, 0, 0) T=9 / 145/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o3', -5), (('o0', 'ir0', 0), 'o1', -35), (('o0', 'ir0', 0), 'o3', 0), (('o3', 'ir3', 0), 'o2', -40), (('o3', 'ir3', 0), 'o0', -20)],
        "static": [],
    },
    # SC6:05  LRLRRL (LLLRRR)  cc_conflict=True  delay plans solving it (r0/r1): 123/200 best (3, 4, 1, 0, 1, 0) T=9 / 127/200 best (3, 4, 1, 0, 1, 0) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -5), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -20), (('o1', 'ir1', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -40)],
        "static": [],
    },
    # SC6:06  RSLLRL (LLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 119/200 best (0, 3, 0, 1, 1, 2) T=10 / 131/200 best (0, 3, 0, 1, 1, 2) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -30), (('o0', 'ir0', 0), 'o3', -25), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o3', -15), (('o1', 'ir1', 0), 'o0', -25)],
        "static": [],
    },
    # SC6:07  LRLSLR (LLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 141/200 best (2, 0, 1, 1, 0, 0) T=9 / 141/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -15), (('o3', 'ir3', 0), 'o0', -30), (('o2', 'ir2', 0), 'o1', -30), (('o1', 'ir1', 0), 'o3', -15), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -15)],
        "static": [],
    },
    # SC6:08  LSLLRS (LLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 109/200 best (2, 0, 1, 1, 0, 0) T=9 / 131/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o1', -35), (('o2', 'ir2', 0), 'o1', -20), (('o0', 'ir0', 0), 'o1', 0), (('o1', 'ir1', 0), 'o3', -15)],
        "static": [],
    },
    # SC6:09  LSSLLR (LLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 140/200 best (0, 0, 1, 0, 4, 1) T=10 / 138/200 best (0, 0, 1, 0, 4, 1) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -5), (('o1', 'ir1', 0), 'o3', 0), (('o1', 'ir1', 0), 'o3', -35), (('o0', 'ir0', 0), 'o3', -30), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o0', -5)],
        "static": [],
    },
    # SC6:10  RSLRLR (LLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 102/200 best (2, 0, 1, 1, 0, 0) T=10 / 87/200 best (0, 4, 0, 3, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -40), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', -40)],
        "static": [],
    },
    # SC6:11  RLSLRR (LLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 130/200 best (2, 0, 1, 1, 0, 0) T=9 / 110/200 best (1, 2, 0, 1, 1, 1) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o0', 'ir0', 0), 'o3', -15), (('o2', 'ir2', 0), 'o0', -5), (('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o1', -35), (('o2', 'ir2', 0), 'o3', -20)],
        "static": [],
    },
    # SC6:12  SLRSRL (LLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 148/200 best (0, 0, 1, 0, 4, 1) T=10 / 134/200 best (3, 3, 0, 1, 0, 0) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -25), (('o0', 'ir0', 0), 'o3', -30), (('o0', 'ir0', 0), 'o1', -15), (('o2', 'ir2', 0), 'o0', -10), (('o3', 'ir3', 0), 'o0', -5), (('o1', 'ir1', 0), 'o0', -40)],
        "static": [],
    },
    # SC6:13  LRSSSL (LLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 103/200 best (2, 0, 1, 1, 0, 0) T=9 / 114/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -20), (('o0', 'ir0', 0), 'o1', -40), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -35), (('o3', 'ir3', 0), 'o1', 0), (('o1', 'ir1', 0), 'o0', -35)],
        "static": [],
    },
    # SC6:14  RLSRRR (LRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 145/200 best (1, 4, 2, 0, 1, 0) T=10 / 148/200 best (1, 4, 2, 0, 1, 0) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -20), (('o3', 'ir3', 0), 'o2', -15), (('o3', 'ir3', 0), 'o1', -35), (('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o3', -35)],
        "static": [],
    },
    # SC6:15  RSSLRR (LRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 131/200 best (2, 0, 1, 1, 0, 0) T=9 / 134/200 best (2, 0, 1, 1, 0, 0) T=9
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', -15), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -25), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o2', -30)],
        "static": [],
    },
    # SC6:16  LRSSSS (LRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 125/200 best (2, 0, 1, 1, 0, 0) T=10 / 137/200 best (3, 3, 0, 1, 0, 0) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o1', -40), (('o0', 'ir0', 0), 'o2', -10), (('o1', 'ir1', 0), 'o3', -5), (('o3', 'ir3', 0), 'o1', -35), (('o1', 'ir1', 0), 'o3', -40)],
        "static": [],
    },
    # SC6:17  RSRRRS (RRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 135/200 best (0, 0, 1, 0, 4, 1) T=10 / 140/200 best (2, 0, 1, 1, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o2', 'ir2', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -35), (('o1', 'ir1', 0), 'o2', -25), (('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o3', -40)],
        "static": [],
    },
    # SC6:18  RRRSSS (RRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 146/200 best (1, 2, 0, 1, 1, 1) T=10 / 148/200 best (2, 0, 1, 1, 0, 0) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -25), (('o3', 'ir3', 0), 'o0', -40), (('o0', 'ir0', 0), 'o1', -10), (('o1', 'ir1', 0), 'o3', -5), (('o2', 'ir2', 0), 'o0', -35), (('o2', 'ir2', 0), 'o0', -10)],
        "static": [],
    },
    # SC6:19  SRSSSR (RRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 130/200 best (0, 0, 1, 0, 4, 1) T=10 / 137/200 best (2, 0, 1, 1, 0, 0) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -30), (('o3', 'ir3', 0), 'o0', -25), (('o2', 'ir2', 0), 'o0', -5), (('o2', 'ir2', 0), 'o0', -20), (('o1', 'ir1', 0), 'o3', -5), (('o0', 'ir0', 0), 'o1', 0)],
        "static": [],
    },
]




base_complete_scenarios_2_cars = [
            # Scenario 0: Heavy north-south flow
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o1', 'ir1', 0), "o3", 0)  # Agent 2: East to West
                ],
                "static": [
                    (('o0', 'ir0', 0), "o2", -50),  # Static: North to South (behind)
                    (('o2', 'ir2', 0), "o0", -35),  # Static: South to North
                    (('o0', 'ir0', 0), "o1", -70)  # Static: North to East
                ]
            },
            # Scenario 1: All cars turning right
            {
                "agents": [
                    (('o0', 'ir0', 0), "o1", 0),  # Agent 1: North to East (right)
                    (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o3", -25),  # Static: South to West (right)
                    (('o3', 'ir3', 0), "o0", -35),  # Static: West to North (right)
                    (('o0', 'ir0', 0), "o1", -15)  # Static: North to East (right)
                ]
            },
            # Scenario 2: Crossing patterns
            {
                "agents": [
                    (('o0', 'ir0', 0), "o3", 0),  # Agent 1: North to West (left)
                    (('o2', 'ir2', 0), "o1", 0)  # Agent 2: South to East (left)
                ],
                "static": [
                    (('o1', 'ir1', 0), "o0", -20),  # Static: East to North (left)
                    (('o3', 'ir3', 0), "o2", -30),  # Static: West to South (left)
                    (('o0', 'ir0', 0), "o2", -40)  # Static: North to South (straight)
                ]
            },
            # Scenario 3: East-west corridor
            {
                "agents": [
                    (('o1', 'ir1', 0), "o3", 0),  # Agent 1: East to West
                    (('o3', 'ir3', 0), "o1", 0)  # Agent 2: West to East
                ],
                "static": [
                    (('o1', 'ir1', 0), "o3", -30),  # Static: East to West (behind)
                    (('o3', 'ir3', 0), "o1", -25),  # Static: West to East (behind)
                    (('o2', 'ir2', 0), "o1", -35)  # Static: South to East (left)
                ]
            },
            # Scenario 4: Complex multi-direction
            {
                "agents": [
                    (('o2', 'ir2', 0), "o0", 0),  # Agent 1: South to North
                    (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
                ],
                "static": [
                    (('o0', 'ir0', 0), "o3", -45),  # Static: North to West (left, far behind)
                    (('o1', 'ir1', 0), "o2", -30),  # Static: East to South (right)
                    (('o2', 'ir2', 0), "o0", -20)  # Static: South to North (straight)
                ]
            },
            # Scenario 5: Same origin dispersal
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o0', 'ir0', 0), "o1", 20)  # Agent 2: North to East (offset forward)
                ],
                "static": [
                    (('o0', 'ir0', 0), "o2", -50),  # Static: North to South (behind)
                    (('o1', 'ir1', 0), "o3", -30),  # Static: East to West
                    (('o2', 'ir2', 0), "o0", -25)  # Static: South to North
                ]
            },
            # Scenario 6: Convergence to same destination
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
                ],
                "static": [
                    (('o3', 'ir3', 0), "o2", -40),  # Static: West to South (converge)
                    (('o2', 'ir2', 0), "o1", -30),  # Static: South to East
                    (('o0', 'ir0', 0), "o3", -50)  # Static: North to West
                ]
            },
            # Scenario 7: Minimum conflict scenario
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South (straight)
                    (('o2', 'ir2', 0), "o0", 0)  # Agent 2: South to North (straight)
                ],
                "static": [
                    (('o1', 'ir1', 0), "o3", -40),  # Static: East to West (parallel)
                    (('o3', 'ir3', 0), "o1", -35),  # Static: West to East (parallel)
                    (('o0', 'ir0', 0), "o1", -60)  # Static: North to East (turn)
                ]
            },
            # Scenario 8: Rush hour challenge
            {
                "agents": [
                    (('o3', 'ir3', 0), "o1", 0),  # Agent 1: West to East
                    (('o0', 'ir0', 0), "o2", 0)  # Agent 2: North to South
                ],
                "static": [
                    (('o1', 'ir1', 0), "o3", -20),  # Static: East to West (opposite)
                    (('o2', 'ir2', 0), "o0", -15),  # Static: South to North (opposite)
                    (('o3', 'ir3', 0), "o2", -45)  # Static: West to South (turn)
                ]
            },
            # # Scenario 9: Mixed speed challenge
            # {
            #     "agents": [
            #         (('o1', 'ir1', 0), "o0", 0),  # Agent 1: East to North (left)
            #         (('o2', 'ir2', 0), "o3", 0)  # Agent 2: South to West (left)
            #     ],
            #     "static": [
            #         (('o0', 'ir0', 0), "o1", -25),  # Static: North to East (right)
            #         (('o3', 'ir3', 0), "o2", -30),  # Static: West to South (right)
            #         (('o1', 'ir1', 0), "o2", -50)  # Static: East to South (right)
            #     ]
            # },
            # Scenario 10: Emergency scenario
            # {
            #     "agents": [
            #         (('o0', 'ir0', 0), "o3", 0),  # Agent 1: North to West (left turn)
            #         (('o1', 'ir1', 0), "o0", 30)  # Agent 2: East to North (ahead)
            #     ],
            #     "static": [
            #         (('o2', 'ir2', 0), "o1", -35),  # Static: South to East
            #         (('o3', 'ir3', 0), "o0", -40),  # Static: West to North
            #         (('o0', 'ir0', 0), "o2", -55)  # Static: North to South
            #     ]
            # },
            # Scenario 11: T-junction behavior
            # {
            #     "agents": [
            #         (('o2', 'ir2', 0), "o1", 0),  # Agent 1: South to East (left)
            #         (('o2', 'ir2', 0), "o3", 20)  # Agent 2: South to West (right, ahead)
            #     ],
            #     "static": [
            #         (('o1', 'ir1', 0), "o0", -30),  # Static: East to North
            #         (('o3', 'ir3', 0), "o2", -25),  # Static: West to South
            #         (('o0', 'ir0', 0), "o1", -45)  # Static: North to East
            #     ]
            # },
            # Scenario 12: Highway merge simulation
            # {
            #     "agents": [
            #         (('o3', 'ir3', 0), "o2", 0),  # Agent 1: West to South (left)
            #         (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
            #     ],
            #     "static": [
            #         (('o0', 'ir0', 0), "o2", -20),  # Static: North to South (merge point)
            #         (('o2', 'ir2', 0), "o0", -35),  # Static: South to North
            #         (('o3', 'ir3', 0), "o1", -50)  # Static: West to East
            #     ]
            # },
            # Scenario 13: Complex intersection
            {
                "agents": [
                    (('o0', 'ir0', 0), "o1", 0),  # Agent 1: North to East (right)
                    (('o3', 'ir3', 0), "o0", 0)  # Agent 2: West to North (right)
                ],
                "static": [
                    (('o1', 'ir1', 0), "o2", -25),  # Static: East to South (right)
                    (('o2', 'ir2', 0), "o3", -30),  # Static: South to West (right)
                    (('o0', 'ir0', 0), "o3", -60)  # Static: North to West (left)
                ]
            },
            # Scenario 14: Parallel lanes
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o0', 'ir0', 0), "o2", -30)  # Agent 2: North to South (behind)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o0", -60),  # Static: South to North (parallel)
                    (('o1', 'ir1', 0), "o3", -55),  # Static: East to West (crossing)
                    (('o3', 'ir3', 0), "o1", -65)  # Static: West to East (crossing)
                ]
            },
            # Scenario 15: Cross traffic
            {
                "agents": [
                    (('o1', 'ir1', 0), "o3", 0),  # Agent 1: East to West
                    (('o2', 'ir2', 0), "o0", 0)  # Agent 2: South to North
                ],
                "static": [
                    (('o0', 'ir0', 0), "o2", -30),  # Static: North to South (crossing)
                    (('o3', 'ir3', 0), "o1", -25),  # Static: West to East (opposite)
                    (('o1', 'ir1', 0), "o0", -50)  # Static: East to North (turn)
                ]
            },
            # Scenario 16: Left turn conflict
            {
                "agents": [
                    (('o0', 'ir0', 0), "o3", 0),  # Agent 1: North to West (left)
                    (('o1', 'ir1', 0), "o0", 0)  # Agent 2: East to North (left)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o1", -35),  # Static: South to East (left)
                    (('o3', 'ir3', 0), "o2", -40),  # Static: West to South (left)
                    (('o0', 'ir0', 0), "o1", -55)  # Static: North to East (right)
                ]
            },
            # Scenario 17: Right turn priority
            {
                "agents": [
                    (('o0', 'ir0', 0), "o1", 0),  # Agent 1: North to East (right)
                    (('o2', 'ir2', 0), "o3", 0)  # Agent 2: South to West (right)
                ],
                "static": [
                    (('o1', 'ir1', 0), "o2", -50),  # Static: East to South (right)
                    (('o3', 'ir3', 0), "o0", -55),  # Static: West to North (right)
                    (('o0', 'ir0', 0), "o2", -55)  # Static: North to South (straight)
                ]
            },
            # Scenario 18: Staggered timing
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o1', 'ir1', 0), "o3", -40)  # Agent 2: East to West (behind)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o0", -50),  # Static: South to North (behind)
                    (('o3', 'ir3', 0), "o1", -35),  # Static: West to East (behind)
                    (('o0', 'ir0', 0), "o1", -20)  # Static: North to East (behind)
                ]
            },
            # # Scenario 19: Dense traffic
            # {
            #     "agents": [
            #         (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
            #         (('o1', 'ir1', 0), "o2", -10)  # Agent 2: East to South (close behind)
            #     ],
            #     "static": [
            #         (('o3', 'ir3', 0), "o2", -20),  # Static: West to South (converge)
            #         (('o2', 'ir2', 0), "o0", -25),  # Static: South to North (opposite)
            #         (('o0', 'ir0', 0), "o3", -30)  # Static: North to West (turn)
            #     ]
            # },
            # # Scenario 20: Opposite directions
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o2', 'ir2', 0), "o0", 0)  # Agent 2: South to North
                ],
                "static": [
                    (('o1', 'ir1', 0), "o3", -30),  # Static: East to West (parallel)
                    (('o3', 'ir3', 0), "o1", -35),  # Static: West to East (parallel)
                    (('o0', 'ir0', 0), "o1", -10)  # Static: North to East (turn)
                ]
            },
            # Scenario 21: Diagonal crossing
            {
                "agents": [
                    (('o0', 'ir0', 0), "o3", 0),  # Agent 1: North to West (left)
                    (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o1", -25),  # Static: South to East (left)
                    (('o3', 'ir3', 0), "o0", -30),  # Static: West to North (right)
                    (('o0', 'ir0', 0), "o2", -35)  # Static: North to South (straight)
                ]
            },
            # Scenario 22: Sequential turns
            {
                "agents": [
                    (('o0', 'ir0', 0), "o1", 0),  # Agent 1: North to East (right)
                    (('o1', 'ir1', 0), "o2", 0)  # Agent 2: East to South (right)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o3", -50),  # Static: South to West (right)
                    (('o3', 'ir3', 0), "o0", -55),  # Static: West to North (right)
                    (('o0', 'ir0', 0), "o3", -65)  # Static: North to West (left)
                ]
            },
            # Scenario 23: Wide spacing
            {
                "agents": [
                    (('o0', 'ir0', 0), "o2", 0),  # Agent 1: North to South
                    (('o1', 'ir1', 0), "o3", 50)  # Agent 2: East to West (far ahead)
                ],
                "static": [
                    (('o2', 'ir2', 0), "o0", -60),  # Static: South to North (far behind)
                    (('o3', 'ir3', 0), "o1", -45),  # Static: West to East (behind)
                    (('o0', 'ir0', 0), "o1", -75)  # Static: North to East (far behind)
                ]
            },
            # Scenario 24: Mixed patterns
            {
                "agents": [
                    (('o2', 'ir2', 0), "o3", 0),  # Agent 1: South to West (right)
                    (('o3', 'ir3', 0), "o2", 15)  # Agent 2: West to South (left, ahead)
                ],
                "static": [
                    (('o0', 'ir0', 0), "o1", -30),  # Static: North to East (right)
                    (('o1', 'ir1', 0), "o0", -35),  # Static: East to North (left)
                    (('o2', 'ir2', 0), "o0", -50)  # Static: South to North (straight)
                ]
            }
        ]


# ── Forced-conflict scenarios (coordination-critical) ─────────────────────────
# These scenarios are DESIGNED to require master coordination:
#   - Multiple vehicles arrive at the intersection center SIMULTANEOUSLY (offset=0)
#   - Paths CROSS in the center (not parallel)
#   - Without one vehicle yielding (slowing down), collision is guaranteed
#   - Only a master that communicates "you go, you wait" can solve these reliably
#
# 20 base scenarios × 4 rotations = 80 total.
# Used alongside regular scenarios in unified training.
#
# Conflict types:
#   TYPE A: 4-way simultaneous cross (4 vehicles, offset=0, all crossing)
#   TYPE B: 3-way merge to same destination (3 vehicles targeting same exit)
#   TYPE C: Head-on + perpendicular (2 pairs of crossing paths, all offset=0)
#   TYPE D: 6-vehicle full conflict (all 6 at offset=0 with crossing paths)

conflict_base_scenarios = [
    # ── TYPE D: Full 6-vehicle conflict (hardest) ─────────────────────────────
    # D1: 4 cross + 2 left turns, ALL at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
    ], "static": []},
    # D2: All left turns, ALL at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", 0),   (('o3', 'ir3', 0), "o2", 0),
        (('o0', 'ir0', 0), "o1", 0),   (('o2', 'ir2', 0), "o3", 0),
    ], "static": []},
    # D3: Mixed cross + left, ALL at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o2", 0),
    ], "static": []},
    # D4: 3 straight + 3 left, ALL at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o0', 'ir0', 0), "o3", 0),
        (('o1', 'ir1', 0), "o0", 0),   (('o2', 'ir2', 0), "o1", 0),
    ], "static": []},
    # D5: All crossing to opposite + 2 perpendicular, ALL at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o1", 0),   (('o2', 'ir2', 0), "o3", 0),
    ], "static": []},

    # ── TYPE A: 4-way simultaneous + 2 staggered ─────────────────────────────
    # A1: 4-way cross at 0, 2 close behind at -10 (almost simultaneous)
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o3", -10),  (('o2', 'ir2', 0), "o1", -10),
    ], "static": []},
    # A2: 4-way cross at 0, 2 close at -15
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o1', 'ir1', 0), "o0", -10),  (('o3', 'ir3', 0), "o2", -10),
    ], "static": []},
    # A3: 4 left turns at 0, 2 straight close behind
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", 0),   (('o3', 'ir3', 0), "o2", 0),
        (('o0', 'ir0', 0), "o2", -10),  (('o2', 'ir2', 0), "o0", -10),
    ], "static": []},

    # ── TYPE B: 3-way merge (3 vehicles → same destination) ──────────────────
    # B1: 3 vehicles all heading to o2 (north), + 3 heading to o0 (south)
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o2", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o1', 'ir1', 0), "o0", 0),   (('o3', 'ir3', 0), "o0", 0),
    ], "static": []},
    # B2: 3 vehicles → o3 (east), 3 → o1 (west)
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o3", 0),
        (('o2', 'ir2', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o1", 0),   (('o2', 'ir2', 0), "o1", 0),
    ], "static": []},
    # B3: 4 vehicles → o2, 2 → o0
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o2", 0),
        (('o3', 'ir3', 0), "o2", 0),   (('o2', 'ir2', 0), "o2", 0),
        (('o2', 'ir2', 0), "o0", 0),   (('o3', 'ir3', 0), "o0", 0),
    ], "static": []},

    # ── TYPE C: Head-on pairs + perpendicular ─────────────────────────────────
    # C1: N↔S head-on + E↔W head-on, all at offset=0, + 2 left turns
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o3", -5),   (('o1', 'ir1', 0), "o0", -5),
    ], "static": []},
    # C2: Same but left turns at offset=0 too
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o1', 'ir1', 0), "o3", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
    ], "static": []},
    # C3: Two perpendicular pairs + 2 converging left
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o1', 'ir1', 0), "o0", 0),   (('o3', 'ir3', 0), "o2", 0),
        (('o0', 'ir0', 0), "o1", -5),   (('o2', 'ir2', 0), "o3", -5),
    ], "static": []},

    # ── TYPE D continued: Maximum conflict density ────────────────────────────
    # D6: All right turns at 0 + 2 straight at 0
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o2", 0),
        (('o2', 'ir2', 0), "o3", 0),   (('o3', 'ir3', 0), "o0", 0),
        (('o0', 'ir0', 0), "o2", 0),   (('o2', 'ir2', 0), "o0", 0),
    ], "static": []},
    # D7: 3 from south + 3 from north, all at 0, crossing paths
    {"agents": [
        (('o0', 'ir0', 0), "o2", 0),   (('o0', 'ir0', 0), "o1", 0),
        (('o0', 'ir0', 0), "o3", 0),   (('o2', 'ir2', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", 0),   (('o2', 'ir2', 0), "o3", 0),
    ], "static": []},
    # D8: 3 from east + 3 from west, all at 0, crossing paths
    {"agents": [
        (('o1', 'ir1', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o1', 'ir1', 0), "o2", 0),   (('o3', 'ir3', 0), "o1", 0),
        (('o3', 'ir3', 0), "o0", 0),   (('o3', 'ir3', 0), "o2", 0),
    ], "static": []},
    # D9: All 6 from 4 directions targeting perpendicular exits
    {"agents": [
        (('o0', 'ir0', 0), "o1", 0),   (('o1', 'ir1', 0), "o2", 0),
        (('o2', 'ir2', 0), "o3", 0),   (('o3', 'ir3', 0), "o0", 0),
        (('o0', 'ir0', 0), "o3", 0),   (('o2', 'ir2', 0), "o1", 0),
    ], "static": []},
    # D10: Maximum chaos — 6 vehicles, all different crossing paths
    {"agents": [
        (('o0', 'ir0', 0), "o3", 0),   (('o1', 'ir1', 0), "o0", 0),
        (('o2', 'ir2', 0), "o1", 0),   (('o3', 'ir3', 0), "o2", 0),
        (('o0', 'ir0', 0), "o2", 0),   (('o1', 'ir1', 0), "o3", 0),
    ], "static": []},
]

# Held-out conflict scenarios (5 out of 80 total = 20 base × 4 rot)
CONFLICT_HELD_OUT_INDICES = frozenset([3, 22, 41, 58, 75])

# ── Roundabout held-out (5 scenarios never seen during training) ──────────────
# 60 total (15 base × 4 rotations).  Spread: one per 12-scenario band.
ROUNDABOUT_HELD_OUT_INDICES = frozenset([2, 17, 32, 47, 55])

# ── Double-intersection held-out (5 scenarios never seen during training) ─────
# 20 total scenarios.
DOUBLE_INTERSECTION_HELD_OUT_INDICES = frozenset([1, 6, 11, 16, 19])

# ── Double-intersection excluded (too hard / connector deadlock risk) ──────────
# S10 (index 9): full cross-swap — all 6 vehicles cross the A↔B connector
# simultaneously.  Creates systematic connector deadlock before the model can
# learn basic intersection navigation.
DOUBLE_INTERSECTION_EXCLUDED_INDICES = frozenset([9])

# ── Roundabout scenarios ───────────────────────────────────────────────────────
# Roundabout ring topology (CCW flow):
#   ir0 → ir3 → ir2 → ir1 → ir0   (each arc = 1/4 ring)
# Exit connectors: ir{i} → il{i} → o{i}
# Approach spurs:  o{i} → ir{i}   (100 m, vehicles start at longitudinal 40 = 60 m from ring)
#
# Shortest paths from o{i}:
#   o0→o3 = 1 arc   o0→o2 = 2 arcs   o0→o1 = 3 arcs
#   o1→o0 = 1 arc   o1→o3 = 2 arcs   o1→o2 = 3 arcs
#   o2→o1 = 1 arc   o2→o0 = 2 arcs   o2→o3 = 3 arcs
#   o3→o2 = 1 arc   o3→o1 = 2 arcs   o3→o0 = 3 arcs
#
# Design rules for safe roundabout scenarios:
#   1. At most 2 vehicles with off >= 0 (reach ring simultaneously)
#   2. Others at off = -25 / -50 / -75 to stagger arrivals
#   3. No U-turns (start and destination must differ)
#   4. Two-car same-approach convoys need >= 25 m gap
#
# 15 handcrafted base scenarios (+ 50 appended conservative bases in extra_solvable_scenarios)
roundabout_base_scenarios = [
    # S1: 2 active on opposite approaches, 4 staggered
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o2', 'ir2', 0), "o1",   0),   # LM1: 1 arc  (opposite, non-conflicting)
        (('o1', 'ir1', 0), "o0",  -30),  # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",  -30),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o2",  -60),  # LM2: 2 arcs
        (('o2', 'ir2', 0), "o0",  -60),  # LM2: 2 arcs
    ], "static": []},

    # S2: 1 active, 5 staggered — minimal ring pressure
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: 2 arcs — solo active
        (('o1', 'ir1', 0), "o3",  -20),  # LM1: 2 arcs
        (('o2', 'ir2', 0), "o0",  -40),  # LM1: 2 arcs
        (('o3', 'ir3', 0), "o2",  -20),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o3",  -50),  # LM2: 1 arc
        (('o1', 'ir1', 0), "o0",  -70),  # LM2: 1 arc
    ], "static": []},

    # S3: Convoy on o0, singles staggered on other approaches
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: front of convoy
        (('o0', 'ir0', 0), "o3",  -25),  # LM1: back of convoy  (25 m gap)
        (('o2', 'ir2', 0), "o1",  -30),  # LM1: single
        (('o3', 'ir3', 0), "o2",  -30),  # LM2: single
        (('o1', 'ir1', 0), "o3",  -55),  # LM2: single
        (('o2', 'ir2', 0), "o0",  -60),  # LM2: single
    ], "static": []},

    # S4: All 4 approaches, purely sequential (15 m stagger each)
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc — first
        (('o1', 'ir1', 0), "o0",  -15),  # LM1: 1 arc
        (('o2', 'ir2', 0), "o1",  -30),  # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",  -45),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o2",  -60),  # LM2: 2 arcs
        (('o2', 'ir2', 0), "o0",  -75),  # LM2: 2 arcs
    ], "static": []},

    # S5: Long ring paths (2-3 arcs) with good staggering
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: 2 arcs
        (('o1', 'ir1', 0), "o3",   0),   # LM1: 2 arcs  (non-conflicting pair)
        (('o2', 'ir2', 0), "o0",  -35),  # LM1: 2 arcs
        (('o3', 'ir3', 0), "o1",  -35),  # LM2: 2 arcs
        (('o0', 'ir0', 0), "o1",  -65),  # LM2: 3 arcs
        (('o2', 'ir2', 0), "o3",  -65),  # LM2: 3 arcs
    ], "static": []},

    # S6: Two convoys from two opposite approaches
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o0', 'ir0', 0), "o2",  -25),  # LM1: 2 arcs
        (('o2', 'ir2', 0), "o1",   0),   # LM1: 1 arc  (opposite — no ring conflict)
        (('o2', 'ir2', 0), "o0",  -25),  # LM2: 2 arcs
        (('o1', 'ir1', 0), "o0",  -55),  # LM2: 1 arc
        (('o3', 'ir3', 0), "o2",  -55),  # LM2: 1 arc
    ], "static": []},

    # S7: Staggered from 3 approaches, cross-flow
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: 2 arcs
        (('o1', 'ir1', 0), "o3",  -20),  # LM1: 2 arcs
        (('o3', 'ir3', 0), "o0",  -40),  # LM1: 3 arcs
        (('o2', 'ir2', 0), "o0",  -15),  # LM2: 2 arcs
        (('o0', 'ir0', 0), "o3",  -45),  # LM2: 1 arc
        (('o1', 'ir1', 0), "o0",  -65),  # LM2: 1 arc
    ], "static": []},

    # S8: All short paths (1 arc), spread over ~75 m
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o1', 'ir1', 0), "o0",  -25),  # LM1: 1 arc
        (('o2', 'ir2', 0), "o1",  -50),  # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",  -75),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o3",  -35),  # LM2: 1 arc  (same approach, gap 35)
        (('o2', 'ir2', 0), "o1",  -70),  # LM2: 1 arc
    ], "static": []},

    # S9: Mixed — short and medium, natural flow pattern
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",   0),   # LM1: 1 arc  (non-conflicting)
        (('o1', 'ir1', 0), "o3",  -30),  # LM1: 2 arcs
        (('o2', 'ir2', 0), "o0",  -20),  # LM2: 2 arcs
        (('o0', 'ir0', 0), "o2",  -55),  # LM2: 2 arcs
        (('o3', 'ir3', 0), "o1",  -55),  # LM2: 2 arcs
    ], "static": []},

    # S10: Two heavily-loaded approaches, two light
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: 2 arcs
        (('o0', 'ir0', 0), "o3",  -30),  # LM1: 1 arc  (convoy, 30 m gap)
        (('o1', 'ir1', 0), "o0",   0),   # LM1: 1 arc  (non-conflicting with o0)
        (('o2', 'ir2', 0), "o0",  -40),  # LM2: 2 arcs
        (('o2', 'ir2', 0), "o1",  -65),  # LM2: 1 arc  (convoy, 25 m gap)
        (('o3', 'ir3', 0), "o1",  -40),  # LM2: 2 arcs
    ], "static": []},

    # S11: Single active + 5 evenly spaced
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o1', 'ir1', 0), "o0",  -20),  # LM1: 1 arc
        (('o2', 'ir2', 0), "o1",  -40),  # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",  -30),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o2",  -55),  # LM2: 2 arcs
        (('o1', 'ir1', 0), "o3",  -70),  # LM2: 2 arcs
    ], "static": []},

    # S12: Cross-flow (long paths), well staggered
    {"agents": [
        (('o0', 'ir0', 0), "o1",   0),   # LM1: 3 arcs
        (('o2', 'ir2', 0), "o3",   0),   # LM1: 3 arcs  (non-conflicting)
        (('o1', 'ir1', 0), "o2",  -35),  # LM1: 3 arcs
        (('o3', 'ir3', 0), "o0",  -35),  # LM2: 3 arcs
        (('o0', 'ir0', 0), "o2",  -65),  # LM2: 2 arcs
        (('o2', 'ir2', 0), "o0",  -65),  # LM2: 2 arcs
    ], "static": []},

    # S13: 3 approaches (not 4), staggered
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # LM1: 2 arcs
        (('o1', 'ir1', 0), "o0",   0),   # LM1: 1 arc
        (('o0', 'ir0', 0), "o3",  -35),  # LM1: 1 arc  (same approach, 35 m gap)
        (('o3', 'ir3', 0), "o1",  -20),  # LM2: 2 arcs
        (('o1', 'ir1', 0), "o3",  -45),  # LM2: 2 arcs
        (('o3', 'ir3', 0), "o2",  -65),  # LM2: 1 arc
    ], "static": []},

    # S14: Mixed ring-path lengths, progressive stagger
    {"agents": [
        (('o1', 'ir1', 0), "o2",   0),   # LM1: 3 arcs
        (('o0', 'ir0', 0), "o3",  -10),  # LM1: 1 arc
        (('o2', 'ir2', 0), "o0",  -25),  # LM1: 2 arcs
        (('o3', 'ir3', 0), "o2",  -15),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o2",  -50),  # LM2: 2 arcs
        (('o2', 'ir2', 0), "o1",  -55),  # LM2: 1 arc
    ], "static": []},

    # S15: Natural roundabout flow — sequential single-file
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # LM1: 1 arc
        (('o3', 'ir3', 0), "o2",  -15),  # LM1: 1 arc
        (('o2', 'ir2', 0), "o1",  -30),  # LM1: 1 arc
        (('o1', 'ir1', 0), "o0",  -45),  # LM2: 1 arc
        (('o0', 'ir0', 0), "o3",  -60),  # LM2: 1 arc
        (('o3', 'ir3', 0), "o2",  -75),  # LM2: 1 arc
    ], "static": []},
]


# ── Roundabout CONFLICT scenarios (coordination-critical) ────────────────────
# All vehicles enter the ring simultaneously (offset=0 or near-0).
# Without yielding, merging vehicles collide on the shared ring arc.
# The master must coordinate who enters first and who waits.
#
# 10 base × 4 rotations = 40 conflict scenarios for roundabout.
roundabout_conflict_base_scenarios = [
    # RC1: All 6 from 4 approaches at offset=0, long paths → ring jam
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
        (('o2', 'ir2', 0), "o0",   0),   # 2 arcs
        (('o3', 'ir3', 0), "o1",   0),   # 2 arcs
        (('o0', 'ir0', 0), "o1",   0),   # 3 arcs
        (('o2', 'ir2', 0), "o3",   0),   # 3 arcs
    ], "static": []},
    # RC2: All 6 from 4 approaches at offset=0, short paths → merge conflict
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # 1 arc
        (('o1', 'ir1', 0), "o0",   0),   # 1 arc
        (('o2', 'ir2', 0), "o1",   0),   # 1 arc
        (('o3', 'ir3', 0), "o2",   0),   # 1 arc
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
    ], "static": []},
    # RC3: 3 vehicles from adjacent approaches, all offset=0 → ring merge crash
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
        (('o2', 'ir2', 0), "o0",   0),   # 2 arcs
        (('o0', 'ir0', 0), "o3",   0),   # 1 arc
        (('o1', 'ir1', 0), "o0",   0),   # 1 arc
        (('o3', 'ir3', 0), "o0",   0),   # 3 arcs
    ], "static": []},
    # RC4: Convoy from same approach + simultaneous from others
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o0', 'ir0', 0), "o3",  -5),   # 1 arc (near-simultaneous convoy)
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
        (('o2', 'ir2', 0), "o0",   0),   # 2 arcs
        (('o3', 'ir3', 0), "o1",   0),   # 2 arcs
        (('o3', 'ir3', 0), "o2",  -5),   # 1 arc
    ], "static": []},
    # RC5: All targeting same exit (o2) → funnel crash
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o2",   0),   # 3 arcs
        (('o3', 'ir3', 0), "o2",   0),   # 1 arc
        (('o0', 'ir0', 0), "o2",  -5),   # 2 arcs
        (('o2', 'ir2', 0), "o0",   0),   # 2 arcs (counter-flow)
        (('o2', 'ir2', 0), "o1",  -5),   # 1 arc
    ], "static": []},
    # RC6: Pairs from adjacent entries, crossing ring arcs
    {"agents": [
        (('o0', 'ir0', 0), "o1",   0),   # 3 arcs
        (('o1', 'ir1', 0), "o2",   0),   # 3 arcs
        (('o2', 'ir2', 0), "o3",   0),   # 3 arcs
        (('o3', 'ir3', 0), "o0",   0),   # 3 arcs
        (('o0', 'ir0', 0), "o3",   0),   # 1 arc
        (('o2', 'ir2', 0), "o1",   0),   # 1 arc
    ], "static": []},
    # RC7: 3 from o0, 3 from o2 — head-on ring fill
    {"agents": [
        (('o0', 'ir0', 0), "o3",   0),   # 1 arc
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o0', 'ir0', 0), "o1",   0),   # 3 arcs
        (('o2', 'ir2', 0), "o1",   0),   # 1 arc
        (('o2', 'ir2', 0), "o0",   0),   # 2 arcs
        (('o2', 'ir2', 0), "o3",   0),   # 3 arcs
    ], "static": []},
    # RC8: 3 from o1, 3 from o3 — perpendicular flood
    {"agents": [
        (('o1', 'ir1', 0), "o0",   0),   # 1 arc
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o2",   0),   # 3 arcs
        (('o3', 'ir3', 0), "o2",   0),   # 1 arc
        (('o3', 'ir3', 0), "o1",   0),   # 2 arcs
        (('o3', 'ir3', 0), "o0",   0),   # 3 arcs
    ], "static": []},
    # RC9: Mixed paths, all 4 approaches, offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o0",   0),   # 1 arc
        (('o2', 'ir2', 0), "o3",   0),   # 3 arcs
        (('o3', 'ir3', 0), "o1",   0),   # 2 arcs
        (('o0', 'ir0', 0), "o3",  -5),   # 1 arc
        (('o2', 'ir2', 0), "o1",  -5),   # 1 arc
    ], "static": []},
    # RC10: Maximum ring occupancy — all long paths at offset=0
    {"agents": [
        (('o0', 'ir0', 0), "o1",   0),   # 3 arcs
        (('o1', 'ir1', 0), "o2",   0),   # 3 arcs
        (('o2', 'ir2', 0), "o3",   0),   # 3 arcs
        (('o3', 'ir3', 0), "o0",   0),   # 3 arcs
        (('o0', 'ir0', 0), "o2",   0),   # 2 arcs
        (('o1', 'ir1', 0), "o3",   0),   # 2 arcs
    ], "static": []},
]

ROUNDABOUT_CONFLICT_HELD_OUT_INDICES = frozenset([5, 18, 27, 34])


# ── Double-intersection CONFLICT scenarios (coordination-critical) ────────────
# Both intersections get simultaneous traffic that must use the A↔B connector,
# creating forced merge conflicts.  Without master coordination, connector
# deadlock or intersection collision is guaranteed.
#
# 10 base scenarios (no rotations — topology is fixed).
double_intersection_conflict_base_scenarios = [
    # DC1: All 6 cross to opposite intersection, offset=0
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('A_o2', 'A_ir2', 0), "B_o0",  0),
        (('B_o0', 'B_ir0', 0), "A_o1",  0),
        (('B_o2', 'B_ir2', 0), "A_o0",  0),
        (('B_o3', 'B_ir3', 0), "A_o2",  0),
    ], "static": []},
    # DC2: 3 A→B, 3 B within (A floods the connector)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o0",  0),
        (('A_o1', 'A_ir1', 0), "B_o3",  0),
        (('A_o2', 'A_ir2', 0), "B_o2",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o3",  0),
        (('B_o3', 'B_ir3', 0), "B_o0",  0),
    ], "static": []},
    # DC3: 3 B→A, 3 A within (B floods the connector)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o1",  0),
        (('B_o0', 'B_ir0', 0), "A_o0",  0),
        (('B_o2', 'B_ir2', 0), "A_o1",  0),
        (('B_o3', 'B_ir3', 0), "A_o2",  0),
    ], "static": []},
    # DC4: Bidirectional connector flood (2 A→B + 2 B→A + 2 local)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o1', 'A_ir1', 0), "B_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "A_o1",  0),
        (('B_o3', 'B_ir3', 0), "A_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
    ], "static": []},
    # DC5: All A-cars cross, all B-cars to same B exit
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o2",  0),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('A_o2', 'A_ir2', 0), "B_o2",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # DC6: A and B simultaneously cross, meeting at connector
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o0",  0),
        (('A_o2', 'A_ir2', 0), "B_o3",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('B_o0', 'B_ir0', 0), "A_o0",  0),
        (('B_o2', 'B_ir2', 0), "A_o1",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # DC7: Max conflict — 4 vehicles on connector + 2 local
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o1', 'A_ir1', 0), "B_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "A_o2",  0),
        (('B_o3', 'B_ir3', 0), "A_o0",  0),
        (('B_o2', 'B_ir2', 0), "B_o3",  0),
    ], "static": []},
    # DC8: Both intersections full, mixed local + cross
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o1",  0),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('A_o2', 'A_ir2', 0), "B_o3",  0),
        (('B_o0', 'B_ir0', 0), "B_o3",  0),
        (('B_o2', 'B_ir2', 0), "A_o0",  0),
        (('B_o3', 'B_ir3', 0), "A_o1",  0),
    ], "static": []},
    # DC9: A convoy to B + B convoy to A (near-simultaneous)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o0",  0),
        (('A_o0', 'A_ir0', 0), "B_o3", -5),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('B_o0', 'B_ir0', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "A_o1", -5),
        (('B_o3', 'B_ir3', 0), "A_o2",  0),
    ], "static": []},
    # DC10: Simultaneous left turns + cross at both intersections
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o1",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('A_o2', 'A_ir2', 0), "B_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o3",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "A_o1",  0),
    ], "static": []},
]

DOUBLE_INTERSECTION_CONFLICT_HELD_OUT_INDICES = frozenset([2, 7])


# ── Double-intersection scenarios ─────────────────────────────────────────────
# Two intersections: A (left, arms A_o0=south, A_o1=west, A_o2=north) and
# B (right, arms B_o0=south, B_o2=north, B_o3=east).
# A_o3 and B_o1 are replaced by the A↔B connector (not outer exits).
#
# Agents 0-2 (LM1): start at intersection A  |  Agents 3-5 (LM2): start at B
#
# Valid within-A routes:
#   A_o0→A_o1 (left), A_o0→A_o2 (straight)
#   A_o1→A_o0 (right), A_o1→A_o2 (left)
#   A_o2→A_o0 (straight), A_o2→A_o1 (right)
# Valid within-B routes:
#   B_o0→B_o2 (straight), B_o0→B_o3 (right)
#   B_o2→B_o0 (straight), B_o2→B_o3 (left)
#   B_o3→B_o0 (left), B_o3→B_o2 (right)
# Cross A→B (via right/straight/left in A):
#   A_o0→B_*, A_o1→B_*, A_o2→B_*  (B_* ∈ {B_o0, B_o2, B_o3})
# Cross B→A (via left/right/straight in B):
#   B_o0→A_*, B_o2→A_*, B_o3→A_*  (A_* ∈ {A_o0, A_o1, A_o2})
double_intersection_base_scenarios = [
    # S1: All within own intersection
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2", 0),
        (('A_o1', 'A_ir1', 0), "A_o0", 0),
        (('A_o2', 'A_ir2', 0), "A_o1", 0),
        (('B_o0', 'B_ir0', 0), "B_o2", 0),
        (('B_o2', 'B_ir2', 0), "B_o0", 0),
        (('B_o3', 'B_ir3', 0), "B_o2", 0),
    ], "static": []},
    # S2: All within, left-turn focus
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o1", 0),
        (('A_o1', 'A_ir1', 0), "A_o2", 0),
        (('A_o2', 'A_ir2', 0), "A_o1", 0),
        (('B_o0', 'B_ir0', 0), "B_o3", 0),
        (('B_o2', 'B_ir2', 0), "B_o3", 0),
        (('B_o3', 'B_ir3', 0), "B_o0", 0),
    ], "static": []},
    # S3: A crosses to B, B stays within
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3", 0),
        (('A_o1', 'A_ir1', 0), "B_o0", 0),
        (('A_o2', 'A_ir2', 0), "B_o2", 0),
        (('B_o0', 'B_ir0', 0), "B_o2", 0),
        (('B_o2', 'B_ir2', 0), "B_o0", 0),
        (('B_o3', 'B_ir3', 0), "B_o2", 0),
    ], "static": []},
    # S4: B crosses to A, A stays within
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2", 0),
        (('A_o1', 'A_ir1', 0), "A_o0", 0),
        (('A_o2', 'A_ir2', 0), "A_o1", 0),
        (('B_o0', 'B_ir0', 0), "A_o2", 0),
        (('B_o2', 'B_ir2', 0), "A_o0", 0),
        (('B_o3', 'B_ir3', 0), "A_o1", 0),
    ], "static": []},
    # S5: Bidirectional crossing (A→B and B→A mixed)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o0", 0),
        (('A_o1', 'A_ir1', 0), "A_o2", 0),
        (('A_o2', 'A_ir2', 0), "A_o0", 0),
        (('B_o0', 'B_ir0', 0), "A_o1", 0),
        (('B_o2', 'B_ir2', 0), "B_o3", 0),
        (('B_o3', 'B_ir3', 0), "B_o0", 0),
    ], "static": []},
    # S6: Staggered on A_o0 and B_o3
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o0', 'A_ir0', 0), "A_o1", -25),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
        (('B_o3', 'B_ir3', 0), "B_o0", -25),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
    ], "static": []},
    # S7: Staggered on A_o1 and B_o2
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o0", -25),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
        (('B_o2', 'B_ir2', 0), "B_o3", -25),
    ], "static": []},
    # S8: Two A-cars cross to B, rest in own intersection
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
        (('B_o3', 'B_ir3', 0), "B_o0",  0),
    ], "static": []},
    # S9: Two B-cars cross to A, rest in own intersection
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "A_o0",  0),
        (('B_o2', 'B_ir2', 0), "A_o2",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # S10: Full cross swap — all A to B, all B to A
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o0",  0),
        (('A_o1', 'A_ir1', 0), "B_o2",  0),
        (('A_o2', 'A_ir2', 0), "B_o3",  0),
        (('B_o0', 'B_ir0', 0), "A_o1",  0),
        (('B_o2', 'B_ir2', 0), "A_o2",  0),
        (('B_o3', 'B_ir3', 0), "A_o0",  0),
    ], "static": []},
    # S11: Staggered convoy from A to B
    {"agents": [
        (('A_o1', 'A_ir1', 0), "B_o3",   0),
        (('A_o1', 'A_ir1', 0), "B_o2",  -25),
        (('A_o2', 'A_ir2', 0), "A_o0",   0),
        (('B_o0', 'B_ir0', 0), "B_o2",   0),
        (('B_o2', 'B_ir2', 0), "B_o0",   0),
        (('B_o3', 'B_ir3', 0), "B_o2",   0),
    ], "static": []},
    # S12: Mixed left/right A + 1 cross + B within
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o1",  0),
        (('A_o1', 'A_ir1', 0), "A_o0",  0),
        (('A_o2', 'A_ir2', 0), "B_o3",  0),
        (('B_o0', 'B_ir0', 0), "B_o3",  0),
        (('B_o2', 'B_ir2', 0), "B_o3",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # S13: Staggered on A_o2 and B_o0
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o3", -25),
    ], "static": []},
    # S14: Cross with staggering
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o0', 'A_ir0', 0), "A_o2",  25),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o3', 'B_ir3', 0), "A_o1",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  25),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
    ], "static": []},
    # S15: All B crossing to A, A within
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o1",  0),
        (('B_o0', 'B_ir0', 0), "A_o0",  0),
        (('B_o2', 'B_ir2', 0), "A_o1",  0),
        (('B_o3', 'B_ir3', 0), "A_o2",  0),
    ], "static": []},
    # S16: Diagonal: A_o0→B_o3, B_o3→A_o0
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o3",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('B_o3', 'B_ir3', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
    ], "static": []},
    # S17: Pressure on connector (A_o0 + A_o1 crossing + B_o3 crossing)
    {"agents": [
        (('A_o0', 'A_ir0', 0), "B_o2",  0),
        (('A_o1', 'A_ir1', 0), "B_o3",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o3",  0),
        (('B_o2', 'B_ir2', 0), "B_o0",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # S18: Spread across all starting lanes, all within
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o1', 'A_ir1', 0), "A_o2",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o2', 'B_ir2', 0), "B_o3",  0),
        (('B_o3', 'B_ir3', 0), "B_o2",  0),
    ], "static": []},
    # S19: Mixed destinations across both intersections
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o1",  0),
        (('A_o1', 'A_ir1', 0), "B_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('B_o0', 'B_ir0', 0), "B_o3",  0),
        (('B_o2', 'B_ir2', 0), "A_o2",  0),
        (('B_o3', 'B_ir3', 0), "B_o0",  0),
    ], "static": []},
    # S20: Staggered on A_o2 and B_o3
    {"agents": [
        (('A_o0', 'A_ir0', 0), "A_o2",  0),
        (('A_o2', 'A_ir2', 0), "A_o0",  0),
        (('A_o2', 'A_ir2', 0), "A_o1", -25),
        (('B_o0', 'B_ir0', 0), "B_o2",  0),
        (('B_o3', 'B_ir3', 0), "B_o0",  0),
        (('B_o3', 'B_ir3', 0), "B_o2", -25),
    ], "static": []},
]

# Appended procedural pools (50 conservative bases per layout — see extra_solvable_scenarios.py).
from src.experiment import extra_solvable_scenarios as _extra_sol  # noqa: E402

base_complete_scenarios_6_cars = (
    base_complete_scenarios_6_cars + list(_extra_sol.EXTRA_INTERSECTION_6CAR_50)
)
roundabout_base_scenarios = (
    roundabout_base_scenarios + list(_extra_sol.EXTRA_ROUNDABOUT_50)
)
double_intersection_base_scenarios = (
    double_intersection_base_scenarios + list(_extra_sol.EXTRA_DOUBLE_INTERSECTION_50)
)

# Many-car conflict pools (layouts SC8 / SC10 / SC12 and their jittered / wide copies; N controlled
# cars, no background), written by scripts/build_conflict_pool_n.py --layout SC8|SC10|SC12.
conflict_scenarios_8_cars = [
    # SC8:00  LLLRLLLL (LLLLLLLR)  cc_conflict=True  delay plans solving it (r0/r1): 41/100 best (1, 2, 1, 4, 0, 0, 4, 2) T=10 / 50/100 best (1, 2, 1, 4, 0, 0, 4, 2) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -40), (('o2', 'ir2', 0), 'o1', -10), (('o0', 'ir0', 0), 'o1', -5), (('o3', 'ir3', 0), 'o2', -20), (('o1', 'ir1', 0), 'o0', -40), (('o1', 'ir1', 0), 'o0', -25), (('o2', 'ir2', 0), 'o1', -40)],
        "static": [],
    },
    # SC8:01  LLLSLLLR (LLLLLLRS)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (1, 3, 2, 1, 2, 2, 4, 0) T=11 / 47/100 best (0, 6, 3, 2, 1, 3, 1, 0) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -15), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o2', -35), (('o0', 'ir0', 0), 'o2', -40), (('o1', 'ir1', 0), 'o0', -25), (('o3', 'ir3', 0), 'o2', -20), (('o2', 'ir2', 0), 'o1', -30), (('o1', 'ir1', 0), 'o2', -40)],
        "static": [],
    },
    # SC8:02  SLLLLSLL (LLLLLLSS)  cc_conflict=True  delay plans solving it (r0/r1): 56/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 53/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -15), (('o3', 'ir3', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', -20), (('o2', 'ir2', 0), 'o1', -40), (('o1', 'ir1', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -5)],
        "static": [],
    },
    # SC8:03  RLLRLRLL (LLLLLRRR)  cc_conflict=True  delay plans solving it (r0/r1): 36/100 best (1, 0, 3, 2, 1, 4, 1, 2) T=10 / 43/100 best (1, 0, 3, 2, 1, 4, 1, 2) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o1', -30), (('o1', 'ir1', 0), 'o0', -25), (('o3', 'ir3', 0), 'o0', -25), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o2', -10), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o2', -5)],
        "static": [],
    },
    # SC8:04  LRLLLLRS (LLLLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 50/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=9 / 46/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=9
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -20), (('o0', 'ir0', 0), 'o1', -5), (('o3', 'ir3', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -40), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -20), (('o0', 'ir0', 0), 'o2', -20)],
        "static": [],
    },
    # SC8:05  RLSSLLLL (LLLLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 55/100 best (2, 2, 2, 2, 2, 2, 4, 1) T=10 / 61/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -20), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o3', -35), (('o2', 'ir2', 0), 'o0', -35), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -5), (('o3', 'ir3', 0), 'o2', -30), (('o1', 'ir1', 0), 'o0', -5)],
        "static": [],
    },
    # SC8:06  RRLLRLLR (LLLLRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (1, 1, 3, 4, 1, 4, 2, 1) T=10 / 64/100 best (1, 4, 2, 4, 0, 4, 1, 1) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -40), (('o1', 'ir1', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', -10), (('o2', 'ir2', 0), 'o1', -25), (('o0', 'ir0', 0), 'o1', -20), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', 0), (('o0', 'ir0', 0), 'o1', -5)],
        "static": [],
    },
    # SC8:07  LRLLLRSR (LLLLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 42/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 49/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -15), (('o0', 'ir0', 0), 'o1', -40), (('o1', 'ir1', 0), 'o0', -30), (('o0', 'ir0', 0), 'o3', -20), (('o2', 'ir2', 0), 'o1', -5), (('o0', 'ir0', 0), 'o1', 0), (('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o3', -40)],
        "static": [],
    },
    # SC8:08  SLRLRSLL (LLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 61/100 best (1, 2, 1, 4, 0, 0, 4, 2) T=10 / 74/100 best (1, 2, 1, 4, 0, 0, 4, 2) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -5), (('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o1', -40), (('o3', 'ir3', 0), 'o2', -30), (('o2', 'ir2', 0), 'o3', -30), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -30), (('o1', 'ir1', 0), 'o0', 0)],
        "static": [],
    },
    # SC8:09  LSSRLLLS (LLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 46/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=11 / 39/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o2', -35), (('o1', 'ir1', 0), 'o2', -30), (('o3', 'ir3', 0), 'o2', -30), (('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o2', -10), (('o2', 'ir2', 0), 'o0', -20)],
        "static": [],
    },
    # SC8:10  RRRLLLRR (LLLRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 44/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10 / 57/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -15), (('o2', 'ir2', 0), 'o3', -35), (('o1', 'ir1', 0), 'o2', -20), (('o1', 'ir1', 0), 'o0', -5), (('o3', 'ir3', 0), 'o2', -35), (('o1', 'ir1', 0), 'o0', -40), (('o2', 'ir2', 0), 'o3', -15), (('o0', 'ir0', 0), 'o1', -20)],
        "static": [],
    },
    # SC8:11  LRLRLRRS (LLLRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 51/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 36/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -40), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', -40), (('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o1', -5), (('o3', 'ir3', 0), 'o0', 0), (('o2', 'ir2', 0), 'o0', -35)],
        "static": [],
    },
    # SC8:12  RLRRLSSL (LLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 44/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -40), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o2', -15), (('o2', 'ir2', 0), 'o3', -10), (('o2', 'ir2', 0), 'o1', -35), (('o3', 'ir3', 0), 'o1', -5), (('o0', 'ir0', 0), 'o2', 0), (('o1', 'ir1', 0), 'o0', -30)],
        "static": [],
    },
    # SC8:13  LSSLLRRS (LLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 64/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9 / 58/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -20), (('o1', 'ir1', 0), 'o3', -10), (('o0', 'ir0', 0), 'o2', -40), (('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o3', -25), (('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o2', -25), (('o3', 'ir3', 0), 'o1', -35)],
        "static": [],
    },
    # SC8:14  SSSLLRLS (LLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 59/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=11 / 70/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -40), (('o2', 'ir2', 0), 'o0', -10), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o2', -20), (('o0', 'ir0', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -20), (('o0', 'ir0', 0), 'o2', -30)],
        "static": [],
    },
    # SC8:15  LSSSLLSS (LLLSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 59/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 60/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -25), (('o0', 'ir0', 0), 'o2', -40), (('o2', 'ir2', 0), 'o0', -25), (('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o2', -25), (('o0', 'ir0', 0), 'o3', -25), (('o1', 'ir1', 0), 'o3', -40), (('o3', 'ir3', 0), 'o1', -5)],
        "static": [],
    },
]

conflict_scenarios_10_cars = [
    # SC10:00  LRLLLLLRLL (LLLLLLLLRR)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=11 / 32/100 best (4, 4, 3, 1, 3, 3, 4, 3, 2, 0) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -30), (('o0', 'ir0', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -30), (('o0', 'ir0', 0), 'o3', -40), (('o1', 'ir1', 0), 'o0', -45), (('o2', 'ir2', 0), 'o1', -45), (('o3', 'ir3', 0), 'o2', -50), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', 0)],
        "static": [],
    },
    # SC10:01  SLLRLLRLLL (LLLLLLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 27/100 best (2, 4, 4, 2, 3, 4, 2, 2, 0, 1) T=11 / 25/100 best (2, 4, 4, 2, 3, 4, 2, 2, 0, 1) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -35), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o0', -25), (('o0', 'ir0', 0), 'o3', -25), (('o3', 'ir3', 0), 'o2', -50), (('o1', 'ir1', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o2', -5)],
        "static": [],
    },
    # SC10:02  LLLLLLSRSL (LLLLLLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 24/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=11 / 33/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -35), (('o0', 'ir0', 0), 'o3', -50), (('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o2', -40), (('o2', 'ir2', 0), 'o1', -5), (('o1', 'ir1', 0), 'o3', -45), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', -5)],
        "static": [],
    },
    # SC10:03  LRRLLLRLLS (LLLLLLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 41/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=10 / 51/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', 0), (('o3', 'ir3', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -35), (('o2', 'ir2', 0), 'o1', -50), (('o0', 'ir0', 0), 'o3', -25), (('o2', 'ir2', 0), 'o3', -20), (('o1', 'ir1', 0), 'o0', -10), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o1', -50)],
        "static": [],
    },
    # SC10:04  LRSLRLLSLL (LLLLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 33/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=12 / 32/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -45), (('o0', 'ir0', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -10), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o2', -25), (('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', -25), (('o1', 'ir1', 0), 'o0', -10)],
        "static": [],
    },
    # SC10:05  SLLSLSLLRL (LLLLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=11 / 39/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -50), (('o1', 'ir1', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -10), (('o0', 'ir0', 0), 'o2', -20), (('o0', 'ir0', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', -45), (('o2', 'ir2', 0), 'o3', -20), (('o1', 'ir1', 0), 'o0', -50)],
        "static": [],
    },
    # SC10:06  RLRRLRLLLR (LLLLLRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=11 / 20/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -25), (('o1', 'ir1', 0), 'o2', -25), (('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o1', -50), (('o2', 'ir2', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -50), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o2', -10)],
        "static": [],
    },
    # SC10:07  LLSRLRLLRR (LLLLLRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=12 / 28/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -35), (('o1', 'ir1', 0), 'o3', -50), (('o0', 'ir0', 0), 'o1', -35), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o0', -50), (('o2', 'ir2', 0), 'o1', -20), (('o2', 'ir2', 0), 'o1', -50), (('o0', 'ir0', 0), 'o1', -20), (('o3', 'ir3', 0), 'o0', -15)],
        "static": [],
    },
    # SC10:08  SLLLLRRLRS (LLLLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 54/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=10 / 45/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', 0), (('o1', 'ir1', 0), 'o0', -25), (('o3', 'ir3', 0), 'o2', -35), (('o3', 'ir3', 0), 'o0', 0), (('o2', 'ir2', 0), 'o3', 0), (('o2', 'ir2', 0), 'o1', -30), (('o0', 'ir0', 0), 'o1', -30), (('o0', 'ir0', 0), 'o2', -50)],
        "static": [],
    },
    # SC10:09  LLRRLSSLLS (LLLLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 40/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=11 / 29/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -10), (('o3', 'ir3', 0), 'o0', -35), (('o1', 'ir1', 0), 'o2', -25), (('o0', 'ir0', 0), 'o3', -50), (('o0', 'ir0', 0), 'o2', 0), (('o1', 'ir1', 0), 'o3', -5), (('o2', 'ir2', 0), 'o1', -40), (('o3', 'ir3', 0), 'o2', -15), (('o0', 'ir0', 0), 'o2', -25)],
        "static": [],
    },
    # SC10:10  SLLRSLLLSS (LLLLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 35/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=11 / 34/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -30), (('o3', 'ir3', 0), 'o2', -5), (('o2', 'ir2', 0), 'o1', -5), (('o3', 'ir3', 0), 'o1', -20), (('o0', 'ir0', 0), 'o2', 0)],
        "static": [],
    },
    # SC10:11  LLSSSLLLSS (LLLLLSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 37/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=11 / 40/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -45), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o2', -30), (('o3', 'ir3', 0), 'o1', -45), (('o0', 'ir0', 0), 'o2', -50), (('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o2', -5), (('o0', 'ir0', 0), 'o3', -15), (('o2', 'ir2', 0), 'o0', -5), (('o1', 'ir1', 0), 'o3', -10)],
        "static": [],
    },
    # SC10:12  SLRLLRRRRL (LLLLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 32/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12 / 35/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -5), (('o0', 'ir0', 0), 'o3', -40), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -45), (('o2', 'ir2', 0), 'o3', -20), (('o3', 'ir3', 0), 'o0', -50), (('o0', 'ir0', 0), 'o1', -25), (('o3', 'ir3', 0), 'o2', -15)],
        "static": [],
    },
    # SC10:13  LLLLRSSRRR (LLLLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=12 / 16/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -30), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o2', -5), (('o3', 'ir3', 0), 'o2', -45), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', 0), (('o2', 'ir2', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o1', -10), (('o1', 'ir1', 0), 'o2', -10)],
        "static": [],
    },
    # SC10:14  LLLSSRLRSR (LLLLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 42/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=12 / 32/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -50), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -15), (('o2', 'ir2', 0), 'o0', -15), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -50), (('o3', 'ir3', 0), 'o1', -50), (('o3', 'ir3', 0), 'o0', 0)],
        "static": [],
    },
    # SC10:15  LRLSSRSLSL (LLLLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 45/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=12 / 61/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -50), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o1', -20), (('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o0', -35), (('o3', 'ir3', 0), 'o1', 0), (('o1', 'ir1', 0), 'o0', -15), (('o2', 'ir2', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', -45)],
        "static": [],
    },
]

conflict_scenarios_12_cars = [
    # SC12:00  LLLSLLLLSLLL (LLLLLLLLLLSS)  cc_conflict=True  delay plans solving it (r0/r1): 44/100 best (4, 0, 3, 0, 1, 3, 1, 3, 2, 6, 4, 0) T=11 / 40/100 best (4, 0, 3, 0, 1, 3, 1, 3, 2, 6, 4, 0) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o2', -20), (('o2', 'ir2', 0), 'o0', -25), (('o0', 'ir0', 0), 'o3', -30), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', 0), (('o1', 'ir1', 0), 'o0', -55), (('o1', 'ir1', 0), 'o0', -25)],
        "static": [],
    },
    # SC12:01  LLLLSSLSLLLL (LLLLLLLLLSSS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=12 / 15/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o1', -55), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o3', -20), (('o1', 'ir1', 0), 'o3', -20), (('o0', 'ir0', 0), 'o2', -50), (('o2', 'ir2', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -40), (('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -25), (('o3', 'ir3', 0), 'o2', -45)],
        "static": [],
    },
    # SC12:02  LLRRLLLLLRRL (LLLLLLLLRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=13 / 14/100 best (0, 6, 1, 3, 1, 2, 4, 1, 4, 1, 0, 6) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o1', 0), (('o2', 'ir2', 0), 'o1', -30), (('o0', 'ir0', 0), 'o1', -5), (('o0', 'ir0', 0), 'o1', -20), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -55), (('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o2', -20), (('o0', 'ir0', 0), 'o3', -50), (('o1', 'ir1', 0), 'o2', -45), (('o1', 'ir1', 0), 'o2', -30), (('o3', 'ir3', 0), 'o2', -55)],
        "static": [],
    },
    # SC12:03  LLSRRLLLRLLL (LLLLLLLLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 15/100 best (2, 6, 6, 1, 0, 6, 1, 0, 1, 2, 0, 0) T=13 / 16/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -55), (('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o3', -5), (('o1', 'ir1', 0), 'o2', -50), (('o3', 'ir3', 0), 'o0', -35), (('o1', 'ir1', 0), 'o0', -25), (('o0', 'ir0', 0), 'o3', -50), (('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', -20), (('o0', 'ir0', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', -50)],
        "static": [],
    },
    # SC12:04  LSLLLLLLLRRS (LLLLLLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=12 / 17/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', -45), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', -15), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -5), (('o1', 'ir1', 0), 'o2', -5), (('o0', 'ir0', 0), 'o1', -55), (('o3', 'ir3', 0), 'o1', -50)],
        "static": [],
    },
    # SC12:05  LLLRLLLSSLLS (LLLLLLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (6, 0, 0, 2, 1, 0, 1, 6, 1, 6, 1, 1) T=13 / 25/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o3', -5), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -50), (('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -25), (('o0', 'ir0', 0), 'o2', -55), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', -50), (('o0', 'ir0', 0), 'o3', -20), (('o0', 'ir0', 0), 'o2', -35)],
        "static": [],
    },
    # SC12:06  LLLLLRRRLRLS (LLLLLLLRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (6, 2, 4, 0, 4, 1, 3, 4, 0, 4, 2, 0) T=12 / 12/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -35), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -40), (('o1', 'ir1', 0), 'o0', -5), (('o1', 'ir1', 0), 'o2', -20), (('o2', 'ir2', 0), 'o3', -55), (('o3', 'ir3', 0), 'o0', -5), (('o2', 'ir2', 0), 'o1', -20), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o2', -20)],
        "static": [],
    },
    # SC12:07  LSLLRSLLLLRR (LLLLLLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (1, 0, 0, 1, 1, 6, 6, 1, 3, 2, 1, 4) T=13 / 15/100 best (0, 1, 3, 0, 3, 4, 6, 4, 6, 0, 2, 3) T=13
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o1', 'ir1', 0), 'o3', -55), (('o0', 'ir0', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -55), (('o3', 'ir3', 0), 'o0', -35), (('o2', 'ir2', 0), 'o0', 0), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o2', -55), (('o0', 'ir0', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o3', -45), (('o2', 'ir2', 0), 'o3', -30)],
        "static": [],
    },
    # SC12:08  LLRLSSLLLSLR (LLLLLLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=11 / 19/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -55), (('o3', 'ir3', 0), 'o2', 0), (('o1', 'ir1', 0), 'o2', 0), (('o1', 'ir1', 0), 'o0', -55), (('o0', 'ir0', 0), 'o2', -35), (('o0', 'ir0', 0), 'o2', -20), (('o3', 'ir3', 0), 'o2', -15), (('o2', 'ir2', 0), 'o1', -10), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -40), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -5)],
        "static": [],
    },
    # SC12:09  LRSLRLRLRRLL (LLLLLLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (6, 2, 4, 0, 4, 1, 3, 4, 0, 4, 2, 0) T=12 / 11/100 best (6, 2, 4, 0, 4, 1, 3, 4, 0, 4, 2, 0) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -45), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', 0), (('o0', 'ir0', 0), 'o1', -50), (('o1', 'ir1', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', -55), (('o0', 'ir0', 0), 'o3', 0), (('o3', 'ir3', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -30), (('o2', 'ir2', 0), 'o1', -55), (('o1', 'ir1', 0), 'o0', -10)],
        "static": [],
    },
    # SC12:10  RRLLLRSLLSRL (LLLLLLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=13 / 39/100 best (0, 2, 2, 3, 4, 1, 2, 0, 2, 6, 4, 1) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -25), (('o2', 'ir2', 0), 'o3', -55), (('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -15), (('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -55), (('o0', 'ir0', 0), 'o2', -10), (('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o2', -35), (('o1', 'ir1', 0), 'o3', -40), (('o3', 'ir3', 0), 'o0', -50), (('o1', 'ir1', 0), 'o0', -10)],
        "static": [],
    },
    # SC12:11  LLSSLRLLSRRL (LLLLLLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=12 / 11/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -50), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -55), (('o3', 'ir3', 0), 'o1', 0), (('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', -40), (('o0', 'ir0', 0), 'o1', -15), (('o0', 'ir0', 0), 'o1', 0), (('o0', 'ir0', 0), 'o3', -30)],
        "static": [],
    },
    # SC12:12  LLSSLLLRLRSS (LLLLLLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (1, 0, 0, 1, 1, 6, 6, 1, 3, 2, 1, 4) T=13 / 16/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', -55), (('o0', 'ir0', 0), 'o2', -10), (('o3', 'ir3', 0), 'o1', -30), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -15), (('o2', 'ir2', 0), 'o3', -50), (('o2', 'ir2', 0), 'o1', -10), (('o2', 'ir2', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -25), (('o3', 'ir3', 0), 'o1', -55)],
        "static": [],
    },
    # SC12:13  LLSSLLSLRLSS (LLLLLLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=11 / 28/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o3', -10), (('o2', 'ir2', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', -50), (('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o3', -30), (('o3', 'ir3', 0), 'o2', -50), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o1', -55), (('o3', 'ir3', 0), 'o1', -5), (('o3', 'ir3', 0), 'o1', -20)],
        "static": [],
    },
    # SC12:14  LSSSSLLLLSSL (LLLLLLSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 26/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=12 / 33/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -25), (('o0', 'ir0', 0), 'o2', -20), (('o1', 'ir1', 0), 'o3', -15), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o3', -50), (('o3', 'ir3', 0), 'o2', -55), (('o2', 'ir2', 0), 'o1', -55), (('o2', 'ir2', 0), 'o1', -5), (('o0', 'ir0', 0), 'o3', -35), (('o2', 'ir2', 0), 'o0', -30), (('o3', 'ir3', 0), 'o1', -40), (('o0', 'ir0', 0), 'o3', 0)],
        "static": [],
    },
    # SC12:15  LLRRRLRRRRLL (LLLLLRRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (3, 1, 1, 4, 3, 4, 2, 1, 1, 3, 1, 6) T=12 / 30/100 best (3, 1, 1, 4, 3, 4, 2, 1, 1, 3, 1, 6) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o2', -5), (('o3', 'ir3', 0), 'o0', -20), (('o3', 'ir3', 0), 'o0', -45), (('o0', 'ir0', 0), 'o3', -35), (('o2', 'ir2', 0), 'o3', -55), (('o1', 'ir1', 0), 'o2', -50), (('o0', 'ir0', 0), 'o1', -55), (('o2', 'ir2', 0), 'o3', -5), (('o0', 'ir0', 0), 'o3', -10), (('o3', 'ir3', 0), 'o2', -5)],
        "static": [],
    },
]

# Roundabout conflict pools (layouts RB8 / RB10 / RB12, env config["road"] = "roundabout",
# highwayenv/roads.py), built by scripts/build_conflict_pool_n.py exactly as SC8 / SC10 / SC12.
conflict_scenarios_rb8 = [
]

conflict_scenarios_rb10 = [
]

conflict_scenarios_rb12 = [
]

# Double-intersection conflict pools (layouts DI8 / DI10 / DI12, env config["road"] = "double",
# highwayenv/roads.py): lane keys carry the junction prefix ("A_o0", ...); 2 variants per base
# (identity, half-turn), built by scripts/build_conflict_pool_n.py.
conflict_scenarios_di8 = [
    # DI8:00  LLSLLLLR (LLLLLLRS)  cc_conflict=True  delay plans solving it (r0/r1): 71/100 best (2, 2, 2, 2, 2, 2, 4, 1) T=12 / 71/100 best (2, 2, 2, 2, 2, 2, 4, 1) T=12
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o2', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -15), (('A_o1', 'A_ir1', 0), 'B_o3', -30), (('B_o2', 'B_ir2', 0), 'A_o0', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -25), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('B_o3', 'B_ir3', 0), 'B_o2', 0), (('B_o0', 'B_ir0', 0), 'A_o1', -10)],
        "static": [],
    },
    # DI8:01  LRLLLLLS (LLLLLLRS)  cc_conflict=True  delay plans solving it (r0/r1): 66/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 66/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -20), (('A_o1', 'A_ir1', 0), 'A_o2', -30), (('B_o2', 'B_ir2', 0), 'A_o2', -40), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('A_o1', 'A_ir1', 0), 'A_o0', -15), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('A_o0', 'A_ir0', 0), 'B_o2', -35), (('A_o2', 'A_ir2', 0), 'A_o0', -35)],
        "static": [],
    },
    # DI8:02  SLLSLLLL (LLLLLLSS)  cc_conflict=True  delay plans solving it (r0/r1): 68/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13 / 68/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -35), (('B_o0', 'B_ir0', 0), 'B_o3', -5), (('B_o2', 'B_ir2', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -30), (('A_o1', 'A_ir1', 0), 'A_o0', 0), (('B_o0', 'B_ir0', 0), 'B_o3', -20), (('A_o0', 'A_ir0', 0), 'B_o2', -25), (('A_o2', 'A_ir2', 0), 'A_o1', -35)],
        "static": [],
    },
    # DI8:03  SRLLLLLR (LLLLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13 / 53/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o0', -35), (('A_o2', 'A_ir2', 0), 'B_o0', -40), (('B_o2', 'B_ir2', 0), 'A_o0', -40), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('B_o0', 'B_ir0', 0), 'B_o3', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -40), (('A_o0', 'A_ir0', 0), 'B_o3', -15), (('B_o2', 'B_ir2', 0), 'B_o3', -10)],
        "static": [],
    },
    # DI8:04  RLRLLSLL (LLLLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 67/100 best (0, 0, 6, 3, 2, 3, 0, 1) T=12 / 67/100 best (0, 0, 6, 3, 2, 3, 0, 1) T=12
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o0', 0), (('A_o0', 'A_ir0', 0), 'B_o0', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -40), (('B_o3', 'B_ir3', 0), 'B_o2', -15), (('A_o1', 'A_ir1', 0), 'A_o0', -25), (('B_o2', 'B_ir2', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'B_o0', -30), (('B_o2', 'B_ir2', 0), 'A_o1', 0)],
        "static": [],
    },
    # DI8:05  LLLRLLSS (LLLLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 71/100 best (0, 6, 4, 1, 3, 2, 0, 0) T=12 / 71/100 best (0, 6, 4, 1, 3, 2, 0, 0) T=12
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o2', -30), (('A_o2', 'A_ir2', 0), 'A_o1', 0), (('B_o0', 'B_ir0', 0), 'B_o3', -20), (('B_o2', 'B_ir2', 0), 'B_o3', -20), (('A_o2', 'A_ir2', 0), 'A_o1', -15), (('A_o0', 'A_ir0', 0), 'B_o2', -5), (('A_o1', 'A_ir1', 0), 'B_o3', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -5)],
        "static": [],
    },
    # DI8:06  SLLLSLLS (LLLLLSSS)  cc_conflict=True  delay plans solving it (r0/r1): 51/100 best (0, 6, 4, 1, 3, 2, 0, 0) T=12 / 51/100 best (0, 6, 4, 1, 3, 2, 0, 0) T=12
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -15), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -20), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'B_o2', -5), (('B_o2', 'B_ir2', 0), 'A_o1', -35), (('A_o0', 'A_ir0', 0), 'B_o0', -30), (('B_o3', 'B_ir3', 0), 'A_o0', -30)],
        "static": [],
    },
    # DI8:07  RLRLRRLL (LLLLRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 49/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=12 / 49/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=12
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o3', -15), (('A_o0', 'A_ir0', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'A_o0', -20), (('B_o3', 'B_ir3', 0), 'B_o0', 0), (('B_o2', 'B_ir2', 0), 'B_o3', -30), (('B_o0', 'B_ir0', 0), 'B_o3', -10), (('B_o0', 'B_ir0', 0), 'B_o3', -25)],
        "static": [],
    },
    # DI8:08  LLLRRLRS (LLLLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 46/100 best (1, 1, 1, 0, 1, 6, 0, 1) T=11 / 45/100 best (1, 1, 1, 0, 1, 6, 0, 1) T=11
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o2', -15), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o0', -15), (('B_o0', 'B_ir0', 0), 'A_o2', -20), (('A_o1', 'A_ir1', 0), 'A_o0', -5), (('B_o3', 'B_ir3', 0), 'B_o0', 0), (('B_o3', 'B_ir3', 0), 'A_o1', -25)],
        "static": [],
    },
    # DI8:09  LSLSRLRL (LLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 58/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=12 / 58/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=12
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o0', -25), (('B_o3', 'B_ir3', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -40), (('B_o3', 'B_ir3', 0), 'A_o1', -10), (('A_o0', 'A_ir0', 0), 'A_o1', -5), (('B_o2', 'B_ir2', 0), 'A_o1', -40), (('B_o0', 'B_ir0', 0), 'A_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o3', 0)],
        "static": [],
    },
    # DI8:10  LLLLSSSR (LLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 41/100 best (3, 4, 2, 1, 1, 0, 2, 3) T=13 / 39/100 best (3, 4, 2, 1, 1, 0, 2, 3) T=13
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'B_o2', -40), (('A_o0', 'A_ir0', 0), 'A_o2', -25), (('A_o1', 'A_ir1', 0), 'B_o2', -5), (('B_o3', 'B_ir3', 0), 'A_o2', -35), (('A_o2', 'A_ir2', 0), 'B_o2', -10)],
        "static": [],
    },
    # DI8:11  LRRLRLRR (LLLRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 50/100 best (2, 0, 0, 3, 0, 2, 6, 2) T=13 / 52/100 best (2, 0, 0, 3, 0, 2, 6, 2) T=13
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o2', -40), (('A_o2', 'A_ir2', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o0', -10), (('A_o1', 'A_ir1', 0), 'A_o0', -10), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('B_o3', 'B_ir3', 0), 'B_o0', -20), (('B_o3', 'B_ir3', 0), 'B_o0', -35)],
        "static": [],
    },
    # DI8:12  RRSLRRLL (LLLRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 44/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=14 / 44/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o0', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o0', -5), (('A_o0', 'A_ir0', 0), 'B_o2', -40), (('A_o2', 'A_ir2', 0), 'B_o3', 0), (('B_o3', 'B_ir3', 0), 'B_o0', -10), (('B_o2', 'B_ir2', 0), 'A_o0', 0), (('A_o0', 'A_ir0', 0), 'B_o0', 0)],
        "static": [],
    },
    # DI8:13  RLSLRLSR (LLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13 / 26/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o0', -25), (('B_o2', 'B_ir2', 0), 'A_o0', -35), (('A_o0', 'A_ir0', 0), 'A_o2', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o3', -30), (('A_o0', 'A_ir0', 0), 'B_o0', -15), (('A_o1', 'A_ir1', 0), 'B_o3', -10), (('B_o0', 'B_ir0', 0), 'A_o2', 0)],
        "static": [],
    },
    # DI8:14  SRSLSLLR (LLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 57/100 best (1, 0, 3, 2, 1, 4, 1, 2) T=11 / 56/100 best (1, 0, 3, 2, 1, 4, 1, 2) T=11
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o1', -10), (('A_o2', 'A_ir2', 0), 'A_o0', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -15), (('B_o0', 'B_ir0', 0), 'B_o3', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('A_o0', 'A_ir0', 0), 'A_o1', -5)],
        "static": [],
    },
    # DI8:15  SLSLLSRS (LLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (1, 3, 2, 1, 2, 2, 4, 0) T=13 / 53/100 best (1, 3, 2, 1, 2, 2, 4, 0) T=13
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'B_o0', -5), (('B_o3', 'B_ir3', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o2', -30), (('A_o0', 'A_ir0', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o2', -30), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('B_o0', 'B_ir0', 0), 'A_o2', -15), (('A_o0', 'A_ir0', 0), 'A_o2', -20)],
        "static": [],
    },
    # DI8:16  LRRSRLRR (LLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 36/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13 / 36/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o0', -40), (('B_o0', 'B_ir0', 0), 'A_o1', -25), (('B_o0', 'B_ir0', 0), 'A_o1', -40), (('A_o1', 'A_ir1', 0), 'B_o0', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -15), (('B_o2', 'B_ir2', 0), 'A_o0', -15), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('A_o2', 'A_ir2', 0), 'B_o0', -20)],
        "static": [],
    },
    # DI8:17  SRLRRLRS (LLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 40/100 best (0, 3, 0, 1, 1, 0, 6, 3) T=13 / 40/100 best (0, 3, 0, 1, 1, 0, 6, 3) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -5), (('B_o0', 'B_ir0', 0), 'A_o2', -30), (('A_o0', 'A_ir0', 0), 'B_o2', -25), (('A_o2', 'A_ir2', 0), 'B_o2', -30), (('B_o0', 'B_ir0', 0), 'A_o0', -5), (('A_o2', 'A_ir2', 0), 'A_o1', -15), (('B_o3', 'B_ir3', 0), 'B_o0', -35), (('B_o3', 'B_ir3', 0), 'A_o0', -20)],
        "static": [],
    },
    # DI8:18  SRRSRLLS (LLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 40/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=14 / 38/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('A_o2', 'A_ir2', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -35), (('A_o2', 'A_ir2', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o0', -35), (('B_o2', 'B_ir2', 0), 'A_o2', -10), (('A_o1', 'A_ir1', 0), 'B_o3', -20)],
        "static": [],
    },
    # DI8:19  SLRSSRSL (LLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 52/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=12 / 53/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=12
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -40), (('B_o3', 'B_ir3', 0), 'B_o2', -20), (('A_o0', 'A_ir0', 0), 'A_o1', -15), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('B_o2', 'B_ir2', 0), 'B_o0', -35), (('B_o2', 'B_ir2', 0), 'B_o3', -5), (('A_o1', 'A_ir1', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o3', -30)],
        "static": [],
    },
    # DI8:20  LLSSSRSS (LLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 51/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13 / 52/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o0', -40), (('A_o0', 'A_ir0', 0), 'B_o3', -5), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'B_o3', -20), (('B_o3', 'B_ir3', 0), 'A_o1', -5), (('A_o2', 'A_ir2', 0), 'B_o0', -25), (('B_o0', 'B_ir0', 0), 'B_o2', -40), (('B_o2', 'B_ir2', 0), 'B_o0', -15)],
        "static": [],
    },
    # DI8:21  RLRRSRRR (LRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 33/100 best (1, 4, 0, 6, 2, 3, 4, 0) T=12 / 34/100 best (1, 4, 0, 6, 2, 3, 4, 0) T=12
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -40), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('A_o0', 'A_ir0', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'B_o0', 0), (('A_o1', 'A_ir1', 0), 'A_o2', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('B_o0', 'B_ir0', 0), 'A_o2', -30)],
        "static": [],
    },
    # DI8:22  RRLSRRRS (LRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 45/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=13 / 46/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o1', -5), (('A_o2', 'A_ir2', 0), 'B_o3', -10), (('A_o0', 'A_ir0', 0), 'B_o3', -30), (('A_o1', 'A_ir1', 0), 'B_o0', -15), (('B_o2', 'B_ir2', 0), 'B_o3', 0), (('A_o0', 'A_ir0', 0), 'A_o1', -10), (('A_o2', 'A_ir2', 0), 'B_o3', -30), (('B_o3', 'B_ir3', 0), 'A_o0', -30)],
        "static": [],
    },
    # DI8:23  SRRLSRSR (LRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (1, 4, 2, 4, 0, 4, 1, 1) T=13 / 13/100 best (1, 4, 2, 4, 0, 4, 1, 1) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -30), (('B_o2', 'B_ir2', 0), 'B_o3', -15), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'A_o2', 0), (('A_o0', 'A_ir0', 0), 'A_o2', 0), (('B_o0', 'B_ir0', 0), 'A_o2', -10), (('A_o1', 'A_ir1', 0), 'B_o2', -25), (('A_o2', 'A_ir2', 0), 'B_o0', -35)],
        "static": [],
    },
    # DI8:24  SSRRRSSL (LRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 37/100 best (1, 1, 1, 0, 1, 6, 0, 1) T=12 / 37/100 best (1, 1, 1, 0, 1, 6, 0, 1) T=12
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'B_o0', -5), (('A_o1', 'A_ir1', 0), 'B_o3', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('B_o0', 'B_ir0', 0), 'A_o2', -20), (('A_o2', 'A_ir2', 0), 'B_o0', -30), (('A_o0', 'A_ir0', 0), 'A_o2', -35), (('B_o3', 'B_ir3', 0), 'A_o2', -10), (('B_o2', 'B_ir2', 0), 'A_o1', -35)],
        "static": [],
    },
    # DI8:25  SRRLSSSS (LRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (1, 1, 2, 6, 0, 2, 4, 0) T=12 / 30/100 best (1, 1, 2, 6, 0, 2, 4, 0) T=12
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'A_o0', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -10), (('A_o2', 'A_ir2', 0), 'A_o1', -25), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'B_o0', -5), (('B_o2', 'B_ir2', 0), 'B_o0', 0), (('B_o2', 'B_ir2', 0), 'B_o0', -15)],
        "static": [],
    },
    # DI8:26  LSSRSSSS (LRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 48/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13 / 48/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -10), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'B_o3', -40), (('B_o2', 'B_ir2', 0), 'B_o3', -5), (('A_o1', 'A_ir1', 0), 'B_o0', 0), (('B_o3', 'B_ir3', 0), 'A_o0', -5), (('A_o2', 'A_ir2', 0), 'A_o0', -25), (('B_o0', 'B_ir0', 0), 'B_o2', -35)],
        "static": [],
    },
    # DI8:27  SSSSLSSS (LSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 64/100 best (1, 0, 3, 2, 2, 3, 0, 3) T=12 / 64/100 best (1, 0, 3, 2, 2, 3, 0, 3) T=12
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o2', -15), (('A_o1', 'A_ir1', 0), 'B_o3', -35), (('A_o2', 'A_ir2', 0), 'A_o0', -20), (('B_o3', 'B_ir3', 0), 'A_o2', -40), (('B_o2', 'B_ir2', 0), 'A_o0', -25), (('B_o2', 'B_ir2', 0), 'B_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o0', 0)],
        "static": [],
    },
    # DI8:28  RRRRRRSR (RRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 24/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13 / 23/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=13
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'A_o1', -25), (('A_o1', 'A_ir1', 0), 'A_o2', 0), (('A_o1', 'A_ir1', 0), 'A_o2', -25), (('B_o0', 'B_ir0', 0), 'A_o0', -35), (('A_o2', 'A_ir2', 0), 'B_o3', -20), (('A_o2', 'A_ir2', 0), 'B_o0', 0), (('B_o3', 'B_ir3', 0), 'A_o0', -15), (('B_o0', 'B_ir0', 0), 'A_o2', -5)],
        "static": [],
    },
    # DI8:29  RRRRRRSS (RRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 24/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=14 / 25/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=14
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o2', -20), (('A_o2', 'A_ir2', 0), 'B_o2', -35), (('B_o2', 'B_ir2', 0), 'B_o3', -5), (('A_o2', 'A_ir2', 0), 'B_o2', -5), (('B_o0', 'B_ir0', 0), 'A_o1', -35), (('B_o0', 'B_ir0', 0), 'A_o0', -5), (('A_o1', 'A_ir1', 0), 'B_o3', -20), (('A_o1', 'A_ir1', 0), 'B_o2', -5)],
        "static": [],
    },
    # DI8:30  SRRRSSRS (RRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 56/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13 / 58/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=13
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'A_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o3', 0), (('A_o2', 'A_ir2', 0), 'B_o3', -35), (('B_o3', 'B_ir3', 0), 'B_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o0', 0), (('B_o0', 'B_ir0', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -30)],
        "static": [],
    },
    # DI8:31  RSSRSSSR (RRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 53/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 52/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o1', -5), (('B_o2', 'B_ir2', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -25), (('A_o1', 'A_ir1', 0), 'A_o2', -15), (('B_o3', 'B_ir3', 0), 'A_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o0', -40), (('A_o2', 'A_ir2', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o3', 0)],
        "static": [],
    },
]

conflict_scenarios_di10 = [
    # DI10:00  LLLRLSLLLR (LLLLLLLRRS)  cc_conflict=True  delay plans solving it (r0/r1): 44/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=13 / 45/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=13
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'A_o1', -50), (('B_o2', 'B_ir2', 0), 'A_o0', -45), (('A_o1', 'A_ir1', 0), 'A_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o0', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -15), (('A_o2', 'A_ir2', 0), 'A_o0', -30), (('A_o2', 'A_ir2', 0), 'A_o1', -15), (('A_o0', 'A_ir0', 0), 'B_o3', -25), (('B_o0', 'B_ir0', 0), 'B_o3', -25), (('A_o0', 'A_ir0', 0), 'A_o1', -10)],
        "static": [],
    },
    # DI10:01  LSLRLLSLLL (LLLLLLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 65/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=13 / 65/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=13
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('B_o3', 'B_ir3', 0), 'B_o2', 0), (('B_o3', 'B_ir3', 0), 'B_o0', -20), (('A_o1', 'A_ir1', 0), 'A_o0', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -50), (('A_o1', 'A_ir1', 0), 'B_o3', -10), (('A_o0', 'A_ir0', 0), 'B_o0', -20), (('A_o2', 'A_ir2', 0), 'A_o1', -20), (('B_o2', 'B_ir2', 0), 'A_o1', -40)],
        "static": [],
    },
    # DI10:02  SLSLLSLLLL (LLLLLLLSSS)  cc_conflict=True  delay plans solving it (r0/r1): 33/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=14 / 34/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=14
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o2', -35), (('A_o2', 'A_ir2', 0), 'A_o1', -15), (('A_o1', 'A_ir1', 0), 'B_o3', -10), (('B_o2', 'B_ir2', 0), 'A_o0', -40), (('A_o2', 'A_ir2', 0), 'A_o1', 0), (('A_o0', 'A_ir0', 0), 'A_o2', -5), (('A_o0', 'A_ir0', 0), 'B_o2', -50), (('A_o0', 'A_ir0', 0), 'B_o0', -35), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('B_o2', 'B_ir2', 0), 'A_o2', -20)],
        "static": [],
    },
    # DI10:03  LLRLLLLRRR (LLLLLLRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 64/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=13 / 62/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=13
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'A_o1', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -20), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o3', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -35), (('B_o2', 'B_ir2', 0), 'A_o0', -15), (('B_o0', 'B_ir0', 0), 'B_o3', -5), (('B_o3', 'B_ir3', 0), 'B_o0', -50), (('A_o2', 'A_ir2', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'A_o2', -10)],
        "static": [],
    },
    # DI10:04  LLLLLSRRRL (LLLLLLRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=14 / 19/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'B_o2', -45), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('B_o2', 'B_ir2', 0), 'A_o2', -45), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('A_o0', 'A_ir0', 0), 'B_o0', -50), (('A_o1', 'A_ir1', 0), 'B_o3', -35), (('A_o2', 'A_ir2', 0), 'B_o0', -50), (('B_o0', 'B_ir0', 0), 'A_o2', -35), (('A_o0', 'A_ir0', 0), 'A_o1', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -25)],
        "static": [],
    },
    # DI10:05  SRRLSLLLLL (LLLLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 21/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=13 / 22/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=13
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o0', -30), (('A_o2', 'A_ir2', 0), 'B_o2', -50), (('A_o0', 'A_ir0', 0), 'A_o1', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('B_o0', 'B_ir0', 0), 'B_o3', -15), (('A_o0', 'A_ir0', 0), 'B_o0', -40), (('B_o0', 'B_ir0', 0), 'B_o3', -50), (('B_o2', 'B_ir2', 0), 'A_o2', -10)],
        "static": [],
    },
    # DI10:06  LLRSLLSSLL (LLLLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 29/100 best (2, 2, 0, 6, 2, 0, 2, 3, 3, 2) T=14 / 29/100 best (2, 2, 0, 6, 2, 0, 2, 3, 3, 2) T=14
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -45), (('B_o2', 'B_ir2', 0), 'A_o2', -25), (('B_o0', 'B_ir0', 0), 'A_o0', -25), (('A_o1', 'A_ir1', 0), 'B_o0', -5), (('B_o2', 'B_ir2', 0), 'A_o2', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -20), (('B_o0', 'B_ir0', 0), 'B_o2', -45), (('B_o3', 'B_ir3', 0), 'A_o2', -50), (('A_o2', 'A_ir2', 0), 'A_o1', -10), (('B_o2', 'B_ir2', 0), 'A_o2', 0)],
        "static": [],
    },
    # DI10:07  RRLLLRRRLL (LLLLLRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 48/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=13 / 47/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=13
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'B_o3', -35), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'A_o0', -20), (('A_o0', 'A_ir0', 0), 'B_o2', -35), (('B_o0', 'B_ir0', 0), 'B_o3', -15), (('B_o0', 'B_ir0', 0), 'A_o2', -50), (('A_o0', 'A_ir0', 0), 'A_o1', 0), (('A_o1', 'A_ir1', 0), 'A_o2', -10), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -35)],
        "static": [],
    },
    # DI10:08  SRLLLLRRLR (LLLLLRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 33/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=14 / 37/100 best (2, 2, 0, 2, 4, 1, 4, 1, 1, 3) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -45), (('B_o3', 'B_ir3', 0), 'B_o0', -30), (('B_o0', 'B_ir0', 0), 'B_o3', -40), (('A_o2', 'A_ir2', 0), 'A_o1', -45), (('B_o2', 'B_ir2', 0), 'A_o0', -35), (('A_o0', 'A_ir0', 0), 'B_o3', -5), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('B_o2', 'B_ir2', 0), 'B_o3', -50), (('A_o0', 'A_ir0', 0), 'B_o3', -45), (('A_o2', 'A_ir2', 0), 'B_o3', -5)],
        "static": [],
    },
    # DI10:09  LRLLSRSLLR (LLLLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=15 / 28/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=15
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -10), (('B_o0', 'B_ir0', 0), 'A_o0', -5), (('A_o2', 'A_ir2', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'B_o2', -50), (('B_o3', 'B_ir3', 0), 'A_o2', -15), (('B_o0', 'B_ir0', 0), 'A_o0', -40), (('A_o2', 'A_ir2', 0), 'A_o0', -50), (('B_o2', 'B_ir2', 0), 'A_o0', -10), (('B_o2', 'B_ir2', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'B_o0', -45)],
        "static": [],
    },
    # DI10:10  SLRRSLLLLS (LLLLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=13 / 23/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'B_o2', 0), (('A_o1', 'A_ir1', 0), 'A_o0', -30), (('A_o0', 'A_ir0', 0), 'A_o1', -40), (('A_o2', 'A_ir2', 0), 'B_o2', -45), (('A_o1', 'A_ir1', 0), 'B_o3', -10), (('B_o2', 'B_ir2', 0), 'A_o2', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -35), (('A_o2', 'A_ir2', 0), 'A_o1', -5), (('A_o0', 'A_ir0', 0), 'B_o3', -20), (('B_o2', 'B_ir2', 0), 'B_o0', -50)],
        "static": [],
    },
    # DI10:11  LSLLLRSSSL (LLLLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=13 / 25/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'B_o2', -5), (('B_o0', 'B_ir0', 0), 'B_o2', -5), (('B_o3', 'B_ir3', 0), 'B_o2', -45), (('A_o2', 'A_ir2', 0), 'A_o1', -50), (('B_o0', 'B_ir0', 0), 'B_o3', -30), (('B_o2', 'B_ir2', 0), 'B_o3', -20), (('A_o1', 'A_ir1', 0), 'B_o2', -45), (('B_o2', 'B_ir2', 0), 'B_o0', -50), (('A_o1', 'A_ir1', 0), 'B_o3', 0), (('A_o0', 'A_ir0', 0), 'B_o3', -20)],
        "static": [],
    },
    # DI10:12  SLLSLSLSSL (LLLLLSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 37/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=14 / 37/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -45), (('A_o2', 'A_ir2', 0), 'A_o1', -30), (('A_o0', 'A_ir0', 0), 'B_o0', -20), (('A_o1', 'A_ir1', 0), 'B_o2', -10), (('B_o2', 'B_ir2', 0), 'A_o1', 0), (('B_o3', 'B_ir3', 0), 'A_o0', -25), (('B_o2', 'B_ir2', 0), 'A_o2', -25), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('B_o0', 'B_ir0', 0), 'B_o2', -45), (('A_o0', 'A_ir0', 0), 'B_o0', -40)],
        "static": [],
    },
    # DI10:13  LRLRLRRRLR (LLLLRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 41/100 best (0, 6, 3, 6, 3, 4, 3, 2, 0, 2) T=14 / 40/100 best (0, 6, 3, 6, 3, 4, 3, 2, 0, 2) T=14
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o2', -45), (('B_o3', 'B_ir3', 0), 'B_o0', 0), (('B_o2', 'B_ir2', 0), 'A_o0', -50), (('A_o1', 'A_ir1', 0), 'A_o2', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -30), (('A_o1', 'A_ir1', 0), 'A_o2', -45), (('A_o2', 'A_ir2', 0), 'B_o3', -25), (('A_o0', 'A_ir0', 0), 'A_o1', -10), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('B_o0', 'B_ir0', 0), 'A_o0', -50)],
        "static": [],
    },
    # DI10:14  RLSLLLRRRR (LLLLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (4, 1, 2, 0, 6, 0, 1, 3, 2, 1) T=14 / 20/100 best (4, 1, 2, 0, 6, 0, 1, 3, 2, 1) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o0', 0), (('B_o2', 'B_ir2', 0), 'A_o1', -30), (('B_o3', 'B_ir3', 0), 'A_o2', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -25), (('A_o0', 'A_ir0', 0), 'B_o3', -30), (('A_o2', 'A_ir2', 0), 'B_o3', -5), (('A_o2', 'A_ir2', 0), 'B_o0', -50), (('A_o1', 'A_ir1', 0), 'A_o2', -40), (('B_o3', 'B_ir3', 0), 'B_o0', -50)],
        "static": [],
    },
    # DI10:15  LLRRLSRRSL (LLLLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 32/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=13 / 32/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=13
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o1', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -10), (('B_o3', 'B_ir3', 0), 'B_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'A_o0', -25), (('B_o0', 'B_ir0', 0), 'B_o2', -45), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'A_o1', 0), (('B_o2', 'B_ir2', 0), 'B_o0', -50), (('A_o1', 'A_ir1', 0), 'A_o0', -35)],
        "static": [],
    },
    # DI10:16  LLRLLSRSRS (LLLLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 38/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=14 / 38/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'B_o3', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('A_o0', 'A_ir0', 0), 'A_o1', -50), (('B_o2', 'B_ir2', 0), 'A_o0', -20), (('B_o2', 'B_ir2', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('B_o0', 'B_ir0', 0), 'A_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o0', -20), (('B_o2', 'B_ir2', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'B_o2', -20)],
        "static": [],
    },
    # DI10:17  RSLSLSLRLS (LLLLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=13 / 19/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=13
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o3', -35), (('B_o3', 'B_ir3', 0), 'A_o2', -30), (('B_o2', 'B_ir2', 0), 'A_o0', -40), (('B_o0', 'B_ir0', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'A_o2', -25), (('A_o1', 'A_ir1', 0), 'B_o2', -15), (('B_o2', 'B_ir2', 0), 'A_o1', -10), (('A_o2', 'A_ir2', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'B_o2', -25), (('B_o0', 'B_ir0', 0), 'B_o2', -20)],
        "static": [],
    },
    # DI10:18  LLSSSLRSLS (LLLLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=15 / 23/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o2', -45), (('B_o2', 'B_ir2', 0), 'A_o1', -10), (('B_o3', 'B_ir3', 0), 'A_o0', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('A_o0', 'A_ir0', 0), 'B_o3', -25), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('A_o1', 'A_ir1', 0), 'B_o3', -30), (('B_o0', 'B_ir0', 0), 'B_o3', -10), (('A_o1', 'A_ir1', 0), 'B_o2', -5)],
        "static": [],
    },
    # DI10:19  SSLSLSLSLS (LLLLSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 46/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=13 / 46/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'B_o2', -50), (('B_o3', 'B_ir3', 0), 'A_o2', -35), (('B_o3', 'B_ir3', 0), 'B_o2', -20), (('B_o2', 'B_ir2', 0), 'B_o0', -20), (('A_o0', 'A_ir0', 0), 'B_o2', -45), (('B_o3', 'B_ir3', 0), 'A_o1', -5), (('B_o0', 'B_ir0', 0), 'B_o3', -10), (('A_o1', 'A_ir1', 0), 'B_o0', -50), (('B_o2', 'B_ir2', 0), 'A_o2', -40), (('A_o0', 'A_ir0', 0), 'A_o2', -5)],
        "static": [],
    },
    # DI10:20  RSLRLLRRRR (LLLRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (1, 3, 2, 4, 3, 1, 6, 0, 1, 4) T=16 / 13/100 best (1, 3, 2, 4, 3, 1, 6, 0, 1, 4) T=16
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o2', -15), (('B_o3', 'B_ir3', 0), 'A_o0', -35), (('A_o0', 'A_ir0', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o2', 0), (('A_o0', 'A_ir0', 0), 'B_o0', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('A_o1', 'A_ir1', 0), 'A_o2', -10), (('A_o2', 'A_ir2', 0), 'B_o3', -40), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o0', 'B_ir0', 0), 'A_o1', -35)],
        "static": [],
    },
    # DI10:21  LRSLRRRSRL (LLLRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 10/100 best (1, 1, 6, 3, 3, 2, 3, 0, 3, 4) T=15 / 11/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o0', -30), (('B_o2', 'B_ir2', 0), 'B_o3', -10), (('B_o3', 'B_ir3', 0), 'A_o0', -15), (('A_o2', 'A_ir2', 0), 'A_o1', -50), (('B_o0', 'B_ir0', 0), 'A_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o2', -10), (('A_o2', 'A_ir2', 0), 'B_o3', -5), (('A_o1', 'A_ir1', 0), 'B_o0', -50), (('A_o2', 'A_ir2', 0), 'B_o0', -35), (('A_o0', 'A_ir0', 0), 'B_o0', -40)],
        "static": [],
    },
    # DI10:22  LRRSRSRSLL (LLLRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (3, 4, 1, 4, 2, 1, 1, 0, 4, 0) T=12 / 25/100 best (3, 4, 1, 4, 2, 1, 1, 0, 4, 0) T=12
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o2', 0), (('B_o3', 'B_ir3', 0), 'B_o0', -5), (('A_o2', 'A_ir2', 0), 'B_o3', -35), (('A_o0', 'A_ir0', 0), 'A_o2', -30), (('B_o0', 'B_ir0', 0), 'A_o0', -35), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o2', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -30), (('A_o2', 'A_ir2', 0), 'A_o1', -5)],
        "static": [],
    },
    # DI10:23  LRSLRSSLSR (LLLRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=14 / 16/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=14
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o0', -40), (('A_o2', 'A_ir2', 0), 'B_o0', -40), (('B_o2', 'B_ir2', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'B_o0', -5), (('A_o2', 'A_ir2', 0), 'B_o3', -15), (('B_o3', 'B_ir3', 0), 'A_o1', -50), (('B_o3', 'B_ir3', 0), 'A_o2', -5), (('B_o0', 'B_ir0', 0), 'B_o3', -40), (('A_o0', 'A_ir0', 0), 'A_o2', -50), (('B_o0', 'B_ir0', 0), 'A_o0', -10)],
        "static": [],
    },
    # DI10:24  LRLLSSSRSS (LLLRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (3, 1, 4, 3, 2, 0, 3, 2, 2, 4) T=15 / 30/100 best (3, 1, 4, 3, 2, 0, 3, 2, 2, 4) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o0', -40), (('B_o0', 'B_ir0', 0), 'A_o1', -5), (('A_o0', 'A_ir0', 0), 'B_o3', -50), (('A_o0', 'A_ir0', 0), 'B_o3', -15), (('B_o3', 'B_ir3', 0), 'A_o1', -45), (('A_o1', 'A_ir1', 0), 'B_o3', -30), (('B_o3', 'B_ir3', 0), 'A_o1', -15), (('A_o2', 'A_ir2', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'B_o2', -50), (('B_o2', 'B_ir2', 0), 'B_o0', -25)],
        "static": [],
    },
    # DI10:25  RSLSSLSLSS (LLLRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (6, 6, 0, 0, 0, 3, 4, 2, 2, 1) T=14 / 28/100 best (6, 6, 0, 0, 0, 3, 4, 2, 2, 1) T=14
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o0', 0), (('B_o0', 'B_ir0', 0), 'B_o2', -25), (('A_o0', 'A_ir0', 0), 'B_o0', -35), (('A_o1', 'A_ir1', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o0', -25), (('B_o2', 'B_ir2', 0), 'A_o1', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -35), (('A_o0', 'A_ir0', 0), 'B_o3', -50), (('A_o1', 'A_ir1', 0), 'B_o3', -50), (('A_o2', 'A_ir2', 0), 'A_o0', -40)],
        "static": [],
    },
    # DI10:26  RRRLRRRLSR (LLRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 29/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=14 / 29/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=14
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o2', -5), (('A_o2', 'A_ir2', 0), 'B_o0', -50), (('B_o3', 'B_ir3', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'B_o3', -45), (('B_o0', 'B_ir0', 0), 'A_o2', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('A_o0', 'A_ir0', 0), 'A_o1', -15), (('A_o1', 'A_ir1', 0), 'A_o0', -5), (('B_o3', 'B_ir3', 0), 'A_o0', -25), (('B_o0', 'B_ir0', 0), 'A_o1', -30)],
        "static": [],
    },
    # DI10:27  RRSRRLLRSR (LLRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=13 / 20/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o2', -5), (('A_o2', 'A_ir2', 0), 'B_o2', -35), (('B_o3', 'B_ir3', 0), 'A_o0', -10), (('A_o2', 'A_ir2', 0), 'B_o0', -20), (('A_o0', 'A_ir0', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -10), (('B_o2', 'B_ir2', 0), 'A_o0', -30), (('A_o0', 'A_ir0', 0), 'A_o1', 0), (('B_o3', 'B_ir3', 0), 'A_o2', -35), (('A_o2', 'A_ir2', 0), 'B_o3', -5)],
        "static": [],
    },
    # DI10:28  SLSLRRRRRS (LLRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=16 / 23/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=16
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o0', -45), (('B_o0', 'B_ir0', 0), 'B_o3', -15), (('B_o3', 'B_ir3', 0), 'A_o0', 0), (('B_o2', 'B_ir2', 0), 'A_o0', -30), (('A_o2', 'A_ir2', 0), 'B_o3', -50), (('A_o2', 'A_ir2', 0), 'B_o0', -10), (('B_o0', 'B_ir0', 0), 'A_o2', -50), (('B_o3', 'B_ir3', 0), 'B_o0', -15), (('A_o2', 'A_ir2', 0), 'B_o0', -30), (('A_o1', 'A_ir1', 0), 'B_o2', -15)],
        "static": [],
    },
    # DI10:29  LRSSSSRLRR (LLRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 29/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=15 / 28/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o0', -25), (('B_o0', 'B_ir0', 0), 'A_o2', -30), (('A_o1', 'A_ir1', 0), 'B_o2', -25), (('A_o1', 'A_ir1', 0), 'B_o3', -45), (('B_o3', 'B_ir3', 0), 'A_o2', -5), (('B_o3', 'B_ir3', 0), 'A_o1', -45), (('B_o0', 'B_ir0', 0), 'A_o1', 0), (('A_o0', 'A_ir0', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'A_o1', -30), (('A_o1', 'A_ir1', 0), 'A_o2', -10)],
        "static": [],
    },
    # DI10:30  SRRLSSSSRL (LLRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 39/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=14 / 37/100 best (1, 2, 1, 2, 3, 1, 3, 0, 2, 1) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o0', -50), (('A_o1', 'A_ir1', 0), 'A_o2', -45), (('A_o2', 'A_ir2', 0), 'B_o3', -45), (('A_o0', 'A_ir0', 0), 'B_o3', -40), (('B_o3', 'B_ir3', 0), 'A_o0', -30), (('B_o0', 'B_ir0', 0), 'B_o2', -50), (('A_o1', 'A_ir1', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -25), (('B_o0', 'B_ir0', 0), 'A_o1', -10), (('A_o2', 'A_ir2', 0), 'A_o1', -15)],
        "static": [],
    },
    # DI10:31  RSLSSSLSSR (LLRRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (1, 4, 2, 4, 4, 6, 0, 1, 1, 0) T=14 / 23/100 best (1, 4, 2, 4, 4, 6, 0, 1, 1, 0) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o0', -40), (('B_o2', 'B_ir2', 0), 'B_o0', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -15), (('A_o1', 'A_ir1', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'B_o3', -15), (('A_o2', 'A_ir2', 0), 'A_o0', -45), (('A_o2', 'A_ir2', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'A_o2', -35), (('B_o3', 'B_ir3', 0), 'A_o2', 0), (('B_o0', 'B_ir0', 0), 'A_o2', -25)],
        "static": [],
    },
]

conflict_scenarios_di12 = [
    # DI12:00  RRLLRLLLLLRL (LLLLLLLLRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (0, 0, 2, 2, 3, 1, 2, 6, 6, 6, 0, 6) T=16 / 11/100 best (0, 0, 2, 2, 3, 1, 2, 6, 6, 6, 0, 6) T=16
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o1', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -15), (('A_o0', 'A_ir0', 0), 'B_o3', -40), (('A_o0', 'A_ir0', 0), 'B_o0', -55), (('B_o0', 'B_ir0', 0), 'A_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -20), (('B_o3', 'B_ir3', 0), 'B_o2', -10), (('A_o0', 'A_ir0', 0), 'B_o2', -5), (('B_o2', 'B_ir2', 0), 'A_o2', -5), (('A_o1', 'A_ir1', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o3', -50), (('B_o3', 'B_ir3', 0), 'B_o2', -45)],
        "static": [],
    },
    # DI12:01  SLLRLLLLSLLS (LLLLLLLLRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=14 / 27/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=14
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o0', -20), (('B_o2', 'B_ir2', 0), 'A_o0', -30), (('A_o2', 'A_ir2', 0), 'A_o1', -25), (('B_o3', 'B_ir3', 0), 'B_o0', -5), (('A_o2', 'A_ir2', 0), 'A_o1', -55), (('B_o2', 'B_ir2', 0), 'A_o1', -50), (('B_o3', 'B_ir3', 0), 'B_o2', -45), (('A_o2', 'A_ir2', 0), 'A_o1', -40), (('A_o2', 'A_ir2', 0), 'A_o0', -5), (('A_o0', 'A_ir0', 0), 'B_o0', -20), (('A_o0', 'A_ir0', 0), 'B_o3', -40), (('A_o1', 'A_ir1', 0), 'B_o3', -35)],
        "static": [],
    },
    # DI12:02  SRLLLRLLSLRL (LLLLLLLRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=13 / 19/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -15), (('B_o2', 'B_ir2', 0), 'B_o3', -20), (('A_o1', 'A_ir1', 0), 'A_o0', -25), (('B_o2', 'B_ir2', 0), 'A_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -55), (('B_o2', 'B_ir2', 0), 'B_o3', -35), (('A_o0', 'A_ir0', 0), 'B_o3', -25), (('A_o1', 'A_ir1', 0), 'A_o0', -5), (('B_o3', 'B_ir3', 0), 'A_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -40), (('A_o2', 'A_ir2', 0), 'B_o0', -25), (('A_o2', 'A_ir2', 0), 'A_o1', -55)],
        "static": [],
    },
    # DI12:03  LRSSLLLSLLLR (LLLLLLLRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (3, 1, 1, 4, 3, 4, 2, 1, 1, 3, 1, 6) T=15 / 17/100 best (3, 1, 1, 4, 3, 4, 2, 1, 1, 3, 1, 6) T=15
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o2', -40), (('B_o3', 'B_ir3', 0), 'B_o0', -45), (('A_o1', 'A_ir1', 0), 'B_o3', 0), (('A_o0', 'A_ir0', 0), 'A_o2', -55), (('B_o2', 'B_ir2', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -10), (('A_o2', 'A_ir2', 0), 'A_o1', -20), (('B_o3', 'B_ir3', 0), 'A_o2', -30), (('B_o2', 'B_ir2', 0), 'A_o2', -5), (('B_o0', 'B_ir0', 0), 'B_o3', -10), (('B_o2', 'B_ir2', 0), 'A_o2', -55), (('B_o0', 'B_ir0', 0), 'A_o1', -30)],
        "static": [],
    },
    # DI12:04  RSSLLLLSLLLS (LLLLLLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=14 / 22/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=14
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o0', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -20), (('A_o0', 'A_ir0', 0), 'A_o2', -55), (('A_o0', 'A_ir0', 0), 'B_o3', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -35), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('B_o3', 'B_ir3', 0), 'B_o2', -35), (('B_o3', 'B_ir3', 0), 'A_o0', -5), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o1', -45), (('A_o1', 'A_ir1', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o0', -25)],
        "static": [],
    },
    # DI12:05  RSLRRLLLLLRR (LLLLLLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 10/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=16 / 10/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=16
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'A_o1', 0), (('B_o3', 'B_ir3', 0), 'A_o0', -10), (('B_o2', 'B_ir2', 0), 'A_o1', -55), (('A_o2', 'A_ir2', 0), 'B_o0', -5), (('B_o3', 'B_ir3', 0), 'B_o0', -25), (('A_o0', 'A_ir0', 0), 'B_o2', -55), (('A_o0', 'A_ir0', 0), 'B_o3', -25), (('B_o2', 'B_ir2', 0), 'A_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -30), (('A_o1', 'A_ir1', 0), 'A_o0', -45), (('B_o0', 'B_ir0', 0), 'A_o2', -30), (('A_o2', 'A_ir2', 0), 'B_o0', -40)],
        "static": [],
    },
    # DI12:06  LLLSSRLLRLRR (LLLLLLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=15 / 10/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=15
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o0', -50), (('B_o3', 'B_ir3', 0), 'B_o2', -30), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('B_o0', 'B_ir0', 0), 'B_o2', -55), (('A_o0', 'A_ir0', 0), 'A_o2', -25), (('A_o2', 'A_ir2', 0), 'B_o2', -50), (('A_o2', 'A_ir2', 0), 'A_o1', -5), (('B_o2', 'B_ir2', 0), 'A_o2', -55), (('A_o2', 'A_ir2', 0), 'B_o2', -20), (('B_o3', 'B_ir3', 0), 'B_o2', -5), (('A_o1', 'A_ir1', 0), 'A_o2', -55), (('B_o0', 'B_ir0', 0), 'A_o1', -25)],
        "static": [],
    },
    # DI12:07  SLLSLRLRLSLR (LLLLLLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (0, 3, 2, 2, 4, 3, 0, 3, 4, 0, 4, 1) T=14 / 19/100 best (0, 3, 2, 2, 4, 3, 0, 3, 4, 0, 4, 1) T=14
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -10), (('B_o0', 'B_ir0', 0), 'B_o3', -25), (('B_o0', 'B_ir0', 0), 'B_o3', -55), (('B_o3', 'B_ir3', 0), 'A_o1', -50), (('A_o2', 'A_ir2', 0), 'A_o1', -55), (('B_o0', 'B_ir0', 0), 'A_o1', -10), (('A_o2', 'A_ir2', 0), 'A_o1', -10), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('A_o0', 'A_ir0', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'B_o0', -55), (('B_o2', 'B_ir2', 0), 'A_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o2', -20)],
        "static": [],
    },
    # DI12:08  LSSLLRLLRLSS (LLLLLLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=15 / 13/100 best (2, 3, 4, 2, 2, 2, 1, 1, 4, 3, 2, 2) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o1', 0), (('A_o1', 'A_ir1', 0), 'B_o0', -50), (('A_o1', 'A_ir1', 0), 'B_o2', -30), (('B_o0', 'B_ir0', 0), 'B_o3', -40), (('A_o0', 'A_ir0', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o1', -5), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o3', -20), (('B_o2', 'B_ir2', 0), 'A_o1', -45), (('A_o0', 'A_ir0', 0), 'A_o2', -55), (('B_o3', 'B_ir3', 0), 'A_o0', -15)],
        "static": [],
    },
    # DI12:09  LSLRSLSLLSLS (LLLLLLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=13 / 23/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=13
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -10), (('B_o3', 'B_ir3', 0), 'A_o1', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -50), (('A_o2', 'A_ir2', 0), 'B_o0', 0), (('B_o3', 'B_ir3', 0), 'A_o2', -20), (('B_o2', 'B_ir2', 0), 'A_o2', -50), (('B_o0', 'B_ir0', 0), 'B_o2', -25), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('A_o2', 'A_ir2', 0), 'A_o1', -35), (('A_o1', 'A_ir1', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'B_o0', -40), (('A_o2', 'A_ir2', 0), 'A_o0', -55)],
        "static": [],
    },
    # DI12:10  RRRLRRLRLRLL (LLLLLRRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (0, 2, 2, 6, 1, 4, 2, 2, 0, 3, 4, 3) T=15 / 16/100 best (0, 2, 2, 6, 1, 4, 2, 2, 0, 3, 4, 3) T=17
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'A_o1', -25), (('B_o3', 'B_ir3', 0), 'B_o0', -30), (('A_o1', 'A_ir1', 0), 'A_o2', -10), (('A_o0', 'A_ir0', 0), 'B_o0', -40), (('B_o0', 'B_ir0', 0), 'A_o0', -20), (('A_o2', 'A_ir2', 0), 'B_o0', -15), (('B_o2', 'B_ir2', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o0', -55), (('A_o0', 'A_ir0', 0), 'B_o2', -5), (('A_o2', 'A_ir2', 0), 'B_o3', -35), (('A_o1', 'A_ir1', 0), 'A_o0', -40), (('B_o0', 'B_ir0', 0), 'B_o3', -50)],
        "static": [],
    },
    # DI12:11  RLLRRLSLRRRL (LLLLLRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (2, 0, 0, 3, 2, 4, 1, 0, 0, 6, 4, 2) T=15 / 15/100 best (2, 0, 0, 3, 2, 4, 1, 0, 0, 6, 4, 2) T=15
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o2', -30), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -35), (('A_o1', 'A_ir1', 0), 'A_o2', -55), (('B_o3', 'B_ir3', 0), 'B_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -30), (('B_o3', 'B_ir3', 0), 'A_o2', -55), (('B_o2', 'B_ir2', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o3', -40), (('A_o0', 'A_ir0', 0), 'B_o0', -20)],
        "static": [],
    },
    # DI12:12  LSRSLLRRRLRL (LLLLLRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 15/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=15 / 14/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o0', -55), (('A_o2', 'A_ir2', 0), 'A_o0', -55), (('B_o0', 'B_ir0', 0), 'A_o2', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -10), (('B_o2', 'B_ir2', 0), 'A_o1', -20), (('A_o1', 'A_ir1', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o2', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -25), (('B_o0', 'B_ir0', 0), 'A_o0', -10), (('B_o2', 'B_ir2', 0), 'A_o2', -40), (('A_o0', 'A_ir0', 0), 'A_o1', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -10)],
        "static": [],
    },
    # DI12:13  RLSLLRSSLRLR (LLLLLRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 2, 2, 4, 1, 6, 4, 2, 4, 0, 1, 1) T=14 / 22/100 best (2, 2, 2, 4, 1, 6, 4, 2, 4, 0, 1, 1) T=14
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o3', -15), (('A_o1', 'A_ir1', 0), 'A_o0', -5), (('A_o1', 'A_ir1', 0), 'B_o2', -20), (('B_o0', 'B_ir0', 0), 'B_o3', -5), (('B_o2', 'B_ir2', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'B_o0', -40), (('B_o3', 'B_ir3', 0), 'A_o1', -25), (('B_o3', 'B_ir3', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -55), (('A_o2', 'A_ir2', 0), 'B_o2', -35), (('A_o0', 'A_ir0', 0), 'B_o3', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -40)],
        "static": [],
    },
    # DI12:14  RLLRLSLSSSRL (LLLLLRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 24/100 best (4, 0, 3, 0, 1, 3, 1, 3, 2, 6, 4, 0) T=13 / 25/100 best (4, 0, 3, 0, 1, 3, 1, 3, 2, 6, 4, 0) T=13
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o2', -25), (('A_o0', 'A_ir0', 0), 'B_o3', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -50), (('B_o2', 'B_ir2', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o1', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -35), (('B_o3', 'B_ir3', 0), 'B_o2', -50), (('B_o3', 'B_ir3', 0), 'A_o0', 0), (('A_o1', 'A_ir1', 0), 'B_o2', -5), (('A_o2', 'A_ir2', 0), 'A_o0', -55), (('B_o3', 'B_ir3', 0), 'B_o0', -30), (('A_o2', 'A_ir2', 0), 'A_o1', -40)],
        "static": [],
    },
    # DI12:15  SLSSRLLSSRLL (LLLLLRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 17/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=15 / 18/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=15
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o3', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -10), (('B_o0', 'B_ir0', 0), 'B_o2', -5), (('A_o0', 'A_ir0', 0), 'A_o1', -15), (('A_o1', 'A_ir1', 0), 'A_o0', -40), (('B_o3', 'B_ir3', 0), 'B_o2', -40), (('B_o2', 'B_ir2', 0), 'B_o0', -25), (('A_o1', 'A_ir1', 0), 'B_o3', -5), (('A_o2', 'A_ir2', 0), 'B_o0', -25), (('B_o0', 'B_ir0', 0), 'B_o3', -45), (('A_o0', 'A_ir0', 0), 'B_o3', -35)],
        "static": [],
    },
    # DI12:16  SLLRSSSSLLLS (LLLLLRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (0, 2, 2, 6, 1, 4, 2, 2, 0, 3, 4, 3) T=15 / 24/100 best (0, 2, 2, 6, 1, 4, 2, 2, 0, 3, 4, 3) T=15
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'B_o0', -40), (('A_o2', 'A_ir2', 0), 'A_o1', -10), (('B_o2', 'B_ir2', 0), 'A_o0', -35), (('A_o0', 'A_ir0', 0), 'A_o1', -25), (('A_o0', 'A_ir0', 0), 'A_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o0', -40), (('B_o3', 'B_ir3', 0), 'A_o2', -55), (('A_o1', 'A_ir1', 0), 'B_o0', -10), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('B_o2', 'B_ir2', 0), 'A_o0', -50), (('B_o3', 'B_ir3', 0), 'B_o2', -20), (('B_o3', 'B_ir3', 0), 'A_o1', -35)],
        "static": [],
    },
    # DI12:17  LRRLLSRRLRRR (LLLLRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=15 / 13/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=15
    {
        "agents": [(('A_o0', 'A_ir0', 0), 'B_o3', -45), (('A_o1', 'A_ir1', 0), 'A_o2', -20), (('A_o2', 'A_ir2', 0), 'B_o0', -30), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -10), (('B_o3', 'B_ir3', 0), 'A_o2', -15), (('A_o2', 'A_ir2', 0), 'B_o3', -45), (('A_o1', 'A_ir1', 0), 'A_o2', -35), (('B_o2', 'B_ir2', 0), 'A_o0', -20), (('B_o0', 'B_ir0', 0), 'A_o2', -55), (('B_o0', 'B_ir0', 0), 'A_o1', -25), (('B_o2', 'B_ir2', 0), 'B_o3', -35)],
        "static": [],
    },
    # DI12:18  SRRLLSRRLRRL (LLLLRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=16 / 10/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=16
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -15), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -25), (('A_o0', 'A_ir0', 0), 'B_o2', -55), (('A_o1', 'A_ir1', 0), 'B_o3', -40), (('A_o0', 'A_ir0', 0), 'A_o1', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -30), (('A_o1', 'A_ir1', 0), 'A_o0', -15), (('A_o2', 'A_ir2', 0), 'B_o3', -55), (('B_o2', 'B_ir2', 0), 'B_o3', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -55)],
        "static": [],
    },
    # DI12:19  LLRLRSRRRLSS (LLLLRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=13 / 19/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=13
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'A_o1', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -40), (('B_o3', 'B_ir3', 0), 'B_o0', 0), (('B_o3', 'B_ir3', 0), 'B_o2', -15), (('B_o2', 'B_ir2', 0), 'B_o3', -25), (('A_o1', 'A_ir1', 0), 'B_o0', -15), (('B_o0', 'B_ir0', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o3', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -20), (('A_o0', 'A_ir0', 0), 'B_o0', -55), (('A_o0', 'A_ir0', 0), 'A_o2', -10), (('A_o2', 'A_ir2', 0), 'A_o0', -55)],
        "static": [],
    },
    # DI12:20  SLSSLRLLSRRR (LLLLRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 17/100 best (6, 3, 2, 1, 4, 4, 1, 6, 1, 0, 1, 0) T=16 / 17/100 best (6, 3, 2, 1, 4, 4, 1, 6, 1, 0, 1, 0) T=16
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'B_o0', -25), (('B_o0', 'B_ir0', 0), 'B_o3', -5), (('A_o2', 'A_ir2', 0), 'A_o0', -55), (('A_o1', 'A_ir1', 0), 'B_o2', -35), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('A_o2', 'A_ir2', 0), 'B_o2', 0), (('B_o3', 'B_ir3', 0), 'B_o2', -25), (('B_o3', 'B_ir3', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'B_o2', -10), (('A_o2', 'A_ir2', 0), 'B_o3', -35), (('A_o2', 'A_ir2', 0), 'B_o3', -20), (('B_o0', 'B_ir0', 0), 'A_o1', -20)],
        "static": [],
    },
    # DI12:21  LSLSSSLLSRRR (LLLLRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (2, 4, 4, 0, 4, 2, 2, 6, 1, 2, 0, 1) T=15 / 15/100 best (3, 0, 3, 4, 0, 0, 1, 2, 3, 2, 4, 3) T=15
    {
        "agents": [(('B_o2', 'B_ir2', 0), 'A_o2', -50), (('A_o1', 'A_ir1', 0), 'B_o3', -25), (('A_o0', 'A_ir0', 0), 'B_o3', -10), (('A_o1', 'A_ir1', 0), 'B_o2', -45), (('B_o3', 'B_ir3', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'A_o2', -50), (('B_o2', 'B_ir2', 0), 'A_o1', -5), (('B_o0', 'B_ir0', 0), 'B_o3', -10), (('B_o2', 'B_ir2', 0), 'B_o0', -20), (('B_o0', 'B_ir0', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'B_o0', -10), (('A_o1', 'A_ir1', 0), 'A_o2', -5)],
        "static": [],
    },
    # DI12:22  RSSSSLLRSLSL (LLLLRRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=15 / 16/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=15
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'B_o2', -50), (('A_o1', 'A_ir1', 0), 'B_o2', -50), (('B_o3', 'B_ir3', 0), 'A_o1', 0), (('A_o0', 'A_ir0', 0), 'A_o2', -25), (('A_o1', 'A_ir1', 0), 'B_o3', -20), (('B_o3', 'B_ir3', 0), 'B_o2', -40), (('A_o1', 'A_ir1', 0), 'A_o0', -35), (('A_o2', 'A_ir2', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'B_o0', -5), (('A_o0', 'A_ir0', 0), 'B_o2', -5), (('B_o0', 'B_ir0', 0), 'B_o2', -45), (('B_o2', 'B_ir2', 0), 'A_o1', -55)],
        "static": [],
    },
    # DI12:23  SRLSSSLSLSSL (LLLLRSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 18/100 best (0, 0, 2, 4, 6, 3, 4, 4, 0, 6, 0, 3) T=16 / 17/100 best (0, 0, 2, 4, 6, 3, 4, 4, 0, 6, 0, 3) T=16
    {
        "agents": [(('A_o2', 'A_ir2', 0), 'A_o0', 0), (('B_o0', 'B_ir0', 0), 'A_o0', -40), (('A_o0', 'A_ir0', 0), 'B_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o2', 0), (('B_o3', 'B_ir3', 0), 'A_o0', -35), (('A_o1', 'A_ir1', 0), 'B_o3', -10), (('B_o2', 'B_ir2', 0), 'A_o0', -10), (('A_o2', 'A_ir2', 0), 'A_o0', -35), (('B_o2', 'B_ir2', 0), 'A_o0', -45), (('A_o1', 'A_ir1', 0), 'B_o3', -55), (('B_o0', 'B_ir0', 0), 'B_o2', -25), (('A_o0', 'A_ir0', 0), 'B_o3', -5)],
        "static": [],
    },
    # DI12:24  RRRLSLSLRRRR (LLLRRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=14 / 30/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o2', -25), (('A_o2', 'A_ir2', 0), 'B_o3', -50), (('B_o2', 'B_ir2', 0), 'B_o3', -15), (('B_o3', 'B_ir3', 0), 'B_o2', -25), (('A_o2', 'A_ir2', 0), 'A_o0', -25), (('A_o0', 'A_ir0', 0), 'B_o0', -15), (('B_o3', 'B_ir3', 0), 'A_o0', -50), (('A_o0', 'A_ir0', 0), 'B_o0', -30), (('B_o2', 'B_ir2', 0), 'B_o3', -40), (('A_o2', 'A_ir2', 0), 'B_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o2', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -55)],
        "static": [],
    },
    # DI12:25  RSRLRSRRSLRL (LLLRRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 6/100 best (6, 0, 0, 2, 1, 0, 1, 6, 1, 6, 1, 1) T=17 / 5/100 best (6, 0, 0, 2, 1, 0, 1, 6, 1, 6, 1, 1) T=17
    {
        "agents": [(('A_o1', 'A_ir1', 0), 'A_o2', -55), (('A_o1', 'A_ir1', 0), 'B_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o0', -40), (('B_o2', 'B_ir2', 0), 'A_o2', -20), (('A_o1', 'A_ir1', 0), 'A_o2', -20), (('A_o2', 'A_ir2', 0), 'A_o0', 0), (('B_o0', 'B_ir0', 0), 'A_o1', 0), (('B_o0', 'B_ir0', 0), 'A_o0', -35), (('B_o3', 'B_ir3', 0), 'A_o1', -40), (('B_o2', 'B_ir2', 0), 'A_o2', 0), (('B_o0', 'B_ir0', 0), 'A_o1', -50), (('B_o0', 'B_ir0', 0), 'B_o3', -20)],
        "static": [],
    },
    # DI12:26  SSSRRLRSLLRR (LLLRRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 21/100 best (4, 3, 1, 6, 3, 4, 0, 0, 6, 2, 2, 2) T=13 / 25/100 best (4, 3, 1, 6, 3, 4, 0, 0, 6, 2, 2, 2) T=13
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -10), (('B_o2', 'B_ir2', 0), 'B_o0', -50), (('A_o0', 'A_ir0', 0), 'A_o2', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -35), (('A_o0', 'A_ir0', 0), 'A_o1', -55), (('A_o2', 'A_ir2', 0), 'A_o1', 0), (('A_o2', 'A_ir2', 0), 'B_o0', -50), (('B_o2', 'B_ir2', 0), 'B_o0', -5), (('A_o1', 'A_ir1', 0), 'A_o0', -10), (('A_o0', 'A_ir0', 0), 'B_o0', -35), (('B_o0', 'B_ir0', 0), 'A_o2', -45), (('B_o0', 'B_ir0', 0), 'A_o2', -10)],
        "static": [],
    },
    # DI12:27  RSLRSRSRLSSL (LLLRRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=14 / 32/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o2', -55), (('B_o3', 'B_ir3', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'B_o3', -35), (('A_o1', 'A_ir1', 0), 'A_o2', -5), (('B_o0', 'B_ir0', 0), 'B_o2', 0), (('B_o2', 'B_ir2', 0), 'B_o3', -40), (('B_o2', 'B_ir2', 0), 'A_o0', -20), (('B_o3', 'B_ir3', 0), 'A_o2', -40), (('A_o2', 'A_ir2', 0), 'A_o0', -25), (('A_o2', 'A_ir2', 0), 'A_o1', -50)],
        "static": [],
    },
    # DI12:28  SRSSLRLLRSSS (LLLRRRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=15 / 23/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=15
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o2', -40), (('A_o2', 'A_ir2', 0), 'B_o2', -10), (('A_o0', 'A_ir0', 0), 'A_o2', -45), (('A_o1', 'A_ir1', 0), 'B_o3', 0), (('A_o1', 'A_ir1', 0), 'A_o0', -30), (('B_o2', 'B_ir2', 0), 'B_o3', -40), (('B_o0', 'B_ir0', 0), 'B_o3', -50), (('A_o0', 'A_ir0', 0), 'B_o2', -30), (('B_o0', 'B_ir0', 0), 'A_o2', -35), (('B_o3', 'B_ir3', 0), 'A_o1', -55), (('A_o0', 'A_ir0', 0), 'A_o2', -5), (('A_o1', 'A_ir1', 0), 'B_o3', -15)],
        "static": [],
    },
    # DI12:29  SSSLSRRLSSSL (LLLRRSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=15 / 12/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=15
    {
        "agents": [(('B_o3', 'B_ir3', 0), 'A_o1', -20), (('B_o0', 'B_ir0', 0), 'B_o2', -40), (('B_o2', 'B_ir2', 0), 'B_o0', 0), (('A_o2', 'A_ir2', 0), 'A_o1', -45), (('B_o3', 'B_ir3', 0), 'A_o1', -50), (('B_o0', 'B_ir0', 0), 'A_o2', -55), (('A_o2', 'A_ir2', 0), 'B_o3', -30), (('A_o0', 'A_ir0', 0), 'B_o3', 0), (('A_o0', 'A_ir0', 0), 'A_o2', -50), (('A_o0', 'A_ir0', 0), 'A_o2', -15), (('A_o1', 'A_ir1', 0), 'B_o0', -50), (('B_o2', 'B_ir2', 0), 'A_o0', -15)],
        "static": [],
    },
    # DI12:30  LRSSSLSLSSSS (LLLRSSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (4, 3, 1, 6, 3, 4, 0, 0, 6, 2, 2, 2) T=15 / 26/100 best (4, 3, 1, 6, 3, 4, 0, 0, 6, 2, 2, 2) T=15
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'B_o3', -5), (('B_o0', 'B_ir0', 0), 'A_o1', -40), (('A_o0', 'A_ir0', 0), 'A_o2', -15), (('B_o2', 'B_ir2', 0), 'B_o0', -50), (('B_o3', 'B_ir3', 0), 'A_o1', -50), (('A_o2', 'A_ir2', 0), 'A_o1', -45), (('A_o0', 'A_ir0', 0), 'A_o2', 0), (('A_o0', 'A_ir0', 0), 'B_o2', -50), (('A_o1', 'A_ir1', 0), 'B_o0', -10), (('B_o2', 'B_ir2', 0), 'B_o0', -15), (('A_o0', 'A_ir0', 0), 'A_o2', -30), (('B_o3', 'B_ir3', 0), 'A_o0', 0)],
        "static": [],
    },
    # DI12:31  RLRSRRRRLRRR (LLRRRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (2, 3, 4, 2, 2, 2, 1, 1, 4, 3, 2, 2) T=14 / 23/100 best (2, 3, 4, 2, 2, 2, 1, 1, 4, 3, 2, 2) T=14
    {
        "agents": [(('B_o0', 'B_ir0', 0), 'A_o1', -55), (('B_o0', 'B_ir0', 0), 'B_o3', -35), (('B_o0', 'B_ir0', 0), 'A_o0', 0), (('A_o1', 'A_ir1', 0), 'B_o3', -15), (('A_o0', 'A_ir0', 0), 'A_o1', -20), (('A_o0', 'A_ir0', 0), 'A_o1', -50), (('B_o3', 'B_ir3', 0), 'B_o0', -15), (('A_o1', 'A_ir1', 0), 'A_o2', -30), (('A_o1', 'A_ir1', 0), 'A_o0', 0), (('A_o2', 'A_ir2', 0), 'B_o2', -10), (('B_o3', 'B_ir3', 0), 'B_o0', -50), (('A_o2', 'A_ir2', 0), 'B_o0', -50)],
        "static": [],
    },
]

# ── New-pattern pools (2026-12-25): test-only templates whose turn combinations occur in no template
# of the training pools above; built by scripts/build_conflict_pool_n.py --exclude-layout. ──
conflict_scenarios_8_cars_new = [
    # SC8N:00  LLLSSSLL (LLLLLSSS)  cc_conflict=True  delay plans solving it (r0/r1): 45/100 best (2, 4, 3, 0, 3, 2, 2, 0) T=10 / 44/100 best (2, 4, 3, 0, 3, 2, 2, 0) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -20), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o2', -5), (('o3', 'ir3', 0), 'o1', -15), (('o0', 'ir0', 0), 'o2', -25), (('o0', 'ir0', 0), 'o3', -40), (('o1', 'ir1', 0), 'o0', -30)],
        "static": [],
    },
    # SC8N:01  SLLSSLLL (LLLLLSSS)  cc_conflict=True  delay plans solving it (r0/r1): 60/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=10 / 51/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -25), (('o3', 'ir3', 0), 'o2', -10), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o0', -25), (('o2', 'ir2', 0), 'o0', -5), (('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -30)],
        "static": [],
    },
    # SC8N:02  SLLLSSLS (LLLLSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 58/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10 / 58/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -25), (('o2', 'ir2', 0), 'o1', -25), (('o0', 'ir0', 0), 'o3', -10), (('o2', 'ir2', 0), 'o1', -10), (('o2', 'ir2', 0), 'o0', -40), (('o0', 'ir0', 0), 'o2', -30), (('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o1', 0)],
        "static": [],
    },
    # SC8N:03  LLSLSSSL (LLLLSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 59/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9 / 60/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -25), (('o1', 'ir1', 0), 'o0', -5), (('o2', 'ir2', 0), 'o0', -15), (('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', -35), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o3', -25), (('o2', 'ir2', 0), 'o1', 0)],
        "static": [],
    },
    # SC8N:04  RRRRSRLL (LLRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 70/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=10 / 66/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o0', -25), (('o2', 'ir2', 0), 'o3', -20), (('o0', 'ir0', 0), 'o1', -40), (('o1', 'ir1', 0), 'o3', -5), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', -5)],
        "static": [],
    },
    # SC8N:05  RSRLRSRL (LLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 55/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 47/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', 0), (('o0', 'ir0', 0), 'o2', -40), (('o1', 'ir1', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', -40), (('o2', 'ir2', 0), 'o3', -40), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -5), (('o0', 'ir0', 0), 'o3', -25)],
        "static": [],
    },
    # SC8N:06  RLRSLRSR (LLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 56/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=10 / 58/100 best (0, 0, 4, 0, 2, 2, 2, 3) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -10), (('o0', 'ir0', 0), 'o3', -25), (('o3', 'ir3', 0), 'o0', 0), (('o2', 'ir2', 0), 'o0', -30), (('o3', 'ir3', 0), 'o2', -30), (('o1', 'ir1', 0), 'o2', -5), (('o1', 'ir1', 0), 'o3', -30), (('o0', 'ir0', 0), 'o1', -40)],
        "static": [],
    },
    # SC8N:07  SRRRLSLS (LLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 61/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 68/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -25), (('o1', 'ir1', 0), 'o2', -20), (('o1', 'ir1', 0), 'o2', -5), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o1', -30), (('o2', 'ir2', 0), 'o1', -5), (('o3', 'ir3', 0), 'o1', -10)],
        "static": [],
    },
    # SC8N:08  SRLLSRSR (LLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 42/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=10 / 44/100 best (1, 0, 3, 2, 1, 4, 1, 2) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o3', -10), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o3', -5), (('o1', 'ir1', 0), 'o2', -20), (('o0', 'ir0', 0), 'o2', -5), (('o0', 'ir0', 0), 'o1', -35)],
        "static": [],
    },
    # SC8N:09  LRSRSSSL (LLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 70/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=10 / 61/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o3', -10), (('o2', 'ir2', 0), 'o0', -25), (('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o1', -15), (('o0', 'ir0', 0), 'o2', -30), (('o2', 'ir2', 0), 'o1', -40)],
        "static": [],
    },
    # SC8N:10  RSLSLSSR (LLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 61/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 58/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -5), (('o3', 'ir3', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -20), (('o1', 'ir1', 0), 'o3', -35), (('o2', 'ir2', 0), 'o1', -25), (('o2', 'ir2', 0), 'o0', -40), (('o0', 'ir0', 0), 'o2', -40), (('o3', 'ir3', 0), 'o0', -20)],
        "static": [],
    },
    # SC8N:11  SLRLSSSS (LLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 63/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 73/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -35), (('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -40), (('o3', 'ir3', 0), 'o1', -20), (('o3', 'ir3', 0), 'o1', -5), (('o1', 'ir1', 0), 'o3', -10), (('o2', 'ir2', 0), 'o0', 0)],
        "static": [],
    },
    # SC8N:12  SRLSLSSS (LLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 61/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9 / 62/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=9
    {
        "agents": [(('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -25), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -5), (('o0', 'ir0', 0), 'o2', -40), (('o2', 'ir2', 0), 'o0', -40), (('o1', 'ir1', 0), 'o3', -25)],
        "static": [],
    },
    # SC8N:13  RLSRRRRR (LRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 39/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 44/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -10), (('o1', 'ir1', 0), 'o0', -20), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -40), (('o0', 'ir0', 0), 'o1', -35), (('o3', 'ir3', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -25)],
        "static": [],
    },
    # SC8N:14  LSSRRRRR (LRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 57/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 54/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -20), (('o3', 'ir3', 0), 'o1', -25), (('o3', 'ir3', 0), 'o1', 0), (('o2', 'ir2', 0), 'o3', -15), (('o0', 'ir0', 0), 'o1', -35), (('o1', 'ir1', 0), 'o2', -30), (('o1', 'ir1', 0), 'o2', 0), (('o1', 'ir1', 0), 'o2', -15)],
        "static": [],
    },
    # SC8N:15  RRLSSRRR (LRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 49/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 61/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -10), (('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -20), (('o0', 'ir0', 0), 'o1', -35), (('o3', 'ir3', 0), 'o0', -25), (('o1', 'ir1', 0), 'o2', -25)],
        "static": [],
    },
    # SC8N:16  LSSRSRRR (LRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 64/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=11 / 57/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -15), (('o3', 'ir3', 0), 'o1', -20), (('o1', 'ir1', 0), 'o3', -25), (('o0', 'ir0', 0), 'o1', -10), (('o0', 'ir0', 0), 'o2', -30), (('o3', 'ir3', 0), 'o0', -35), (('o2', 'ir2', 0), 'o3', -35), (('o3', 'ir3', 0), 'o0', -5)],
        "static": [],
    },
    # SC8N:17  RRSRSLSR (LRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 62/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10 / 59/100 best (3, 0, 0, 0, 3, 1, 3, 2) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -30), (('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o3', -10), (('o3', 'ir3', 0), 'o1', -15), (('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o2', -40), (('o1', 'ir1', 0), 'o2', -5)],
        "static": [],
    },
    # SC8N:18  RRSLSRSS (LRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 58/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 51/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o0', 'ir0', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', 0), (('o2', 'ir2', 0), 'o0', -30), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o0', -5), (('o3', 'ir3', 0), 'o1', -30), (('o0', 'ir0', 0), 'o2', -30)],
        "static": [],
    },
    # SC8N:19  SSRSSRLS (LRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 62/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=11 / 49/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -20), (('o2', 'ir2', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', 0), (('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -20), (('o1', 'ir1', 0), 'o2', -15), (('o0', 'ir0', 0), 'o3', -40), (('o3', 'ir3', 0), 'o1', -15)],
        "static": [],
    },
    # SC8N:20  SRRSRSRR (RRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 65/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=11 / 43/100 best (1, 0, 2, 1, 1, 1, 2, 3) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -10), (('o2', 'ir2', 0), 'o3', -10), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', -10), (('o0', 'ir0', 0), 'o2', -20), (('o3', 'ir3', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -35)],
        "static": [],
    },
    # SC8N:21  SRRSSRSR (RRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 56/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=11 / 47/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -35), (('o2', 'ir2', 0), 'o3', -35), (('o1', 'ir1', 0), 'o2', -40), (('o2', 'ir2', 0), 'o0', 0), (('o2', 'ir2', 0), 'o0', -20), (('o3', 'ir3', 0), 'o0', -30), (('o1', 'ir1', 0), 'o3', -25), (('o3', 'ir3', 0), 'o0', 0)],
        "static": [],
    },
    # SC8N:22  SSSSRSRR (RRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 61/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10 / 52/100 best (1, 0, 1, 3, 2, 0, 1, 1) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -40), (('o2', 'ir2', 0), 'o0', -5), (('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o1', -15), (('o3', 'ir3', 0), 'o0', 0), (('o0', 'ir0', 0), 'o2', -10), (('o1', 'ir1', 0), 'o2', -15), (('o0', 'ir0', 0), 'o1', -40)],
        "static": [],
    },
    # SC8N:23  SSSRSSSR (RRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 52/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10 / 52/100 best (3, 0, 0, 2, 2, 3, 0, 0) T=10
    {
        "agents": [(('o3', 'ir3', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -20), (('o2', 'ir2', 0), 'o0', -40), (('o1', 'ir1', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -25), (('o0', 'ir0', 0), 'o2', -40), (('o1', 'ir1', 0), 'o3', -20), (('o0', 'ir0', 0), 'o1', 0)],
        "static": [],
    },
]

conflict_scenarios_10_cars_new = [
    # SC10N:00  LRLLLLLLRR (LLLLLLLRRR)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=12 / 38/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o2', -50), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o2', -5), (('o0', 'ir0', 0), 'o3', -5), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o3', -25)],
        "static": [],
    },
    # SC10N:01  LRLLRLRRRR (LLLLRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=12 / 30/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o0', -10), (('o3', 'ir3', 0), 'o2', -45), (('o1', 'ir1', 0), 'o0', -30), (('o0', 'ir0', 0), 'o1', -15), (('o2', 'ir2', 0), 'o1', -25), (('o0', 'ir0', 0), 'o1', -50), (('o1', 'ir1', 0), 'o2', -15), (('o2', 'ir2', 0), 'o3', -5), (('o2', 'ir2', 0), 'o3', -50)],
        "static": [],
    },
    # SC10N:02  SLLRLSSSSL (LLLLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 41/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=11 / 40/100 best (3, 1, 0, 4, 3, 2, 1, 2, 3, 1) T=11
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -50), (('o0', 'ir0', 0), 'o3', -10), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -40), (('o0', 'ir0', 0), 'o2', -30), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o1', -20), (('o2', 'ir2', 0), 'o0', -40), (('o2', 'ir2', 0), 'o1', -10)],
        "static": [],
    },
    # SC10N:03  LSLSSSSLLS (LLLLSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 44/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12 / 25/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -25), (('o2', 'ir2', 0), 'o0', -10), (('o2', 'ir2', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', -10), (('o2', 'ir2', 0), 'o0', -25), (('o0', 'ir0', 0), 'o2', -50), (('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o1', -25)],
        "static": [],
    },
    # SC10N:04  RRLRRRRLLR (LLLRRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=12 / 33/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -15), (('o0', 'ir0', 0), 'o3', -30), (('o1', 'ir1', 0), 'o2', -15), (('o3', 'ir3', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -50), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o3', -45)],
        "static": [],
    },
    # SC10N:05  RRLRRSLLRR (LLLRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=11 / 24/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -10), (('o0', 'ir0', 0), 'o1', -50), (('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o2', -35), (('o3', 'ir3', 0), 'o1', -5), (('o3', 'ir3', 0), 'o2', -40), (('o2', 'ir2', 0), 'o1', -10), (('o0', 'ir0', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -50)],
        "static": [],
    },
    # SC10N:06  RLRSSLLRRR (LLLRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=10 / 28/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o0', 0), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -35), (('o3', 'ir3', 0), 'o1', -20), (('o3', 'ir3', 0), 'o2', -35), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -45), (('o2', 'ir2', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -30)],
        "static": [],
    },
    # SC10N:07  SRRRLSRLLS (LLLRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 48/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12 / 38/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -50), (('o3', 'ir3', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -30), (('o2', 'ir2', 0), 'o3', -5), (('o3', 'ir3', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -35), (('o1', 'ir1', 0), 'o2', -10), (('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o0', -25)],
        "static": [],
    },
    # SC10N:08  LSRSSLRLRS (LLLRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12 / 27/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o0', -5), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -45), (('o0', 'ir0', 0), 'o3', -15), (('o2', 'ir2', 0), 'o3', -25), (('o2', 'ir2', 0), 'o1', -40), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o3', -15)],
        "static": [],
    },
    # SC10N:09  SLSSLSSRRL (LLLRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 34/100 best (6, 4, 2, 2, 1, 0, 0, 2, 3, 1) T=12 / 42/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=11
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -40), (('o1', 'ir1', 0), 'o0', -45), (('o3', 'ir3', 0), 'o1', -15), (('o0', 'ir0', 0), 'o2', -5), (('o1', 'ir1', 0), 'o0', -5), (('o2', 'ir2', 0), 'o0', 0), (('o2', 'ir2', 0), 'o0', -20), (('o0', 'ir0', 0), 'o1', -45), (('o3', 'ir3', 0), 'o0', -40), (('o0', 'ir0', 0), 'o3', -25)],
        "static": [],
    },
    # SC10N:10  LSSLSSRSSL (LLLRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 35/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=11 / 37/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -50), (('o1', 'ir1', 0), 'o3', -35), (('o3', 'ir3', 0), 'o1', -15), (('o0', 'ir0', 0), 'o3', -35), (('o2', 'ir2', 0), 'o0', -10), (('o3', 'ir3', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -15), (('o2', 'ir2', 0), 'o0', -45), (('o0', 'ir0', 0), 'o2', -20), (('o3', 'ir3', 0), 'o2', -50)],
        "static": [],
    },
    # SC10N:11  RLRLRRRSRR (LLRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 33/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=12 / 40/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -50), (('o3', 'ir3', 0), 'o2', -15), (('o3', 'ir3', 0), 'o0', -50), (('o0', 'ir0', 0), 'o3', -20), (('o1', 'ir1', 0), 'o2', -30), (('o2', 'ir2', 0), 'o3', -10), (('o2', 'ir2', 0), 'o3', -35), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -35)],
        "static": [],
    },
    # SC10N:12  RRRLRLSRSR (LLRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 23/100 best (1, 2, 0, 3, 3, 2, 1, 2, 6, 2) T=12 / 27/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o1', -50), (('o3', 'ir3', 0), 'o0', -5), (('o2', 'ir2', 0), 'o1', -40), (('o3', 'ir3', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -20), (('o1', 'ir1', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -35), (('o0', 'ir0', 0), 'o1', -35)],
        "static": [],
    },
    # SC10N:13  LRRSSSRRRL (LLRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 34/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12 / 30/100 best (1, 3, 0, 0, 1, 6, 0, 0, 2, 0) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o1', -45), (('o2', 'ir2', 0), 'o3', -50), (('o1', 'ir1', 0), 'o3', -5), (('o1', 'ir1', 0), 'o3', -35), (('o2', 'ir2', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -25), (('o0', 'ir0', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', 0)],
        "static": [],
    },
    # SC10N:14  LSRSRRSSLR (LLRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 26/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=12 / 28/100 best (0, 0, 4, 3, 3, 0, 3, 0, 3, 3) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', -50), (('o0', 'ir0', 0), 'o1', -15), (('o1', 'ir1', 0), 'o2', -15), (('o0', 'ir0', 0), 'o2', 0), (('o2', 'ir2', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -15), (('o2', 'ir2', 0), 'o3', -45)],
        "static": [],
    },
    # SC10N:15  LSRSRLSSSR (LLRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 17/100 best (1, 4, 2, 4, 4, 6, 0, 1, 1, 0) T=12 / 33/100 best (1, 4, 2, 4, 4, 6, 0, 1, 1, 0) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -50), (('o3', 'ir3', 0), 'o1', -50), (('o0', 'ir0', 0), 'o1', -45), (('o2', 'ir2', 0), 'o0', -35), (('o3', 'ir3', 0), 'o0', -5), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o1', -25), (('o1', 'ir1', 0), 'o3', -5), (('o2', 'ir2', 0), 'o0', 0), (('o0', 'ir0', 0), 'o1', -30)],
        "static": [],
    },
    # SC10N:16  SRLLRSSSSS (LLRRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 47/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=11 / 29/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=10
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -15), (('o1', 'ir1', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -10), (('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o1', -15), (('o1', 'ir1', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -50), (('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o2', -35), (('o3', 'ir3', 0), 'o1', -10)],
        "static": [],
    },
    # SC10N:17  SLSSRSSLSS (LLRSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 59/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=11 / 38/100 best (0, 3, 0, 2, 0, 2, 2, 1, 2, 1) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -10), (('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o3', -50), (('o0', 'ir0', 0), 'o2', -35), (('o3', 'ir3', 0), 'o0', -10), (('o1', 'ir1', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -50), (('o2', 'ir2', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', 0), (('o2', 'ir2', 0), 'o0', -20)],
        "static": [],
    },
    # SC10N:18  SSLSSSSSLS (LLSSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 59/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=11 / 56/100 best (1, 0, 2, 2, 0, 4, 1, 0, 3, 2) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -20), (('o2', 'ir2', 0), 'o0', -35), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o1', -15), (('o2', 'ir2', 0), 'o0', -50), (('o3', 'ir3', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', -40), (('o2', 'ir2', 0), 'o0', -10), (('o0', 'ir0', 0), 'o3', -30), (('o0', 'ir0', 0), 'o2', -5)],
        "static": [],
    },
    # SC10N:19  RRRRLRRRRR (LRRRRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 34/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=13 / 41/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -20), (('o3', 'ir3', 0), 'o0', -50), (('o3', 'ir3', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o1', -50), (('o0', 'ir0', 0), 'o1', 0), (('o2', 'ir2', 0), 'o3', -35), (('o1', 'ir1', 0), 'o2', -35), (('o0', 'ir0', 0), 'o1', -35)],
        "static": [],
    },
    # SC10N:20  RLRSRSRRRR (LRRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 36/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12 / 38/100 best (2, 0, 2, 1, 4, 0, 0, 2, 2, 6) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -45), (('o3', 'ir3', 0), 'o2', 0), (('o3', 'ir3', 0), 'o0', -30), (('o1', 'ir1', 0), 'o3', 0), (('o2', 'ir2', 0), 'o3', -40), (('o0', 'ir0', 0), 'o2', -5), (('o1', 'ir1', 0), 'o2', -25), (('o1', 'ir1', 0), 'o2', -45), (('o2', 'ir2', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -30)],
        "static": [],
    },
    # SC10N:21  RRSRLSRRRS (LRRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (0, 4, 2, 3, 2, 0, 4, 0, 3, 0) T=12 / 25/100 best (0, 3, 6, 6, 3, 3, 1, 2, 0, 3) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -5), (('o2', 'ir2', 0), 'o3', -45), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o0', -40), (('o0', 'ir0', 0), 'o3', -30), (('o1', 'ir1', 0), 'o3', -45), (('o3', 'ir3', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -10), (('o0', 'ir0', 0), 'o1', -50), (('o1', 'ir1', 0), 'o3', -25)],
        "static": [],
    },
    # SC10N:22  SLRSRSRRSR (LRRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (2, 1, 4, 1, 0, 4, 4, 0, 3, 0) T=12 / 30/100 best (2, 3, 3, 2, 1, 3, 0, 2, 1, 4) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o0', 0), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o0', -50), (('o0', 'ir0', 0), 'o2', 0), (('o1', 'ir1', 0), 'o2', -5), (('o3', 'ir3', 0), 'o1', -25), (('o2', 'ir2', 0), 'o3', -40), (('o1', 'ir1', 0), 'o2', -20), (('o1', 'ir1', 0), 'o3', -45), (('o3', 'ir3', 0), 'o0', 0)],
        "static": [],
    },
    # SC10N:23  SRRSSLSRSR (LRRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 29/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=12 / 41/100 best (1, 0, 0, 4, 1, 3, 1, 0, 6, 4) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o2', -35), (('o2', 'ir2', 0), 'o3', -20), (('o2', 'ir2', 0), 'o3', 0), (('o2', 'ir2', 0), 'o0', -35), (('o3', 'ir3', 0), 'o1', -45), (('o1', 'ir1', 0), 'o0', -35), (('o3', 'ir3', 0), 'o1', -5), (('o3', 'ir3', 0), 'o0', -30), (('o0', 'ir0', 0), 'o2', -20), (('o1', 'ir1', 0), 'o2', -5)],
        "static": [],
    },
]

conflict_scenarios_12_cars_new = [
    # SC12N:00  LLLRLSLLSLLL (LLLLLLLLLRSS)  cc_conflict=True  delay plans solving it (r0/r1): 11/100 best (0, 2, 2, 3, 4, 1, 2, 0, 2, 6, 4, 1) T=13 / 12/100 best (0, 2, 2, 3, 4, 1, 2, 0, 2, 6, 4, 1) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -35), (('o0', 'ir0', 0), 'o3', -5), (('o3', 'ir3', 0), 'o2', -25), (('o2', 'ir2', 0), 'o3', -50), (('o2', 'ir2', 0), 'o1', -35), (('o2', 'ir2', 0), 'o0', 0), (('o3', 'ir3', 0), 'o2', -5), (('o2', 'ir2', 0), 'o1', -15), (('o0', 'ir0', 0), 'o2', -55), (('o1', 'ir1', 0), 'o0', -40), (('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -40)],
        "static": [],
    },
    # SC12N:01  LLLSSLLLSLSL (LLLLLLLLSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=13 / 22/100 best (1, 4, 3, 3, 3, 2, 6, 2, 4, 3, 0, 1) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o3', -20), (('o3', 'ir3', 0), 'o2', -5), (('o1', 'ir1', 0), 'o3', -55), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -40), (('o1', 'ir1', 0), 'o0', -25), (('o1', 'ir1', 0), 'o0', -10), (('o0', 'ir0', 0), 'o2', -40), (('o0', 'ir0', 0), 'o3', -55), (('o2', 'ir2', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', -55)],
        "static": [],
    },
    # SC12N:02  LLRLRLRLLRLR (LLLLLLLRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=11 / 18/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -50), (('o2', 'ir2', 0), 'o1', -10), (('o1', 'ir1', 0), 'o2', -15), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o0', 0), (('o1', 'ir1', 0), 'o0', -55), (('o2', 'ir2', 0), 'o3', -40), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o0', -30), (('o0', 'ir0', 0), 'o1', -25), (('o3', 'ir3', 0), 'o2', -25), (('o0', 'ir0', 0), 'o1', -5)],
        "static": [],
    },
    # SC12N:03  LSSLRLLSLLSL (LLLLLLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 18/100 best (4, 2, 6, 1, 2, 1, 2, 1, 4, 3, 1, 6) T=13 / 23/100 best (0, 2, 3, 0, 2, 3, 1, 0, 2, 0, 3, 6) T=13
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -45), (('o3', 'ir3', 0), 'o1', -5), (('o0', 'ir0', 0), 'o2', -15), (('o0', 'ir0', 0), 'o3', -55), (('o2', 'ir2', 0), 'o3', -55), (('o0', 'ir0', 0), 'o3', 0), (('o1', 'ir1', 0), 'o0', -30), (('o2', 'ir2', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -15), (('o1', 'ir1', 0), 'o0', -45), (('o1', 'ir1', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -40)],
        "static": [],
    },
    # SC12N:04  RRRLRRLLLRLL (LLLLLLRRRRRR)  cc_conflict=True  delay plans solving it (r0/r1): 28/100 best (2, 0, 0, 3, 2, 4, 1, 0, 0, 6, 4, 2) T=13 / 22/100 best (2, 0, 0, 3, 2, 4, 1, 0, 0, 6, 4, 2) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -20), (('o3', 'ir3', 0), 'o0', -10), (('o2', 'ir2', 0), 'o3', -15), (('o3', 'ir3', 0), 'o2', -30), (('o3', 'ir3', 0), 'o0', -55), (('o2', 'ir2', 0), 'o3', -30), (('o1', 'ir1', 0), 'o0', -50), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o3', -40), (('o2', 'ir2', 0), 'o3', -55), (('o1', 'ir1', 0), 'o0', 0), (('o0', 'ir0', 0), 'o3', -10)],
        "static": [],
    },
    # SC12N:05  RLSLLRRRLLRR (LLLLLRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 12/100 best (0, 4, 1, 3, 0, 2, 3, 0, 6, 3, 3, 2) T=13 / 12/100 best (0, 4, 1, 3, 0, 2, 3, 0, 6, 3, 3, 2) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o0', -55), (('o2', 'ir2', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -50), (('o1', 'ir1', 0), 'o0', -5), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o3', -20), (('o0', 'ir0', 0), 'o1', -50), (('o3', 'ir3', 0), 'o2', -5), (('o1', 'ir1', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', -25), (('o3', 'ir3', 0), 'o0', -45)],
        "static": [],
    },
    # SC12N:06  LLRRSLLRLRSR (LLLLLRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 18/100 best (2, 6, 6, 1, 0, 6, 1, 0, 1, 2, 0, 0) T=14 / 21/100 best (2, 2, 4, 3, 1, 0, 3, 2, 3, 4, 1, 6) T=14
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o3', -40), (('o0', 'ir0', 0), 'o1', -10), (('o2', 'ir2', 0), 'o0', -55), (('o1', 'ir1', 0), 'o0', -20), (('o1', 'ir1', 0), 'o0', -55), (('o1', 'ir1', 0), 'o2', -5), (('o3', 'ir3', 0), 'o2', -10), (('o0', 'ir0', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -40), (('o3', 'ir3', 0), 'o0', -25)],
        "static": [],
    },
    # SC12N:07  LRRLLSLLSRRS (LLLLLRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (0, 4, 1, 3, 0, 2, 3, 0, 6, 3, 3, 2) T=12 / 14/100 best (2, 6, 6, 1, 0, 6, 1, 0, 1, 2, 0, 0) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o3', -15), (('o3', 'ir3', 0), 'o0', -50), (('o2', 'ir2', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o2', -30), (('o1', 'ir1', 0), 'o0', -50), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -30), (('o0', 'ir0', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -20), (('o3', 'ir3', 0), 'o1', -5)],
        "static": [],
    },
    # SC12N:08  SLSLSRRRSLLL (LLLLLRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 14/100 best (1, 0, 0, 1, 1, 6, 6, 1, 3, 2, 1, 4) T=13 / 22/100 best (1, 0, 0, 1, 1, 6, 6, 1, 3, 2, 1, 4) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -50), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o0', -10), (('o0', 'ir0', 0), 'o3', -50), (('o1', 'ir1', 0), 'o3', -50), (('o2', 'ir2', 0), 'o3', -30), (('o3', 'ir3', 0), 'o0', -50), (('o0', 'ir0', 0), 'o1', -25), (('o1', 'ir1', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', -10), (('o1', 'ir1', 0), 'o0', -5)],
        "static": [],
    },
    # SC12N:09  SSRSLSLLLLRS (LLLLLRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=12 / 33/100 best (0, 2, 0, 2, 0, 1, 0, 4, 3, 4, 3, 3) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -20), (('o0', 'ir0', 0), 'o2', -30), (('o0', 'ir0', 0), 'o1', -45), (('o0', 'ir0', 0), 'o2', -5), (('o2', 'ir2', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -55), (('o3', 'ir3', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -15), (('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -35), (('o3', 'ir3', 0), 'o0', -35), (('o1', 'ir1', 0), 'o3', -55)],
        "static": [],
    },
    # SC12N:10  SSSRLLSLLSLS (LLLLLRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=13 / 29/100 best (3, 0, 3, 4, 0, 0, 1, 2, 3, 2, 4, 3) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -5), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -55), (('o0', 'ir0', 0), 'o1', -35), (('o1', 'ir1', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -35), (('o2', 'ir2', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -50), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o2', -5), (('o3', 'ir3', 0), 'o2', -15), (('o3', 'ir3', 0), 'o1', 0)],
        "static": [],
    },
    # SC12N:11  SLLSLSSSLLSS (LLLLLSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 30/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=12 / 34/100 best (2, 4, 2, 4, 0, 2, 4, 1, 1, 1, 0, 1) T=11
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -5), (('o1', 'ir1', 0), 'o0', -30), (('o1', 'ir1', 0), 'o0', -45), (('o0', 'ir0', 0), 'o2', -15), (('o2', 'ir2', 0), 'o1', -5), (('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o1', -35), (('o3', 'ir3', 0), 'o2', -20), (('o0', 'ir0', 0), 'o3', -45), (('o2', 'ir2', 0), 'o0', -20), (('o2', 'ir2', 0), 'o0', -35)],
        "static": [],
    },
    # SC12N:12  RSLRRRRLRRLL (LLLLRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 24/100 best (3, 0, 1, 0, 1, 3, 3, 2, 3, 1, 4, 2) T=12 / 20/100 best (6, 0, 0, 2, 1, 0, 1, 6, 1, 6, 1, 1) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -15), (('o3', 'ir3', 0), 'o1', -5), (('o2', 'ir2', 0), 'o1', 0), (('o1', 'ir1', 0), 'o2', -40), (('o1', 'ir1', 0), 'o2', -55), (('o1', 'ir1', 0), 'o2', -5), (('o0', 'ir0', 0), 'o1', -30), (('o3', 'ir3', 0), 'o2', -25), (('o3', 'ir3', 0), 'o0', -40), (('o0', 'ir0', 0), 'o1', -50), (('o2', 'ir2', 0), 'o1', -30), (('o1', 'ir1', 0), 'o0', -20)],
        "static": [],
    },
    # SC12N:13  RRLLRLRSRLRS (LLLLRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 16/100 best (0, 2, 2, 3, 4, 1, 2, 0, 2, 6, 4, 1) T=13 / 19/100 best (0, 1, 3, 0, 3, 4, 6, 4, 6, 0, 2, 3) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -10), (('o2', 'ir2', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -30), (('o1', 'ir1', 0), 'o0', -40), (('o3', 'ir3', 0), 'o0', -40), (('o3', 'ir3', 0), 'o2', -5), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', 0), (('o1', 'ir1', 0), 'o2', -55), (('o1', 'ir1', 0), 'o0', -25), (('o3', 'ir3', 0), 'o0', -25), (('o0', 'ir0', 0), 'o2', -55)],
        "static": [],
    },
    # SC12N:14  RSRLSLRRRLLS (LLLLRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (6, 3, 2, 1, 4, 4, 1, 6, 1, 0, 1, 0) T=12 / 29/100 best (6, 3, 2, 1, 4, 4, 1, 6, 1, 0, 1, 0) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o1', -5), (('o1', 'ir1', 0), 'o3', -55), (('o3', 'ir3', 0), 'o0', -20), (('o2', 'ir2', 0), 'o1', -55), (('o3', 'ir3', 0), 'o1', -40), (('o3', 'ir3', 0), 'o2', -5), (('o2', 'ir2', 0), 'o3', -25), (('o2', 'ir2', 0), 'o3', -10), (('o0', 'ir0', 0), 'o1', -20), (('o0', 'ir0', 0), 'o3', -55), (('o1', 'ir1', 0), 'o0', 0), (('o1', 'ir1', 0), 'o3', -15)],
        "static": [],
    },
    # SC12N:15  SRLRSSRSLRLL (LLLLRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 36/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=12 / 18/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o1', -30), (('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o3', -5), (('o3', 'ir3', 0), 'o0', -15), (('o3', 'ir3', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', -5), (('o0', 'ir0', 0), 'o1', -25), (('o1', 'ir1', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -30), (('o2', 'ir2', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -5), (('o0', 'ir0', 0), 'o3', -40)],
        "static": [],
    },
    # SC12N:16  LLSRLRSSSRLS (LLLLRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 25/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=12 / 23/100 best (2, 0, 3, 1, 4, 0, 1, 0, 2, 4, 0, 1) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -55), (('o0', 'ir0', 0), 'o3', 0), (('o2', 'ir2', 0), 'o0', -15), (('o1', 'ir1', 0), 'o2', -35), (('o1', 'ir1', 0), 'o0', -20), (('o0', 'ir0', 0), 'o1', -30), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o3', 0), (('o1', 'ir1', 0), 'o3', -55), (('o3', 'ir3', 0), 'o0', -35), (('o0', 'ir0', 0), 'o3', -15), (('o2', 'ir2', 0), 'o0', -30)],
        "static": [],
    },
    # SC12N:17  LSLRLSSRSSLS (LLLLRRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 9/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=14 / 26/100 best (2, 3, 2, 3, 1, 1, 1, 4, 0, 0, 3, 1) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -25), (('o1', 'ir1', 0), 'o3', -55), (('o0', 'ir0', 0), 'o3', -20), (('o2', 'ir2', 0), 'o3', 0), (('o3', 'ir3', 0), 'o2', -10), (('o1', 'ir1', 0), 'o3', -15), (('o0', 'ir0', 0), 'o2', -5), (('o2', 'ir2', 0), 'o3', -40), (('o1', 'ir1', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -50), (('o1', 'ir1', 0), 'o0', -30), (('o2', 'ir2', 0), 'o0', -15)],
        "static": [],
    },
    # SC12N:18  LLLSSSLSSRSS (LLLLRSSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 40/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=11 / 36/100 best (2, 3, 3, 0, 4, 0, 0, 3, 1, 2, 2, 2) T=11
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o1', -20), (('o1', 'ir1', 0), 'o0', -5), (('o2', 'ir2', 0), 'o0', -40), (('o3', 'ir3', 0), 'o1', -40), (('o1', 'ir1', 0), 'o3', -40), (('o0', 'ir0', 0), 'o3', -35), (('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o2', -20), (('o0', 'ir0', 0), 'o1', -50), (('o3', 'ir3', 0), 'o1', -55), (('o2', 'ir2', 0), 'o0', 0)],
        "static": [],
    },
    # SC12N:19  RLSRRRLRLRRR (LLLRRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=12 / 21/100 best (1, 1, 2, 0, 0, 3, 4, 6, 4, 1, 4, 1) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -55), (('o1', 'ir1', 0), 'o0', 0), (('o1', 'ir1', 0), 'o3', -50), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o3', -55), (('o0', 'ir0', 0), 'o1', -5), (('o2', 'ir2', 0), 'o1', -40), (('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o3', -40), (('o3', 'ir3', 0), 'o0', -5), (('o2', 'ir2', 0), 'o3', -5), (('o3', 'ir3', 0), 'o0', -30)],
        "static": [],
    },
    # SC12N:20  RSRLSRRRRLLR (LLLRRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 22/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=12 / 23/100 best (1, 1, 3, 0, 3, 3, 0, 0, 0, 2, 0, 6) T=12
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -30), (('o2', 'ir2', 0), 'o0', -5), (('o0', 'ir0', 0), 'o1', 0), (('o0', 'ir0', 0), 'o3', -55), (('o1', 'ir1', 0), 'o3', -40), (('o1', 'ir1', 0), 'o2', -55), (('o3', 'ir3', 0), 'o0', -20), (('o2', 'ir2', 0), 'o3', -50), (('o1', 'ir1', 0), 'o2', -20), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -40)],
        "static": [],
    },
    # SC12N:21  LLRSRSLRRRRS (LLLRRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 11/100 best (4, 1, 0, 0, 4, 6, 1, 3, 4, 2, 4, 1) T=12 / 24/100 best (3, 3, 1, 6, 3, 1, 6, 3, 3, 0, 0, 1) T=12
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -45), (('o3', 'ir3', 0), 'o0', -10), (('o1', 'ir1', 0), 'o3', -35), (('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o1', -30), (('o1', 'ir1', 0), 'o0', -20), (('o2', 'ir2', 0), 'o3', 0), (('o0', 'ir0', 0), 'o1', -10), (('o2', 'ir2', 0), 'o3', -55), (('o2', 'ir2', 0), 'o3', -25), (('o1', 'ir1', 0), 'o3', -5)],
        "static": [],
    },
    # SC12N:22  RSSLSLRRRRSL (LLLRRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 15/100 best (2, 0, 0, 3, 2, 4, 1, 0, 0, 6, 4, 2) T=13 / 9/100 best (2, 4, 4, 0, 4, 2, 2, 6, 1, 2, 0, 1) T=12
    {
        "agents": [(('o3', 'ir3', 0), 'o0', -15), (('o2', 'ir2', 0), 'o0', -10), (('o1', 'ir1', 0), 'o3', -50), (('o3', 'ir3', 0), 'o2', -55), (('o2', 'ir2', 0), 'o0', -55), (('o0', 'ir0', 0), 'o3', -45), (('o0', 'ir0', 0), 'o1', -20), (('o3', 'ir3', 0), 'o0', -30), (('o3', 'ir3', 0), 'o0', 0), (('o2', 'ir2', 0), 'o3', -25), (('o0', 'ir0', 0), 'o2', -5), (('o1', 'ir1', 0), 'o0', -5)],
        "static": [],
    },
    # SC12N:23  RRSLSLRSLSSR (LLLRRRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 31/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=13 / 29/100 best (1, 1, 2, 1, 1, 1, 2, 3, 3, 1, 2, 6) T=13
    {
        "agents": [(('o3', 'ir3', 0), 'o0', 0), (('o1', 'ir1', 0), 'o2', -40), (('o1', 'ir1', 0), 'o3', -55), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o1', -55), (('o2', 'ir2', 0), 'o1', -20), (('o3', 'ir3', 0), 'o0', -40), (('o2', 'ir2', 0), 'o0', -45), (('o0', 'ir0', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -20), (('o2', 'ir2', 0), 'o0', 0), (('o3', 'ir3', 0), 'o0', -25)],
        "static": [],
    },
]

# ── Larger fleets (2026-12-25), same builder and filters as the 8 / 10 / 12-car pools. ──
conflict_scenarios_14_cars = [
    # SC14:00  SLLSLLLRRLLLLL (LLLLLLLLLLRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 11/100 best (1, 2, 1, 0, 0, 0, 6, 0, 2, 3, 3, 2, 1, 2) T=13 / 6/100 best (1, 2, 1, 0, 0, 0, 6, 0, 2, 3, 3, 2, 1, 2) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o2', 0), (('o3', 'ir3', 0), 'o2', -55), (('o2', 'ir2', 0), 'o1', -55), (('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o2', -20), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -5), (('o2', 'ir2', 0), 'o3', -20), (('o1', 'ir1', 0), 'o2', -30), (('o0', 'ir0', 0), 'o3', -15), (('o1', 'ir1', 0), 'o0', -50), (('o1', 'ir1', 0), 'o0', -65), (('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o3', -55)],
        "static": [],
    },
    # SC14:01  LRSLLSLLLLSSLL (LLLLLLLLLRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 4/100 best (1, 0, 6, 3, 1, 4, 1, 1, 2, 2, 0, 1, 0, 1) T=13 / 6/100 best (1, 2, 1, 0, 0, 0, 6, 0, 2, 3, 3, 2, 1, 2) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -30), (('o2', 'ir2', 0), 'o3', -30), (('o1', 'ir1', 0), 'o3', -65), (('o3', 'ir3', 0), 'o2', -45), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', -55), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o2', -60), (('o0', 'ir0', 0), 'o3', -50), (('o3', 'ir3', 0), 'o1', -25), (('o2', 'ir2', 0), 'o0', -15), (('o0', 'ir0', 0), 'o3', -65), (('o0', 'ir0', 0), 'o3', 0)],
        "static": [],
    },
    # SC14:02  LRSRLLLLSLRLLR (LLLLLLLLRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 4/100 best (1, 2, 1, 0, 0, 0, 6, 0, 2, 3, 3, 2, 1, 2) T=13 / 5/100 best (0, 1, 0, 0, 0, 4, 1, 6, 4, 6, 3, 6, 3, 0) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -45), (('o2', 'ir2', 0), 'o3', -60), (('o0', 'ir0', 0), 'o2', -50), (('o1', 'ir1', 0), 'o2', -50), (('o2', 'ir2', 0), 'o1', -20), (('o3', 'ir3', 0), 'o2', -60), (('o0', 'ir0', 0), 'o3', -5), (('o1', 'ir1', 0), 'o0', -65), (('o1', 'ir1', 0), 'o3', -10), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o1', -20), (('o3', 'ir3', 0), 'o2', -40), (('o0', 'ir0', 0), 'o3', -65), (('o3', 'ir3', 0), 'o0', 0)],
        "static": [],
    },
    # SC14:03  LLLLRRSSLSLLRL (LLLLLLLLRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 8/100 best (3, 2, 1, 4, 4, 0, 3, 0, 3, 3, 6, 2, 0, 3) T=13 / 4/100 best (4, 1, 4, 1, 0, 1, 0, 0, 3, 0, 2, 1, 1, 1) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -55), (('o1', 'ir1', 0), 'o0', -65), (('o0', 'ir0', 0), 'o3', -60), (('o3', 'ir3', 0), 'o2', -65), (('o3', 'ir3', 0), 'o0', -10), (('o1', 'ir1', 0), 'o2', 0), (('o0', 'ir0', 0), 'o2', -20), (('o1', 'ir1', 0), 'o3', -15), (('o3', 'ir3', 0), 'o2', -50), (('o2', 'ir2', 0), 'o0', 0), (('o1', 'ir1', 0), 'o0', -50), (('o0', 'ir0', 0), 'o3', -35), (('o3', 'ir3', 0), 'o0', -35), (('o2', 'ir2', 0), 'o1', -40)],
        "static": [],
    },
    # SC14:04  LLLRLRLLLSLSSS (LLLLLLLLRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 13/100 best (0, 2, 0, 1, 2, 1, 0, 0, 1, 4, 6, 0, 3, 0) T=12 / 20/100 best (0, 2, 0, 1, 2, 1, 0, 0, 1, 4, 6, 0, 3, 0) T=12
    {
        "agents": [(('o0', 'ir0', 0), 'o3', -40), (('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -20), (('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -30), (('o1', 'ir1', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', -65), (('o3', 'ir3', 0), 'o2', -10), (('o1', 'ir1', 0), 'o0', -60), (('o1', 'ir1', 0), 'o3', -30), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o1', -45), (('o1', 'ir1', 0), 'o3', -45), (('o0', 'ir0', 0), 'o2', -5)],
        "static": [],
    },
    # SC14:05  SLSSSLSLLLLRLL (LLLLLLLLRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 11/100 best (0, 3, 2, 3, 4, 3, 6, 1, 0, 2, 2, 0, 4, 6) T=13 / 21/100 best (3, 3, 0, 2, 0, 0, 6, 4, 4, 1, 3, 0, 2, 1) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -60), (('o0', 'ir0', 0), 'o3', -5), (('o1', 'ir1', 0), 'o3', -15), (('o3', 'ir3', 0), 'o1', -30), (('o2', 'ir2', 0), 'o0', -60), (('o1', 'ir1', 0), 'o0', -45), (('o0', 'ir0', 0), 'o2', -20), (('o3', 'ir3', 0), 'o2', -55), (('o2', 'ir2', 0), 'o1', -5), (('o0', 'ir0', 0), 'o3', -65), (('o3', 'ir3', 0), 'o2', -10), (('o0', 'ir0', 0), 'o1', -50), (('o1', 'ir1', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -30)],
        "static": [],
    },
    # SC14:06  RLLSLRLLRLLRRR (LLLLLLLRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 5/100 best (3, 0, 0, 2, 2, 3, 1, 6, 3, 0, 0, 4, 4, 0) T=13 / 4/100 best (2, 2, 2, 4, 3, 6, 0, 1, 0, 3, 1, 4, 4, 0) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o3', -50), (('o0', 'ir0', 0), 'o3', -35), (('o3', 'ir3', 0), 'o2', 0), (('o0', 'ir0', 0), 'o2', -5), (('o2', 'ir2', 0), 'o1', -65), (('o2', 'ir2', 0), 'o3', -35), (('o1', 'ir1', 0), 'o0', 0), (('o3', 'ir3', 0), 'o2', -65), (('o2', 'ir2', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -65), (('o3', 'ir3', 0), 'o2', -45), (('o1', 'ir1', 0), 'o2', -40), (('o1', 'ir1', 0), 'o2', -55), (('o1', 'ir1', 0), 'o2', -25)],
        "static": [],
    },
    # SC14:07  LLSRLLRLRRLRLS (LLLLLLLRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 19/100 best (3, 0, 0, 2, 2, 3, 1, 6, 3, 0, 0, 4, 4, 0) T=13 / 10/100 best (4, 1, 4, 1, 0, 1, 0, 0, 3, 0, 2, 1, 1, 1) T=13
    {
        "agents": [(('o0', 'ir0', 0), 'o3', 0), (('o0', 'ir0', 0), 'o3', -35), (('o1', 'ir1', 0), 'o3', -20), (('o1', 'ir1', 0), 'o2', -65), (('o3', 'ir3', 0), 'o2', -15), (('o3', 'ir3', 0), 'o2', -65), (('o0', 'ir0', 0), 'o1', -65), (('o2', 'ir2', 0), 'o1', -10), (('o3', 'ir3', 0), 'o0', -35), (('o3', 'ir3', 0), 'o0', 0), (('o2', 'ir2', 0), 'o1', -25), (('o2', 'ir2', 0), 'o3', -55), (('o1', 'ir1', 0), 'o0', -5), (('o0', 'ir0', 0), 'o2', -20)],
        "static": [],
    },
    # SC14:08  LRLLRLSSLSRRLL (LLLLLLLRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 20/100 best (1, 3, 3, 0, 0, 0, 6, 4, 0, 6, 2, 2, 4, 1) T=13 / 16/100 best (2, 6, 1, 6, 2, 2, 4, 1, 3, 1, 0, 6, 1, 0) T=13
    {
        "agents": [(('o3', 'ir3', 0), 'o2', 0), (('o2', 'ir2', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o0', -15), (('o0', 'ir0', 0), 'o3', 0), (('o0', 'ir0', 0), 'o2', -55), (('o1', 'ir1', 0), 'o3', -40), (('o1', 'ir1', 0), 'o0', -25), (('o1', 'ir1', 0), 'o3', -60), (('o3', 'ir3', 0), 'o0', -55), (('o0', 'ir0', 0), 'o1', -30), (('o2', 'ir2', 0), 'o1', -25), (('o1', 'ir1', 0), 'o0', -10)],
        "static": [],
    },
    # SC14:09  LSSLLLRLRRLSLS (LLLLLLLRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 4/100 best (3, 2, 1, 4, 4, 0, 3, 0, 3, 3, 6, 2, 0, 3) T=14 / 10/100 best (0, 0, 1, 2, 6, 2, 4, 4, 0, 0, 0, 0, 3, 6) T=13
    {
        "agents": [(('o3', 'ir3', 0), 'o2', -65), (('o3', 'ir3', 0), 'o1', -10), (('o0', 'ir0', 0), 'o2', 0), (('o0', 'ir0', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -50), (('o2', 'ir2', 0), 'o1', -20), (('o2', 'ir2', 0), 'o3', -55), (('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o1', -20), (('o2', 'ir2', 0), 'o3', -5), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o0', -35), (('o0', 'ir0', 0), 'o3', -65), (('o1', 'ir1', 0), 'o3', -60)],
        "static": [],
    },
    # SC14:10  SSLSLLRLLRLSLS (LLLLLLLRRSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 18/100 best (0, 2, 0, 1, 2, 1, 0, 0, 1, 4, 6, 0, 3, 0) T=12 / 8/100 best (3, 1, 6, 0, 0, 1, 1, 3, 3, 0, 0, 4, 1, 1) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o3', -55), (('o1', 'ir1', 0), 'o3', -30), (('o2', 'ir2', 0), 'o1', 0), (('o3', 'ir3', 0), 'o1', -10), (('o1', 'ir1', 0), 'o0', -15), (('o3', 'ir3', 0), 'o2', -65), (('o3', 'ir3', 0), 'o0', -45), (('o0', 'ir0', 0), 'o3', -15), (('o0', 'ir0', 0), 'o3', -40), (('o3', 'ir3', 0), 'o0', -30), (('o2', 'ir2', 0), 'o1', -20), (('o2', 'ir2', 0), 'o0', -50), (('o0', 'ir0', 0), 'o3', -60), (('o1', 'ir1', 0), 'o3', 0)],
        "static": [],
    },
    # SC14:11  SLLSSLSLLSLRSL (LLLLLLLRSSSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 5/100 best (0, 3, 6, 1, 4, 4, 0, 6, 1, 6, 0, 4, 1, 1) T=13 / 11/100 best (2, 0, 4, 3, 2, 3, 1, 1, 3, 3, 1, 1, 0, 1) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o0', -35), (('o3', 'ir3', 0), 'o2', -50), (('o0', 'ir0', 0), 'o3', -15), (('o3', 'ir3', 0), 'o1', -25), (('o3', 'ir3', 0), 'o1', 0), (('o1', 'ir1', 0), 'o0', -35), (('o0', 'ir0', 0), 'o2', -60), (('o1', 'ir1', 0), 'o0', -55), (('o2', 'ir2', 0), 'o1', 0), (('o2', 'ir2', 0), 'o0', -55), (('o1', 'ir1', 0), 'o0', -20), (('o0', 'ir0', 0), 'o1', -45), (('o2', 'ir2', 0), 'o0', -20), (('o3', 'ir3', 0), 'o2', -65)],
        "static": [],
    },
    # SC14:12  RRLLLRRRLLLRSR (LLLLLLRRRRRRRS)  cc_conflict=True  delay plans solving it (r0/r1): 8/100 best (2, 0, 1, 4, 3, 0, 1, 4, 2, 4, 0, 1, 6, 3) T=13 / 10/100 best (4, 1, 4, 1, 0, 1, 0, 0, 3, 0, 2, 1, 1, 1) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o2', -20), (('o0', 'ir0', 0), 'o1', -65), (('o0', 'ir0', 0), 'o3', -10), (('o0', 'ir0', 0), 'o3', -30), (('o0', 'ir0', 0), 'o3', -50), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o2', -5), (('o2', 'ir2', 0), 'o3', -65), (('o3', 'ir3', 0), 'o2', -65), (('o1', 'ir1', 0), 'o0', -45), (('o3', 'ir3', 0), 'o2', -45), (('o2', 'ir2', 0), 'o3', -35), (('o1', 'ir1', 0), 'o3', -60), (('o3', 'ir3', 0), 'o0', -25)],
        "static": [],
    },
    # SC14:13  LLRRSRLRLSRLLR (LLLLLLRRRRRRSS)  cc_conflict=True  delay plans solving it (r0/r1): 8/100 best (0, 1, 4, 0, 3, 4, 6, 0, 2, 0, 4, 6, 1, 3) T=14 / 7/100 best (1, 1, 3, 0, 1, 2, 0, 0, 2, 4, 6, 2, 1, 3) T=13
    {
        "agents": [(('o2', 'ir2', 0), 'o1', -50), (('o1', 'ir1', 0), 'o0', -45), (('o3', 'ir3', 0), 'o0', -65), (('o2', 'ir2', 0), 'o3', -65), (('o1', 'ir1', 0), 'o3', -25), (('o0', 'ir0', 0), 'o1', -50), (('o3', 'ir3', 0), 'o2', -45), (('o2', 'ir2', 0), 'o3', -5), (('o0', 'ir0', 0), 'o3', -65), (('o0', 'ir0', 0), 'o2', -25), (('o2', 'ir2', 0), 'o3', -30), (('o3', 'ir3', 0), 'o2', -15), (('o1', 'ir1', 0), 'o0', -5), (('o3', 'ir3', 0), 'o0', 0)],
        "static": [],
    },
    # SC14:14  LRRLLLRLLRSRSS (LLLLLLRRRRRSSS)  cc_conflict=True  delay plans solving it (r0/r1): 3/100 best (2, 4, 6, 1, 0, 2, 3, 2, 4, 3, 6, 3, 0, 2) T=14 / 9/100 best (3, 3, 0, 2, 0, 0, 6, 4, 4, 1, 3, 0, 2, 1) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -55), (('o0', 'ir0', 0), 'o1', -5), (('o2', 'ir2', 0), 'o3', -55), (('o2', 'ir2', 0), 'o1', -15), (('o3', 'ir3', 0), 'o2', -20), (('o3', 'ir3', 0), 'o2', -60), (('o1', 'ir1', 0), 'o2', -5), (('o0', 'ir0', 0), 'o3', -40), (('o3', 'ir3', 0), 'o2', -35), (('o2', 'ir2', 0), 'o3', 0), (('o1', 'ir1', 0), 'o3', -40), (('o2', 'ir2', 0), 'o3', -30), (('o3', 'ir3', 0), 'o1', 0), (('o0', 'ir0', 0), 'o2', -55)],
        "static": [],
    },
    # SC14:15  LRLSRLLLSLSSRR (LLLLLLRRRRSSSS)  cc_conflict=True  delay plans solving it (r0/r1): 5/100 best (0, 2, 0, 1, 2, 1, 0, 0, 1, 4, 6, 0, 3, 0) T=13 / 9/100 best (3, 0, 0, 2, 2, 3, 1, 6, 3, 0, 0, 4, 4, 0) T=13
    {
        "agents": [(('o1', 'ir1', 0), 'o0', -40), (('o0', 'ir0', 0), 'o1', -15), (('o0', 'ir0', 0), 'o3', -35), (('o2', 'ir2', 0), 'o0', -25), (('o2', 'ir2', 0), 'o3', -65), (('o1', 'ir1', 0), 'o0', -55), (('o3', 'ir3', 0), 'o2', -55), (('o2', 'ir2', 0), 'o1', -40), (('o0', 'ir0', 0), 'o2', 0), (('o1', 'ir1', 0), 'o0', -15), (('o1', 'ir1', 0), 'o3', 0), (('o3', 'ir3', 0), 'o1', -5), (('o2', 'ir2', 0), 'o3', 0), (('o3', 'ir3', 0), 'o0', -40)],
        "static": [],
    },
]

conflict_scenarios_16_cars = [
]


# Grid of 4 x 4 one-way lanes, 12 cars (scripts/cluster/2026-12-29-grid-pool.py).
conflict_scenarios_gr12 = [
    {"agents": [(('E_o1', 'E_ir1', 0), 'X_o7', -30), (('E_o7', 'E_ir7', 0), 'X_o0', -40), (('E_o1', 'E_ir1', 0), 'X_o6', -10), (('E_o0', 'E_ir0', 0), 'X_o5', -55), (('E_o0', 'E_ir0', 0), 'X_o6', -5), (('E_o5', 'E_ir5', 0), 'X_o1', -50), (('E_o6', 'E_ir6', 0), 'X_o3', -5), (('E_o6', 'E_ir6', 0), 'X_o2', -20), (('E_o4', 'E_ir4', 0), 'X_o0', -20), (('E_o2', 'E_ir2', 0), 'X_o4', -15), (('E_o7', 'E_ir7', 0), 'X_o7', -15), (('E_o4', 'E_ir4', 0), 'X_o3', -5)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o3', -25), (('E_o0', 'E_ir0', 0), 'X_o0', -25), (('E_o2', 'E_ir2', 0), 'X_o4', -50), (('E_o3', 'E_ir3', 0), 'X_o6', -15), (('E_o6', 'E_ir6', 0), 'X_o0', -40), (('E_o4', 'E_ir4', 0), 'X_o2', -50), (('E_o4', 'E_ir4', 0), 'X_o4', -25), (('E_o1', 'E_ir1', 0), 'X_o1', -10), (('E_o3', 'E_ir3', 0), 'X_o7', -45), (('E_o7', 'E_ir7', 0), 'X_o1', -55), (('E_o5', 'E_ir5', 0), 'X_o5', -25), (('E_o1', 'E_ir1', 0), 'X_o6', -30)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o1', 0), (('E_o4', 'E_ir4', 0), 'X_o2', -40), (('E_o1', 'E_ir1', 0), 'X_o1', -25), (('E_o7', 'E_ir7', 0), 'X_o7', -50), (('E_o6', 'E_ir6', 0), 'X_o6', -20), (('E_o3', 'E_ir3', 0), 'X_o4', -10), (('E_o3', 'E_ir3', 0), 'X_o6', -30), (('E_o5', 'E_ir5', 0), 'X_o3', -35), (('E_o1', 'E_ir1', 0), 'X_o1', -5), (('E_o3', 'E_ir3', 0), 'X_o7', -45), (('E_o0', 'E_ir0', 0), 'X_o7', -30), (('E_o6', 'E_ir6', 0), 'X_o3', -45)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o6', -50), (('E_o2', 'E_ir2', 0), 'X_o6', -20), (('E_o2', 'E_ir2', 0), 'X_o4', -45), (('E_o5', 'E_ir5', 0), 'X_o2', -30), (('E_o0', 'E_ir0', 0), 'X_o5', -15), (('E_o7', 'E_ir7', 0), 'X_o1', 0), (('E_o5', 'E_ir5', 0), 'X_o2', -45), (('E_o4', 'E_ir4', 0), 'X_o2', -20), (('E_o1', 'E_ir1', 0), 'X_o7', -25), (('E_o1', 'E_ir1', 0), 'X_o1', 0), (('E_o3', 'E_ir3', 0), 'X_o7', -45), (('E_o3', 'E_ir3', 0), 'X_o6', -20)], "static": []},
    {"agents": [(('E_o3', 'E_ir3', 0), 'X_o6', -30), (('E_o4', 'E_ir4', 0), 'X_o4', -30), (('E_o5', 'E_ir5', 0), 'X_o3', -50), (('E_o5', 'E_ir5', 0), 'X_o0', -35), (('E_o7', 'E_ir7', 0), 'X_o1', -25), (('E_o1', 'E_ir1', 0), 'X_o1', -45), (('E_o0', 'E_ir0', 0), 'X_o6', 0), (('E_o6', 'E_ir6', 0), 'X_o2', -20), (('E_o0', 'E_ir0', 0), 'X_o6', -15), (('E_o0', 'E_ir0', 0), 'X_o4', -45), (('E_o5', 'E_ir5', 0), 'X_o3', -10), (('E_o1', 'E_ir1', 0), 'X_o1', -30)], "static": []},
    {"agents": [(('E_o3', 'E_ir3', 0), 'X_o6', -55), (('E_o3', 'E_ir3', 0), 'X_o6', 0), (('E_o7', 'E_ir7', 0), 'X_o3', -40), (('E_o2', 'E_ir2', 0), 'X_o4', 0), (('E_o3', 'E_ir3', 0), 'X_o5', -40), (('E_o2', 'E_ir2', 0), 'X_o5', -50), (('E_o5', 'E_ir5', 0), 'X_o2', -20), (('E_o7', 'E_ir7', 0), 'X_o7', 0), (('E_o6', 'E_ir6', 0), 'X_o2', 0), (('E_o0', 'E_ir0', 0), 'X_o6', -30), (('E_o6', 'E_ir6', 0), 'X_o0', -15), (('E_o2', 'E_ir2', 0), 'X_o6', -15)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o6', -50), (('E_o7', 'E_ir7', 0), 'X_o7', -15), (('E_o4', 'E_ir4', 0), 'X_o1', -10), (('E_o2', 'E_ir2', 0), 'X_o4', -50), (('E_o6', 'E_ir6', 0), 'X_o0', -25), (('E_o2', 'E_ir2', 0), 'X_o4', -35), (('E_o4', 'E_ir4', 0), 'X_o4', -35), (('E_o1', 'E_ir1', 0), 'X_o7', -10), (('E_o3', 'E_ir3', 0), 'X_o6', -45), (('E_o1', 'E_ir1', 0), 'X_o5', -40), (('E_o0', 'E_ir0', 0), 'X_o5', -25), (('E_o7', 'E_ir7', 0), 'X_o0', -45)], "static": []},
    {"agents": [(('E_o3', 'E_ir3', 0), 'X_o3', -35), (('E_o0', 'E_ir0', 0), 'X_o7', -25), (('E_o1', 'E_ir1', 0), 'X_o1', -50), (('E_o5', 'E_ir5', 0), 'X_o0', -35), (('E_o4', 'E_ir4', 0), 'X_o1', -55), (('E_o3', 'E_ir3', 0), 'X_o5', -15), (('E_o0', 'E_ir0', 0), 'X_o6', -10), (('E_o3', 'E_ir3', 0), 'X_o5', -55), (('E_o7', 'E_ir7', 0), 'X_o1', -30), (('E_o5', 'E_ir5', 0), 'X_o1', -15), (('E_o6', 'E_ir6', 0), 'X_o1', -5), (('E_o2', 'E_ir2', 0), 'X_o6', -40)], "static": []},
    {"agents": [(('E_o7', 'E_ir7', 0), 'X_o0', -20), (('E_o3', 'E_ir3', 0), 'X_o7', -55), (('E_o3', 'E_ir3', 0), 'X_o3', -30), (('E_o4', 'E_ir4', 0), 'X_o0', -55), (('E_o3', 'E_ir3', 0), 'X_o3', -5), (('E_o4', 'E_ir4', 0), 'X_o3', -25), (('E_o1', 'E_ir1', 0), 'X_o5', -55), (('E_o7', 'E_ir7', 0), 'X_o3', -35), (('E_o6', 'E_ir6', 0), 'X_o6', -5), (('E_o5', 'E_ir5', 0), 'X_o0', -25), (('E_o1', 'E_ir1', 0), 'X_o5', -15), (('E_o0', 'E_ir0', 0), 'X_o5', -5)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o6', -45), (('E_o0', 'E_ir0', 0), 'X_o4', -20), (('E_o5', 'E_ir5', 0), 'X_o2', -40), (('E_o2', 'E_ir2', 0), 'X_o7', -5), (('E_o2', 'E_ir2', 0), 'X_o4', -20), (('E_o4', 'E_ir4', 0), 'X_o3', -40), (('E_o3', 'E_ir3', 0), 'X_o7', -10), (('E_o5', 'E_ir5', 0), 'X_o5', 0), (('E_o6', 'E_ir6', 0), 'X_o0', -5), (('E_o7', 'E_ir7', 0), 'X_o0', -25), (('E_o4', 'E_ir4', 0), 'X_o1', -55), (('E_o3', 'E_ir3', 0), 'X_o7', -50)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o0', -45), (('E_o3', 'E_ir3', 0), 'X_o3', -20), (('E_o2', 'E_ir2', 0), 'X_o5', -45), (('E_o0', 'E_ir0', 0), 'X_o6', 0), (('E_o1', 'E_ir1', 0), 'X_o5', -30), (('E_o4', 'E_ir4', 0), 'X_o1', -25), (('E_o0', 'E_ir0', 0), 'X_o5', -45), (('E_o6', 'E_ir6', 0), 'X_o1', -30), (('E_o2', 'E_ir2', 0), 'X_o6', -5), (('E_o5', 'E_ir5', 0), 'X_o5', -40), (('E_o3', 'E_ir3', 0), 'X_o3', -40), (('E_o7', 'E_ir7', 0), 'X_o1', -55)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o3', -25), (('E_o2', 'E_ir2', 0), 'X_o5', -40), (('E_o7', 'E_ir7', 0), 'X_o1', 0), (('E_o3', 'E_ir3', 0), 'X_o3', -30), (('E_o0', 'E_ir0', 0), 'X_o4', -35), (('E_o6', 'E_ir6', 0), 'X_o2', -45), (('E_o5', 'E_ir5', 0), 'X_o1', -15), (('E_o0', 'E_ir0', 0), 'X_o0', -10), (('E_o4', 'E_ir4', 0), 'X_o1', -5), (('E_o4', 'E_ir4', 0), 'X_o4', -30), (('E_o0', 'E_ir0', 0), 'X_o6', -55), (('E_o3', 'E_ir3', 0), 'X_o6', -15)], "static": []},
    {"agents": [(('E_o5', 'E_ir5', 0), 'X_o5', -50), (('E_o7', 'E_ir7', 0), 'X_o1', -20), (('E_o7', 'E_ir7', 0), 'X_o2', 0), (('E_o5', 'E_ir5', 0), 'X_o1', -25), (('E_o6', 'E_ir6', 0), 'X_o2', -40), (('E_o7', 'E_ir7', 0), 'X_o0', -45), (('E_o6', 'E_ir6', 0), 'X_o1', -25), (('E_o2', 'E_ir2', 0), 'X_o4', -45), (('E_o5', 'E_ir5', 0), 'X_o2', -5), (('E_o2', 'E_ir2', 0), 'X_o7', -10), (('E_o3', 'E_ir3', 0), 'X_o5', -35), (('E_o4', 'E_ir4', 0), 'X_o2', -45)], "static": []},
    {"agents": [(('E_o7', 'E_ir7', 0), 'X_o0', -15), (('E_o6', 'E_ir6', 0), 'X_o0', -40), (('E_o0', 'E_ir0', 0), 'X_o4', -40), (('E_o1', 'E_ir1', 0), 'X_o4', -55), (('E_o3', 'E_ir3', 0), 'X_o5', -30), (('E_o1', 'E_ir1', 0), 'X_o6', 0), (('E_o3', 'E_ir3', 0), 'X_o3', -50), (('E_o6', 'E_ir6', 0), 'X_o0', -15), (('E_o0', 'E_ir0', 0), 'X_o4', 0), (('E_o0', 'E_ir0', 0), 'X_o4', -55), (('E_o0', 'E_ir0', 0), 'X_o6', -15), (('E_o3', 'E_ir3', 0), 'X_o5', -15)], "static": []},
    {"agents": [(('E_o1', 'E_ir1', 0), 'X_o5', -50), (('E_o4', 'E_ir4', 0), 'X_o4', -55), (('E_o6', 'E_ir6', 0), 'X_o2', -55), (('E_o7', 'E_ir7', 0), 'X_o3', 0), (('E_o3', 'E_ir3', 0), 'X_o7', -25), (('E_o2', 'E_ir2', 0), 'X_o7', -5), (('E_o6', 'E_ir6', 0), 'X_o0', -15), (('E_o7', 'E_ir7', 0), 'X_o0', -20), (('E_o4', 'E_ir4', 0), 'X_o3', -5), (('E_o2', 'E_ir2', 0), 'X_o5', -40), (('E_o0', 'E_ir0', 0), 'X_o7', -25), (('E_o0', 'E_ir0', 0), 'X_o6', -45)], "static": []},
    {"agents": [(('E_o1', 'E_ir1', 0), 'X_o6', -20), (('E_o1', 'E_ir1', 0), 'X_o5', -35), (('E_o4', 'E_ir4', 0), 'X_o3', -5), (('E_o6', 'E_ir6', 0), 'X_o0', -45), (('E_o3', 'E_ir3', 0), 'X_o6', -35), (('E_o2', 'E_ir2', 0), 'X_o5', -35), (('E_o2', 'E_ir2', 0), 'X_o2', -50), (('E_o6', 'E_ir6', 0), 'X_o1', -5), (('E_o5', 'E_ir5', 0), 'X_o1', -35), (('E_o0', 'E_ir0', 0), 'X_o0', -10), (('E_o3', 'E_ir3', 0), 'X_o6', -55), (('E_o4', 'E_ir4', 0), 'X_o4', -20)], "static": []},
    {"agents": [(('E_o7', 'E_ir7', 0), 'X_o7', -45), (('E_o7', 'E_ir7', 0), 'X_o3', -30), (('E_o2', 'E_ir2', 0), 'X_o6', -20), (('E_o6', 'E_ir6', 0), 'X_o0', -5), (('E_o6', 'E_ir6', 0), 'X_o1', -35), (('E_o1', 'E_ir1', 0), 'X_o6', 0), (('E_o0', 'E_ir0', 0), 'X_o6', -25), (('E_o3', 'E_ir3', 0), 'X_o3', -15), (('E_o0', 'E_ir0', 0), 'X_o6', -40), (('E_o1', 'E_ir1', 0), 'X_o1', -55), (('E_o3', 'E_ir3', 0), 'X_o6', -45), (('E_o4', 'E_ir4', 0), 'X_o1', -40)], "static": []},
    {"agents": [(('E_o5', 'E_ir5', 0), 'X_o1', -5), (('E_o4', 'E_ir4', 0), 'X_o4', 0), (('E_o2', 'E_ir2', 0), 'X_o7', -20), (('E_o3', 'E_ir3', 0), 'X_o4', -35), (('E_o0', 'E_ir0', 0), 'X_o6', -15), (('E_o5', 'E_ir5', 0), 'X_o0', -55), (('E_o5', 'E_ir5', 0), 'X_o0', -40), (('E_o6', 'E_ir6', 0), 'X_o2', -45), (('E_o2', 'E_ir2', 0), 'X_o6', 0), (('E_o0', 'E_ir0', 0), 'X_o6', 0), (('E_o1', 'E_ir1', 0), 'X_o6', -50), (('E_o7', 'E_ir7', 0), 'X_o2', -15)], "static": []},
    {"agents": [(('E_o0', 'E_ir0', 0), 'X_o6', -40), (('E_o0', 'E_ir0', 0), 'X_o4', -10), (('E_o1', 'E_ir1', 0), 'X_o6', -55), (('E_o6', 'E_ir6', 0), 'X_o2', -45), (('E_o4', 'E_ir4', 0), 'X_o4', -30), (('E_o7', 'E_ir7', 0), 'X_o2', -35), (('E_o1', 'E_ir1', 0), 'X_o5', -5), (('E_o6', 'E_ir6', 0), 'X_o6', 0), (('E_o6', 'E_ir6', 0), 'X_o3', -15), (('E_o5', 'E_ir5', 0), 'X_o5', -35), (('E_o2', 'E_ir2', 0), 'X_o4', -5), (('E_o3', 'E_ir3', 0), 'X_o5', -25)], "static": []},
    {"agents": [(('E_o4', 'E_ir4', 0), 'X_o2', -40), (('E_o1', 'E_ir1', 0), 'X_o4', -55), (('E_o0', 'E_ir0', 0), 'X_o4', -5), (('E_o6', 'E_ir6', 0), 'X_o6', -15), (('E_o5', 'E_ir5', 0), 'X_o0', -20), (('E_o7', 'E_ir7', 0), 'X_o3', 0), (('E_o4', 'E_ir4', 0), 'X_o4', -10), (('E_o1', 'E_ir1', 0), 'X_o6', 0), (('E_o0', 'E_ir0', 0), 'X_o0', -40), (('E_o2', 'E_ir2', 0), 'X_o2', -10), (('E_o7', 'E_ir7', 0), 'X_o2', -30), (('E_o3', 'E_ir3', 0), 'X_o7', 0)], "static": []},
    {"agents": [(('E_o3', 'E_ir3', 0), 'X_o3', -25), (('E_o2', 'E_ir2', 0), 'X_o2', -20), (('E_o7', 'E_ir7', 0), 'X_o7', -50), (('E_o7', 'E_ir7', 0), 'X_o1', -5), (('E_o6', 'E_ir6', 0), 'X_o2', -25), (('E_o6', 'E_ir6', 0), 'X_o2', -50), (('E_o0', 'E_ir0', 0), 'X_o0', 0), (('E_o0', 'E_ir0', 0), 'X_o6', -30), (('E_o7', 'E_ir7', 0), 'X_o7', -25), (('E_o0', 'E_ir0', 0), 'X_o5', -50), (('E_o4', 'E_ir4', 0), 'X_o4', 0), (('E_o4', 'E_ir4', 0), 'X_o2', -20)], "static": []},
    {"agents": [(('E_o1', 'E_ir1', 0), 'X_o4', -10), (('E_o4', 'E_ir4', 0), 'X_o1', -30), (('E_o5', 'E_ir5', 0), 'X_o5', -35), (('E_o3', 'E_ir3', 0), 'X_o3', -25), (('E_o6', 'E_ir6', 0), 'X_o0', -40), (('E_o5', 'E_ir5', 0), 'X_o3', 0), (('E_o5', 'E_ir5', 0), 'X_o1', -50), (('E_o2', 'E_ir2', 0), 'X_o2', -10), (('E_o7', 'E_ir7', 0), 'X_o0', 0), (('E_o7', 'E_ir7', 0), 'X_o0', -25), (('E_o1', 'E_ir1', 0), 'X_o5', -25), (('E_o2', 'E_ir2', 0), 'X_o2', -40)], "static": []},
    {"agents": [(('E_o4', 'E_ir4', 0), 'X_o4', -15), (('E_o5', 'E_ir5', 0), 'X_o0', -30), (('E_o6', 'E_ir6', 0), 'X_o3', -10), (('E_o2', 'E_ir2', 0), 'X_o7', -15), (('E_o3', 'E_ir3', 0), 'X_o7', -40), (('E_o4', 'E_ir4', 0), 'X_o4', -40), (('E_o1', 'E_ir1', 0), 'X_o5', -50), (('E_o5', 'E_ir5', 0), 'X_o2', -15), (('E_o5', 'E_ir5', 0), 'X_o2', -50), (('E_o1', 'E_ir1', 0), 'X_o1', 0), (('E_o1', 'E_ir1', 0), 'X_o5', -30), (('E_o7', 'E_ir7', 0), 'X_o3', -55)], "static": []},
    {"agents": [(('E_o5', 'E_ir5', 0), 'X_o0', -25), (('E_o4', 'E_ir4', 0), 'X_o2', -15), (('E_o6', 'E_ir6', 0), 'X_o3', -25), (('E_o2', 'E_ir2', 0), 'X_o4', -5), (('E_o4', 'E_ir4', 0), 'X_o1', -40), (('E_o7', 'E_ir7', 0), 'X_o1', -15), (('E_o1', 'E_ir1', 0), 'X_o5', -50), (('E_o3', 'E_ir3', 0), 'X_o7', 0), (('E_o2', 'E_ir2', 0), 'X_o5', -20), (('E_o2', 'E_ir2', 0), 'X_o2', -55), (('E_o7', 'E_ir7', 0), 'X_o0', 0), (('E_o5', 'E_ir5', 0), 'X_o0', -45)], "static": []},
    {"agents": [(('E_o0', 'E_ir0', 0), 'X_o5', -20), (('E_o4', 'E_ir4', 0), 'X_o3', -50), (('E_o4', 'E_ir4', 0), 'X_o3', 0), (('E_o2', 'E_ir2', 0), 'X_o7', -40), (('E_o2', 'E_ir2', 0), 'X_o4', -5), (('E_o6', 'E_ir6', 0), 'X_o3', -20), (('E_o4', 'E_ir4', 0), 'X_o2', -30), (('E_o5', 'E_ir5', 0), 'X_o1', -55), (('E_o7', 'E_ir7', 0), 'X_o3', -40), (('E_o6', 'E_ir6', 0), 'X_o2', -40), (('E_o7', 'E_ir7', 0), 'X_o0', -5), (('E_o1', 'E_ir1', 0), 'X_o7', -10)], "static": []},
    {"agents": [(('E_o5', 'E_ir5', 0), 'X_o3', 0), (('E_o3', 'E_ir3', 0), 'X_o6', -40), (('E_o3', 'E_ir3', 0), 'X_o6', -55), (('E_o6', 'E_ir6', 0), 'X_o1', -30), (('E_o3', 'E_ir3', 0), 'X_o5', -15), (('E_o4', 'E_ir4', 0), 'X_o3', -25), (('E_o0', 'E_ir0', 0), 'X_o5', -50), (('E_o1', 'E_ir1', 0), 'X_o6', -45), (('E_o7', 'E_ir7', 0), 'X_o3', -20), (('E_o2', 'E_ir2', 0), 'X_o2', 0), (('E_o5', 'E_ir5', 0), 'X_o1', -50), (('E_o6', 'E_ir6', 0), 'X_o2', -5)], "static": []},
    {"agents": [(('E_o7', 'E_ir7', 0), 'X_o2', -35), (('E_o2', 'E_ir2', 0), 'X_o6', -25), (('E_o5', 'E_ir5', 0), 'X_o1', -15), (('E_o1', 'E_ir1', 0), 'X_o5', -10), (('E_o3', 'E_ir3', 0), 'X_o4', -35), (('E_o4', 'E_ir4', 0), 'X_o2', -50), (('E_o3', 'E_ir3', 0), 'X_o5', 0), (('E_o0', 'E_ir0', 0), 'X_o7', -45), (('E_o6', 'E_ir6', 0), 'X_o1', -45), (('E_o7', 'E_ir7', 0), 'X_o2', -50), (('E_o0', 'E_ir0', 0), 'X_o4', -15), (('E_o4', 'E_ir4', 0), 'X_o2', -10)], "static": []},
    {"agents": [(('E_o2', 'E_ir2', 0), 'X_o2', -10), (('E_o3', 'E_ir3', 0), 'X_o5', -20), (('E_o6', 'E_ir6', 0), 'X_o1', -30), (('E_o2', 'E_ir2', 0), 'X_o4', -25), (('E_o2', 'E_ir2', 0), 'X_o4', -45), (('E_o0', 'E_ir0', 0), 'X_o4', -20), (('E_o6', 'E_ir6', 0), 'X_o6', 0), (('E_o4', 'E_ir4', 0), 'X_o4', -35), (('E_o1', 'E_ir1', 0), 'X_o5', -40), (('E_o7', 'E_ir7', 0), 'X_o1', -50), (('E_o3', 'E_ir3', 0), 'X_o5', 0), (('E_o1', 'E_ir1', 0), 'X_o4', -5)], "static": []},
    {"agents": [(('E_o5', 'E_ir5', 0), 'X_o3', 0), (('E_o2', 'E_ir2', 0), 'X_o6', -15), (('E_o3', 'E_ir3', 0), 'X_o5', -10), (('E_o0', 'E_ir0', 0), 'X_o4', -30), (('E_o2', 'E_ir2', 0), 'X_o2', -35), (('E_o5', 'E_ir5', 0), 'X_o0', -20), (('E_o5', 'E_ir5', 0), 'X_o2', -45), (('E_o4', 'E_ir4', 0), 'X_o2', -15), (('E_o0', 'E_ir0', 0), 'X_o0', -5), (('E_o4', 'E_ir4', 0), 'X_o2', -35), (('E_o1', 'E_ir1', 0), 'X_o4', -30), (('E_o7', 'E_ir7', 0), 'X_o0', 0)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o3', -20), (('E_o5', 'E_ir5', 0), 'X_o5', 0), (('E_o7', 'E_ir7', 0), 'X_o2', -40), (('E_o5', 'E_ir5', 0), 'X_o5', -50), (('E_o1', 'E_ir1', 0), 'X_o7', -5), (('E_o4', 'E_ir4', 0), 'X_o1', -20), (('E_o3', 'E_ir3', 0), 'X_o7', -30), (('E_o4', 'E_ir4', 0), 'X_o4', -50), (('E_o6', 'E_ir6', 0), 'X_o3', -40), (('E_o1', 'E_ir1', 0), 'X_o6', -45), (('E_o7', 'E_ir7', 0), 'X_o1', -10), (('E_o0', 'E_ir0', 0), 'X_o6', -45)], "static": []},
    {"agents": [(('E_o0', 'E_ir0', 0), 'X_o4', -15), (('E_o5', 'E_ir5', 0), 'X_o0', -35), (('E_o7', 'E_ir7', 0), 'X_o1', -50), (('E_o3', 'E_ir3', 0), 'X_o7', -5), (('E_o1', 'E_ir1', 0), 'X_o6', -15), (('E_o4', 'E_ir4', 0), 'X_o3', -50), (('E_o5', 'E_ir5', 0), 'X_o5', -5), (('E_o2', 'E_ir2', 0), 'X_o7', -5), (('E_o5', 'E_ir5', 0), 'X_o1', -55), (('E_o6', 'E_ir6', 0), 'X_o2', -45), (('E_o7', 'E_ir7', 0), 'X_o3', -35), (('E_o2', 'E_ir2', 0), 'X_o7', -45)], "static": []},
    {"agents": [(('E_o6', 'E_ir6', 0), 'X_o3', -50), (('E_o2', 'E_ir2', 0), 'X_o7', -50), (('E_o5', 'E_ir5', 0), 'X_o2', -55), (('E_o6', 'E_ir6', 0), 'X_o0', -15), (('E_o1', 'E_ir1', 0), 'X_o4', -45), (('E_o7', 'E_ir7', 0), 'X_o3', -45), (('E_o0', 'E_ir0', 0), 'X_o6', -15), (('E_o0', 'E_ir0', 0), 'X_o0', -35), (('E_o4', 'E_ir4', 0), 'X_o4', -50), (('E_o7', 'E_ir7', 0), 'X_o0', -30), (('E_o6', 'E_ir6', 0), 'X_o1', -35), (('E_o7', 'E_ir7', 0), 'X_o2', -10)], "static": []},
]
