"""
HAMMER baseline (src/baseline/hammer.py).

* a car's action depends on other cars only through its message, and it does depend on the message
* the PPO losses reach the central agent; learning uses the messages the cars acted on (exact PPO ratio)
* previous actions, cars that have left, label-loss option
* training, evaluation (final model and snapshot) and resume identity on the single and the double intersection
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, REPO)
from src.baseline.common import GLOBAL_DIM, N_CTRL, N_SLOTS, STATE_DIM, build_learner  # noqa: E402
from src.baseline.hammer import ROW_DIM, HammerLearner, central_input  # noqa: E402
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

ALL_ON = np.ones(N_CTRL, bool)
VARIANTS = [{}, {"hammer_variant": "v2"}, {"master_arch": "attn", "master_canon": True},
            {"master_aux": 1.0, "aux_target": "both"}]


def _args(**kw):
    return {"hidden": "32,32", "msg_dim": 4, "own_obs": "egof", "batch_episodes": 1, "minibatch": 16, **kw}


def _state(rng):
    ctrl = rng.uniform(-0.8, 0.8, size=(N_CTRL, STATE_DIM)).astype(np.float32)
    slots = np.zeros((N_SLOTS, STATE_DIM + 1), np.float32)
    slots[:N_CTRL, :STATE_DIM] = ctrl
    return slots.reshape(-1), ctrl


def _play(learner, T=10, seed=0, done=True):
    """A synthetic episode acted by learner.act; car 0 leaves half way."""
    rng = np.random.default_rng(seed)
    learner.episode_reset()
    states = [_state(rng) for _ in range(T + 1)]
    active = np.ones((T + 1, N_CTRL), bool)
    active[T // 2:, 0] = False
    for (g, c), m in zip(states, active):
        c[~m] = 0
        g.reshape(N_SLOTS, -1)[:N_CTRL][~m] = 0
    acts = [learner.act(*states[t], active[t]) for t in range(T)]
    gs, ctrl = np.stack([s[0] for s in states]), np.stack([s[1] for s in states])
    return {"gs": gs[:-1], "ctrl": ctrl[:-1], "next_gs": gs[1:], "next_ctrl": ctrl[1:], "act": np.array(acts),
            "active": active[:-1], "next_active": active[1:], "team_r": rng.normal(size=T).astype(np.float32) * 100,
            "per_vehicle": np.zeros((T, N_CTRL), np.float32), "done": done, "truncated": not done}


def _logits(learner, gs, ctrl):
    learner.episode_reset()
    with torch.no_grad():
        return learner._act_logits(gs, ctrl, ALL_ON, None)


def test_message_changes_the_action():
    torch.manual_seed(0)
    learner = HammerLearner("hammer", _args(hammer_variant="v2"))
    gs, ctrl = _state(np.random.default_rng(0))
    acts = []
    for sign in (1.0, -1.0):        # a policy that reads the first message number, and two opposite messages
        learner.messages = lambda c, eps=None, s=sign: torch.full((len(c), N_CTRL, 4), s)
        torch.manual_seed(1)
        with torch.no_grad():
            for p in learner.actor.parameters():
                p.zero_()
            learner.actor[0].weight[0, STATE_DIM] = learner.actor[2].weight[0, 0] = learner.actor[4].weight[0, 0] = 1.0
        learner.episode_reset()
        acts.append(learner.greedy_act(gs, ctrl, ALL_ON))
    assert acts == [[1] * N_CTRL, [0] * N_CTRL]


@pytest.mark.parametrize("kw", VARIANTS[:3])
def test_other_cars_reach_a_car_only_through_its_message(kw):
    torch.manual_seed(0)
    learner = HammerLearner("hammer", _args(**kw))
    rng = np.random.default_rng(0)
    gs, ctrl = _state(rng)
    gs2, ctrl2 = gs.copy(), ctrl.copy()
    ctrl2[1] = rng.uniform(-0.8, 0.8, STATE_DIM)            # move car 1 only
    gs2.reshape(N_SLOTS, -1)[1, :STATE_DIM] = ctrl2[1]
    a, b = _logits(learner, gs, ctrl), _logits(learner, gs2, ctrl2)
    assert not torch.equal(a[0], b[0])                      # car 0 notices, through u_0
    learner.messages = lambda c, eps=None: torch.zeros(len(c), N_CTRL, learner.msg_dim)
    a, b = _logits(learner, gs, ctrl), _logits(learner, gs2, ctrl2)
    others = [i for i in range(N_CTRL) if i != 1]
    assert torch.equal(a[others], b[others]) and not torch.equal(a[1], b[1])


def test_each_car_gets_its_own_message_within_range():
    for v, lo in (("v3", 0.0), ("v2", -1.0)):
        torch.manual_seed(0)
        learner = HammerLearner("hammer", _args(hammer_variant=v))
        _logits(learner, *_state(np.random.default_rng(0)))
        u = learner.last_msg
        assert u.shape == (N_CTRL, 4) and (u >= lo).all() and (u <= 1).all()
        assert not np.allclose(u[0], u[1])


@pytest.mark.parametrize("kw", VARIANTS)
def test_learning_reaches_the_central_agent(kw):
    torch.manual_seed(0)
    learner = HammerLearner("hammer", _args(**kw))
    before = {k: [p.detach().clone() for p in getattr(learner, k).parameters()] for k in ("actor", "critic", "central")}
    stats = learner.observe(_play(learner))
    assert stats is not None and all(np.isfinite(v) for v in stats.values())
    for k, old in before.items():
        assert any(not torch.equal(p, q) for p, q in zip(old, getattr(learner, k).parameters())), k


def test_policy_and_value_losses_both_have_a_gradient_in_the_central_agent():
    torch.manual_seed(0)
    learner = HammerLearner("hammer", _args(batch_episodes=2))
    learner.observe(_play(learner))
    D = learner._samples(learner.buffer)
    xu, _ = learner._local_input(D, torch.arange(len(D["adv"])))
    for loss in (learner._logp_ent(xu, D["a"], None)[0].mean(), learner.critic(xu).mean()):
        g = torch.autograd.grad(loss, list(learner.central.parameters()), retain_graph=True)
        assert sum(float(x.abs().sum()) for x in g) > 0


@pytest.mark.parametrize("kw", VARIANTS[:3])
def test_update_replays_exactly_what_the_cars_acted_on(kw):
    torch.manual_seed(0)
    learner = HammerLearner("hammer", _args(batch_episodes=2, **kw))
    logits, plain = [], learner._act_logits
    learner._act_logits = lambda *x: logits.append(plain(*x)) or logits[-1]
    tr = _play(learner)
    learner.observe(tr)
    D = learner._samples(learner.buffer)
    with torch.no_grad():
        again = learner.actor(learner._local_input(D, torch.arange(len(D["adv"])))[0]).squeeze(-1)
    want = torch.cat([torch.stack(logits)[tr["active"][:, i], i] for i in range(N_CTRL)])
    assert len(again) == tr["active"].sum() and torch.allclose(again, want, atol=1e-5)


def test_previous_actions_in_the_central_input():
    learner = HammerLearner("hammer", _args(batch_episodes=2))
    tr = _play(learner)
    c, last = learner._episode_inputs(tr)
    prev = np.concatenate([c, last]).reshape(-1, N_SLOTS, ROW_DIM)[:, :, -1]
    assert (prev[0] == 0).all() and (prev[:, N_CTRL:] == 0).all()
    assert (prev[1:, 1] == 2 * tr["act"][:, 1] - 1).all()
    gone = np.concatenate([~tr["active"][:, 0], ~tr["next_active"][-1:, 0]])
    assert gone.any() and (prev[gone, 0] == 0).all()
    g = np.ones(GLOBAL_DIM, np.float32)
    assert central_input(g, np.zeros(N_CTRL)).shape == (1, N_SLOTS * ROW_DIM)


def test_state_dict_round_trip_and_transfer_refused(monkeypatch):
    from src.baseline.common import _build_transfer_learner
    a, b = (build_learner("hammer", _args()) for _ in range(2))
    b.load_state_dict(a.state_dict())
    s = _state(np.random.default_rng(0))
    assert torch.equal(_logits(a, *s), _logits(b, *s))
    pc = a.param_counts()
    assert pc["execution"] == pc["actor"] + pc["central"]
    with pytest.raises(SystemExit):
        _build_transfer_learner("hammer", _args(), a.state_dict())


def _train(out, layout, extra_env=None, flags=""):
    env = {**os.environ, **layout_env_vars(layout), "OMP_NUM_THREADS": "1", **(extra_env or {})}
    cmd = [sys.executable, os.path.join(REPO, "scripts/training/train_baseline.py"), "--out", out, "--seed", "3",
           "--episodes", "6", "--log-every", "0", "--method", "hammer", "--own-obs", "egof", "--hidden", "32,32",
           "--batch-episodes", "2", "--train-manifest", os.path.join(REPO, f"eval_manifests/{layout}/id_train.csv")]
    return subprocess.run(cmd + flags.split(), env=env, cwd=REPO, capture_output=True, text=True)


def _weights(path):
    sd = torch.load(path, weights_only=True)
    return {f"{m}/{k}": v for m, d in sd.items() for k, v in d.items()}


@pytest.mark.parametrize("flags", ["", "--master-canon --master-arch attn --master-aux 1.0 --aux-target both"])
def test_resume_is_bit_identical(tmp_path, flags):
    """The kill comes in the middle of a PPO batch (episode 3, batches of 2)."""
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    r = _train(a, "SC8RW", {"MAPS_SNAPSHOT_AT": "4"}, flags)        # snapshots must not change the run either
    assert r.returncode == 0, r.stderr[-2000:]
    assert _train(b, "SC8RW", {"MAPS_CKPT_EVERY": "3", "MAPS_CKPT_EXIT_AT": "3"}, flags).returncode == 75
    assert _train(b, "SC8RW", {"MAPS_CKPT_EVERY": "3"}, flags).returncode == 0
    assert os.path.exists(os.path.join(b, "resumed.json"))
    assert open(os.path.join(a, "episode_metrics.csv")).read() == open(os.path.join(b, "episode_metrics.csv")).read()
    wa, wb = _weights(os.path.join(a, "model.pt")), _weights(os.path.join(b, "model.pt"))
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.mark.parametrize("layout", ["SC10RW", "SC12RW", "DI8RW", "DI10RW", "DI12RW"])
def test_trains_and_evaluates(tmp_path, layout):
    run = str(tmp_path / "run")
    r = _train(run, layout, {"MAPS_SNAPSHOT_AT": "4"}, "--master-canon --msg-dim 8")
    assert r.returncode == 0, r.stderr[-2000:]
    env = {**os.environ, **layout_env_vars(layout), "OMP_NUM_THREADS": "1"}
    sha = []
    for src, out in ((run, "e1"), (run, "e2"), (os.path.join(run, "snap_4"), "e3")):
        out = str(tmp_path / out)
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/eval_job.py"), "--run", src, "--manifest",
                            os.path.join(REPO, f"eval_manifests/{layout}/eval_id.csv"), "--out", out, "--limit", "2"],
                           env=env, cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res = json.loads(r.stdout.strip().splitlines()[-1])
        assert res["n_episodes"] == 2
        sha.append(res["episodes_sha256"])
    assert sha[0] == sha[1]
