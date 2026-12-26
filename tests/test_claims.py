"""scripts/nightly/claims.py: every run once, dead tasks replaced, live and older ones left alone."""
import multiprocessing as mp
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "nightly"))
import claims as C  # noqa: E402

PLAN = [[("a", s), ("b", s)] for s in range(12)]
ALL = [r for sh in PLAN for r in sh]


def task(out, k, delay, stale=900, secs=0.05, who=None):
    time.sleep(delay)
    c = C.Claims(out, who or f"job_{k}", beat=0.2, stale=stale)

    def work(r):
        d = c.run_dir(r)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(out, "ran"), "a") as f:
            f.write(f"{r[0]} {r[1]} job_{k}\n")
        time.sleep(secs)
        open(os.path.join(d, "sr.json"), "w").close()
        return 0
    C.run_all(PLAN[k], ALL, c, work, lambda m: None)


def ran(out):
    return [tuple(x.split()) for x in open(os.path.join(out, "ran"))]


def start(*a, **k):
    p = mp.get_context("spawn").Process(target=task, args=a, kwargs=k)
    p.start()
    return p


def test_every_run_once(tmp_path):
    ps = [start(str(tmp_path), k, 0.0 if k < 6 else 0.5) for k in range(len(PLAN))]
    [p.join() for p in ps]
    r = [x[:2] for x in ran(tmp_path)]
    assert all(p.exitcode == 0 for p in ps) and len(r) == len(set(r)) == len(ALL)


def test_one_winner(tmp_path):
    """Many threads ask for the same run, new and stale: one gets it."""
    import concurrent.futures as cf
    cs = [C.Claims(str(tmp_path), f"t{i}", beat=99, stale=0) for i in range(16)]
    for _ in range(20):
        n = (cs[0].last(("a", 0)) or [0])[0]
        with cf.ThreadPoolExecutor(16) as ex:
            won = sum(ex.map(lambda c: c.take(("a", 0), False), cs))
        assert won >= 1 and cs[0].last(("a", 0))[0] == n + won     # each number has one holder
    fresh = [C.Claims(str(tmp_path), f"u{i}", beat=99, stale=900) for i in range(16)]
    with cf.ThreadPoolExecutor(16) as ex:
        assert sum(ex.map(lambda c: c.take(("b", 0), False), fresh)) == 1


def test_dead_task_is_replaced(tmp_path):
    p = start(str(tmp_path), 0, 0, secs=60)
    while not os.path.exists(tmp_path / "ran") or len(ran(tmp_path)) < 2:
        time.sleep(0.05)
    p.kill()
    p.join()
    q = start(str(tmp_path), 1, 0, stale=1.5)
    q.join()
    time.sleep(1.6)
    q = start(str(tmp_path), 2, 0, stale=1.5)
    q.join()
    assert all(os.path.exists(tmp_path / a / f"seed_{s}" / "sr.json") for a, s in ALL)


def test_live_failed_and_older_runs_are_left(tmp_path):
    a, b = C.Claims(str(tmp_path), "a", beat=99), C.Claims(str(tmp_path), "b", beat=99)
    assert a.take(("a", 0), True) and not b.take(("a", 0), False) and not b.take(("a", 0), True)
    a.release(("a", 0), False)
    assert not b.take(("a", 0), False) and b.take(("a", 0), True)          # a failed run goes to its own shard's next try only, and at once
    assert not a.take(("a", 0), True)                                      # that try is alive: the old mark no longer counts for own runs
    a.stale = 0
    assert not a.take(("a", 0), False)                                     # but extras stay away from it for good
    os.makedirs(a.run_dir(("a", 5)))
    assert not a.take(("a", 5), False) and a.take(("a", 5), True)          # started by older code
    os.makedirs(a.run_dir(("a", 6)))
    open(os.path.join(a.run_dir(("a", 6)), "sr.json"), "w").close()
    assert not a.take(("a", 6), True)


def test_requeued_task_takes_its_runs_back(tmp_path):
    a = C.Claims(str(tmp_path), "job_3", beat=99)
    assert a.take(("a", 3), True) and a.take(("b", 9), False)
    task(str(tmp_path), 3, 0)
    r = ran(tmp_path)
    assert ("a", "3", "job_3") in r[:3] and ("b", "9", "job_3") in r[:4]


def test_stop(tmp_path):
    os.makedirs(tmp_path / "_claims")
    (tmp_path / "_claims" / "STOP").touch()
    task(str(tmp_path), 4, 0)
    assert sorted(x[:2] for x in ran(tmp_path)) == [("a", "4"), ("b", "4")]


@pytest.mark.parametrize("env,want", [({}, None), ({"SLURM_ARRAY_JOB_ID": "7", "SLURM_ARRAY_TASK_ID": "2"}, "7_2")])
def test_me(monkeypatch, env, want):
    for k in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert C.me() == want


def test_retry_right_after_a_kill_waits_and_takes_over(tmp_path):
    p = start(str(tmp_path), 0, 0, secs=60, stale=4)
    while not os.path.exists(tmp_path / "ran") or len(ran(tmp_path)) < 2:
        time.sleep(0.05)
    p.kill()
    p.join()
    (tmp_path / "_claims" / "STOP").touch()
    t = time.time()
    task(str(tmp_path), 0, 0, stale=4, who="job2_0")                       # the controller's retry: a new job id, seconds later
    assert 2 < time.time() - t < 6 and all(os.path.exists(tmp_path / a / "seed_0" / "sr.json") for a in "ab")


def test_retry_leaves_a_live_holder(tmp_path):
    (tmp_path / "_claims").mkdir()
    (tmp_path / "_claims" / "STOP").touch()
    p = start(str(tmp_path), 0, 0, secs=6)
    while not os.path.exists(tmp_path / "ran") or len(ran(tmp_path)) < 2:
        time.sleep(0.05)
    t = time.time()
    task(str(tmp_path), 0, 0, who="job2_0")
    assert time.time() - t < 3
    p.join()
    assert len(ran(tmp_path)) == 2


def test_a_failure_is_not_repeated_by_the_same_task(tmp_path):
    (tmp_path / "_claims").mkdir()
    (tmp_path / "_claims" / "STOP").touch()
    n = []
    for who in ("job_0", "job2_0"):                                        # the first try fails, the retry comes at once
        c = C.Claims(str(tmp_path), who, beat=99)
        assert C.run_all(PLAN[0], ALL, c, lambda r: n.append(r) or 1, lambda m: None) == {r: False for r in PLAN[0]}
    assert len(n) == 4


def test_no_round_is_switched_on_by_accident(tmp_path, monkeypatch):
    import ss_confirm as S
    monkeypatch.setattr(S, "__file__", str(tmp_path / "ss_confirm.py"))
    assert S.speedups("MC12") == set()
    (tmp_path / "cluster-speedups.txt").write_text("# MC12 fast\nMC12 fast claims  # note\nHMT fast\n\n")
    assert S.speedups("MC12") == {"fast", "claims"} and S.speedups("HMT") == {"fast"} and S.speedups("MC1") == S.speedups("#") == set()
