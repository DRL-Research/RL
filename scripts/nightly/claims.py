"""Lets a cluster task go on with unstarted runs of its own plan once its own runs are done, so one start in the queue does more work.

A claim on a run is a file <round>/_claims/<arm>__<seed>.<n>. The highest n holds the run. Files are made with a hard link, which the file server
grants to one caller only, so no file locks are needed (the cluster's home is NFS version 3). The holder touches its file every minute. A claim that
nobody touched for STALE seconds belongs to a dead task: the next one makes number n + 1 and resumes the run from its checkpoint.

A failed run gets a mark <arm>__<seed>.<n>.failed, and the controller's retry, whose own run it is, starts it again at once. A task whose own run is
unfinished but claimed by another waits at the end until that holder shows a sign of life (then it leaves the run to it) or counts as dead (then it
takes the run over), so a retry never ends without its runs.

Never taken as extra work: finished runs, runs with any failure mark, and runs whose folder exists without a claim (an older version of the code
started them). A file _claims/STOP, or MAPS_CLAIM=0, ends the extra work; a task's own runs always run.
"""
import os
import re
import socket
import threading
import time
import uuid

BEAT, STALE = 60, 900


def me():
    e = os.environ
    return f"{e['SLURM_ARRAY_JOB_ID']}_{e.get('SLURM_ARRAY_TASK_ID', '0')}" if "SLURM_ARRAY_JOB_ID" in e else None


class Claims:
    def __init__(self, out, who, beat=BEAT, stale=STALE, log=print):
        self.out, self.who, self.beat, self.stale, self.log = out, who, beat, stale, log
        self.dir = os.path.join(out, "_claims")
        os.makedirs(self.dir, exist_ok=True)
        self.held, self.lock = {}, threading.Lock()
        threading.Thread(target=self._beat, daemon=True).start()

    def run_dir(self, run):
        return os.path.join(self.out, run[0], f"seed_{run[1]}")

    def done(self, run):
        return os.path.exists(os.path.join(self.run_dir(run), "sr.json"))

    def _name(self, run, n):
        return os.path.join(self.dir, f"{run[0]}__{run[1]}.{n}")

    def last(self, run):
        """(number, holder, seconds since its last sign of life) of the highest claim, or None."""
        rx = re.compile(re.escape(f"{run[0]}__{run[1]}.") + r"(\d+)$")
        ns = [int(m.group(1)) for f in os.listdir(self.dir) if (m := rx.match(f))]
        if not ns:
            return None
        p = self._name(run, max(ns))
        return max(ns), open(p).read().split("\n")[0], self._now() - os.stat(p).st_mtime

    def failed(self, run, n=None):
        """Whether claim n (default: any claim) on the run ended in a failure."""
        if n is not None:
            return os.path.exists(self._name(run, f"{n}.failed"))
        return any(f.startswith(f"{run[0]}__{run[1]}.") and f.endswith(".failed") for f in os.listdir(self.dir))

    def _now(self):
        """The file server's clock, so clocks of different nodes do not matter."""
        p = os.path.join(self.dir, f".clock-{uuid.uuid4().hex}")
        open(p, "w").close()
        t = os.stat(p).st_mtime
        os.remove(p)
        return t

    def take(self, run, own):
        """True if this task now holds the run."""
        if self.done(run):
            return False
        c = self.last(run)
        if c is None:
            if not own and os.path.isdir(self.run_dir(run)):
                return False
            n = 1
        else:
            if not own and self.failed(run):
                return False
            if c[1] != self.who and c[2] < self.stale and not self.failed(run, c[0]):
                return False
            n = c[0] + 1
        tmp = os.path.join(self.dir, f".new-{uuid.uuid4().hex}")
        with open(tmp, "w") as f:
            f.write(f"{self.who}\n{socket.gethostname()} {time.strftime('%F %T')}\n")
        try:
            os.link(tmp, self._name(run, n))
        except OSError:
            pass       # over NFS a granted link can still report an error: the link count below decides
        won = os.stat(tmp).st_nlink == 2
        os.remove(tmp)
        if won and self.done(run):       # finished between the two checks
            return False
        if won:
            with self.lock:
                self.held[run] = n
        return won

    def release(self, run, ok):
        with self.lock:
            n = self.held.pop(run)
        if not ok:
            open(self._name(run, f"{n}.failed"), "a").close()

    def wait_for(self, run):
        """For an own run that another claim holds: True once this task has taken it over, False if it is done or its holder is alive."""
        first, end = self.last(run), time.monotonic() + self.stale + self.beat
        seen = os.stat(self._name(run, first[0])).st_mtime if first else None
        while not self.done(run):
            if self.take(run, True):
                return True
            c = self.last(run)
            if first is None or c[0] != first[0] or os.stat(self._name(run, c[0])).st_mtime != seen or time.monotonic() > end:
                return False
            time.sleep(min(self.beat / 4, 15))
        return False

    def _beat(self):
        while True:
            time.sleep(self.beat)
            with self.lock:
                held = dict(self.held)
            for run, n in held.items():
                try:
                    if os.path.exists(self._name(run, n + 1)):
                        self.log(f"claim on {run} was taken over: this task stops")
                        os._exit(75)       # SLURM ends the task's other processes with it
                    os.utime(self._name(run, n))
                except OSError as e:
                    self.log(f"claim on {run}: {e}")


def run_all(own, everything, claims, work, log=print):
    """Own runs first, then extra ones from the end of the plan (the tasks that start last own those). Returns {run: ok}."""
    own, res, lock = [tuple(r) for r in own], {}, threading.Lock()
    rest = [r for r in dict.fromkeys(tuple(x) for x in reversed(everything)) if r not in own]
    mine = [r for r in rest if (c := claims.last(r)) and c[1] == claims.who]     # after a requeue: what this task was doing
    waiting = []       # own runs that another claim holds
    todo = [(r, True) for r in own] + [(r, False) for r in mine] + [(r, False) for r in rest if r not in mine]

    def nxt():
        with lock:
            while todo:
                run, is_own = todo.pop(0)
                if not is_own and (os.environ.get("MAPS_CLAIM") == "0" or os.path.exists(os.path.join(claims.dir, "STOP"))):
                    continue
                if claims.take(run, is_own):
                    log(f"claimed {'own' if is_own else 'extra'} run {run[0]} {run[1]}")
                    return run
                if is_own and not claims.done(run):
                    waiting.append(run)
        while True:
            with lock:
                if not waiting:
                    return None
                run = waiting.pop(0)
            log(f"own run {run[0]} {run[1]} is claimed by {(claims.last(run) or ['', 'nobody'])[1]}: waiting for a sign of life")
            if claims.wait_for(run):
                log(f"claimed own run {run[0]} {run[1]} from a dead task")
                return run
            log(f"own run {run[0]} {run[1]}: {'done' if claims.done(run) else 'its holder is alive'}")

    def loop():
        while (run := nxt()) is not None:
            ok = False
            try:
                ok = work(run) == 0
            except Exception as e:
                log(f"{run}: {e!r}")
            finally:
                res[run] = ok
                claims.release(run, ok)

    ts = [threading.Thread(target=loop) for _ in own]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res
