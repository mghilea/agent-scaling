"""Unit test of vclock.VirtualClock (the simulated clock of agent.py --sim-clock), no model, no repository.

    python3 scripts/test_vclock.py

Two agents whose real call speeds are the opposite of their virtual ones: A's model calls return fast in real time but
take 10 virtual seconds; B's take 1 s of real time but 2 virtual seconds. Checks:
1. actions happen in virtual-time order, not real-time order (B's first three actions come before A's first);
2. a wait for a resource another agent holds wakes at the virtual time that agent's releasing action ends;
3. a wait nobody ends times out at its virtual deadline even when the others are done (no deadlock);
4. an action started while another agent's long (real-time) action runs waits only as long as virtual time requires.
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import vclock  # noqa: E402


class Secs(vclock.Latency):
    """Completion tokens are the call's virtual seconds."""
    def __init__(self):
        super().__init__(c0=0.0, prefill=float("inf"), decode=1.0)

    def __call__(self, agent, prompt_tokens, completion_tokens):
        return float(completion_tokens)


def run(scripts):
    clock = vclock.VirtualClock(list(scripts), Secs(), poll=0.005)
    log, lock = [], threading.Lock()

    def agent(name, steps):
        clock.bind(name)
        for kind, *arg in steps:
            if kind == "model":       # virtual seconds, real seconds
                clock.model_start(name)
                time.sleep(arg[1])
                clock.model_end(name, 0, arg[0])
            elif kind == "act":       # an action of arg[0] real seconds
                t = clock.acquire(name)
                with lock:
                    log.append((name, round(t, 2), arg[1] if len(arg) > 1 else "act"))
                time.sleep(arg[0])
                clock.release(name)
            elif kind == "wait":      # wait for flag arg[0], at most arg[1] virtual seconds
                t = clock.acquire(name)
                waited, timed_out = clock.block(name, arg[1], pred=lambda f=arg[0]: flags.get(f, False))
                with lock:
                    log.append((name, round(t + waited, 2), f"woke {'timeout' if timed_out else 'free'} after {waited:.1f}"))
                clock.release(name)
            elif kind == "set":       # an action that sets a flag
                t = clock.acquire(name)
                flags[arg[0]] = True
                with lock:
                    log.append((name, round(t, 2), f"set {arg[0]}"))
                clock.release(name)
        t = clock.acquire(name)
        with lock:
            log.append((name, round(t, 2), "stop"))
        clock.release(name)
        clock.done(name)
    flags = {}
    threads = [threading.Thread(target=agent, args=(n, s)) for n, s in scripts.items()]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=30)
        assert not th.is_alive(), "deadlock"
    return log


# 1. virtual order, not real order
log = run({"A": [("model", 10, 0.01), ("act", 0, "A1")],
           "B": [("model", 2, 0.3), ("act", 0, "B1"), ("model", 2, 0.3), ("act", 0, "B2"), ("model", 2, 0.3), ("act", 0, "B3")]})
order = [x[2] for x in log if x[2] != "stop"]
print("1.", log)
assert order == ["B1", "B2", "B3", "A1"], order
assert [t for _, t, _ in log] == sorted(t for _, t, _ in log), "actions in virtual-time order"

# 2. a wait wakes when the holder's releasing action ends (B sets the flag at virtual 6)
log = run({"A": [("model", 1, 0.01), ("wait", "free", 100)],
           "B": [("model", 6, 0.2), ("set", "free")]})
print("2.", log)
woke = next(x for x in log if x[0] == "A" and x[2].startswith("woke"))
assert woke[2].startswith("woke free") and abs(woke[1] - 6) < 0.3, woke

# 3. a wait nobody ends times out at its deadline (B stops at 3; A waits from 1 for 20)
log = run({"A": [("model", 1, 0.01), ("wait", "never", 20)], "B": [("model", 3, 0.05)]})
print("3.", log)
woke = next(x for x in log if x[0] == "A" and x[2].startswith("woke"))
assert woke[2].startswith("woke timeout") and abs(woke[1] - 21) < 0.01, woke

# 4. B's action at virtual 2 starts while A's 1-real-second action (from virtual 1) runs: once 1 s of it has passed
t0 = time.time()
log = run({"A": [("model", 1, 0.01), ("act", 1.0, "A long")], "B": [("model", 2, 0.01), ("act", 0, "B1")]})
print("4.", log, f"{time.time() - t0:.1f}s real")
assert [x[2] for x in log][:2] == ["A long", "B1"]
print("vclock test passed")
