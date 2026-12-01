"""A simulated clock for agent teams: each agent behaves as if it had a model server of its own, while the real servers
are shared (agent.py --sim-clock, CooperBench teams).

Each agent keeps a virtual time. A model call advances it by the time the call would take on a dedicated server
(latency(), from its token counts); a tool call by its real duration (tools don't share the model server). An action
(a tool call, or stopping) runs only when no teammate can still act earlier in virtual time: a conservative discrete-event
schedule. Model calls themselves change nothing shared, so they still run in parallel on the real servers; only the order
in which actions take effect follows the virtual clock, and with it what every agent sees. A team's interleaving, its
conflicts and its timings are then those of a team whose agents each had a server, whatever the real load.

An agent's state: 'model' (a call in flight, started at s: its next action is at s + d_min at the earliest), 'ready'
(next action at t), 'tool' (an action that started at virtual ts, real rs, still running: its next action is at
ts + the real time elapsed at the earliest), 'blocked' (waiting for a teammate to free a file, until a virtual
deadline), 'done'. Ties go to the agent listed first.
"""
import threading
import time

# Latency on a dedicated server: C0 + new prompt tokens / PREFILL + completion tokens / DECODE (seconds), fitted
# 2026-12-01 by analysis/fit_latency.py on 48,357 calls of the runs with a server per agent (ow01-ow05: single, L6, L7):
# gpt-oss-120b on 2 L40s, R^2 0.95, median error 0.08 s (median call 0.66 s).
C0, PREFILL, DECODE = 0.06, 8221.0, 142.9


class Latency:
    """Seconds a call would take on a dedicated server, from its prompt and completion tokens. The prompt's prefix is
    cached from the agent's previous call, so only what is new since then is prefilled."""

    def __init__(self, c0=C0, prefill=PREFILL, decode=DECODE):
        self.c0, self.prefill, self.decode = c0, prefill, decode
        self.last_prompt = {}

    def __call__(self, agent, prompt_tokens, completion_tokens):
        new = max(0, prompt_tokens - self.last_prompt.get(agent, 0))
        self.last_prompt[agent] = prompt_tokens
        return self.c0 + new / self.prefill + completion_tokens / self.decode

    def __repr__(self):
        return f"Latency(c0={self.c0}, prefill={self.prefill}, decode={self.decode})"


class VirtualClock:
    def __init__(self, agents, latency=None, poll=0.02):
        self.order = {a: i for i, a in enumerate(agents)}
        self.latency = latency or Latency()
        self.d_min = self.latency.c0
        self.poll = poll
        self.cv = threading.Condition()
        self.st = {a: {"status": "model", "s": 0.0, "t": 0.0, "ts": 0.0, "rs": 0.0, "v": 0.0,
                       "deadline": None, "pred": None, "timed_out": False} for a in agents}
        self.local = threading.local()

    # ---- whose thread is this -------------------------------------------------------------------------------------
    def bind(self, agent):
        self.local.agent = agent

    def agent(self):
        return getattr(self.local, "agent", None)

    def vnow(self, agent=None):
        """The virtual time of what this agent is doing now: the start of its current action (events and log entries
        are stamped with it), else its time so far; without an agent, the latest time any agent has reached."""
        a = agent or self.agent()
        with self.cv:
            if a is None:
                return max(max(s["ts"], s["v"]) for s in self.st.values())
            s = self.st[a]
            return s["ts"] if s["status"] in ("tool", "blocked") else max(s["v"], s["t"] if s["status"] == "ready" else 0.0)

    # ---- the schedule ---------------------------------------------------------------------------------------------
    def _lower_bound(self, s, real_now):
        """The earliest virtual time at which this agent could act next."""
        if s["status"] == "ready":
            return s["t"]
        if s["status"] == "model":
            return s["s"] + self.d_min
        if s["status"] == "tool":
            return s["ts"] + (real_now - s["rs"])
        if s["status"] == "blocked":
            return s["deadline"]
        return float("inf")  # done

    def _can_act(self, a, t):
        real_now = time.time()
        for b, s in self.st.items():
            if b == a or s["status"] == "done":
                continue
            lb = self._lower_bound(s, real_now)
            if lb < t or (lb == t and s["status"] == "ready" and self.order[b] < self.order[a]):
                return False
        return True

    def model_start(self, a):
        with self.cv:
            s = self.st[a]
            s["s"] = s["t"] if s["status"] == "ready" else s["v"]
            s["status"] = "model"
            self.cv.notify_all()

    def model_end(self, a, prompt_tokens, completion_tokens):
        """The call returned: the agent's next action is at its start plus the dedicated-server latency."""
        d = self.latency(a, prompt_tokens, completion_tokens)
        with self.cv:
            s = self.st[a]
            s["t"] = s["v"] = s["s"] + d
            s["status"] = "ready"
            self.cv.notify_all()
        return d

    def acquire(self, a):
        """Wait until it is this agent's turn to act; returns the action's virtual time."""
        with self.cv:
            s = self.st[a]
            if s["status"] == "model":       # an action without a model call (e.g. after an error): at the earliest
                s["t"] = s["s"] + self.d_min
            elif s["status"] != "ready":
                s["t"] = s["v"]
            s["status"] = "ready"
            while not self._can_act(a, s["t"]):
                self.cv.wait(self.poll)
            s["status"], s["ts"], s["rs"] = "tool", s["t"], time.time()
            self.cv.notify_all()
            return s["ts"]

    def release(self, a, check_waiters=True):
        """The action ended: the agent's time moves on by its real duration. Teammates waiting for a file this action
        freed wake at this time."""
        with self.cv:
            s = self.st[a]
            s["v"] = s["t"] = s["ts"] + (time.time() - s["rs"])
            s["status"] = "ready"
            end = s["v"]
            waiting = [(b, w["pred"]) for b, w in self.st.items() if w["status"] == "blocked"] if check_waiters else []
            self.cv.notify_all()
        # the waiters' conditions read the log, which takes the workspace lock: never while holding the clock's
        free = [b for b, pred in waiting if pred()]
        if free:
            with self.cv:
                for b in free:
                    w = self.st[b]
                    if w["status"] == "blocked":
                        w["status"], w["t"], w["timed_out"] = "ready", max(w["ts"], end), False
                self.cv.notify_all()
        return end

    def block(self, a, timeout, pred):
        """Inside an action: wait (in virtual time) until pred() is true, which teammates' actions are checked against
        as they end, or timeout virtual seconds pass. Returns (seconds waited, whether it timed out); the action then
        continues at the wake-up time."""
        with self.cv:
            s = self.st[a]
            start = s["ts"]
            s["status"], s["deadline"], s["pred"], s["timed_out"] = "blocked", start + timeout, pred, False
            self.cv.notify_all()
            while True:
                if s["status"] == "ready":       # a teammate's action freed it: go on at its end, in turn
                    if self._can_act(a, s["t"]):
                        break
                elif self._can_act(a, s["deadline"]):  # nobody can act before the deadline any more
                    s["status"], s["t"], s["timed_out"] = "ready", s["deadline"], True
                    break
                self.cv.wait(self.poll)
            s["status"], s["ts"], s["rs"], s["pred"] = "tool", s["t"], time.time(), None
            self.cv.notify_all()
            return s["ts"] - start, s["timed_out"]

    def done(self, a):
        with self.cv:
            self.st[a]["status"] = "done"
            self.cv.notify_all()
