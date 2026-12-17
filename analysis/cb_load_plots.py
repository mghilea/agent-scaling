"""Plots of the load experiment (user, 2026-12-17): features passed against cost, one panel per team size (2, 4, 6),
a line per task type (heavy, medium, separable) through its setups in order of cost, the setup shown by the marker.
Reads analysis/cb_load.json (python analysis/cb_ladder.py --load); writes PNGs to analysis/figures/.

    python analysis/cb_load_plots.py                     # x = tokens per task
    python analysis/cb_load_plots.py --x minutes         # x = minutes per task (dedicated-server scale)
    python analysis/cb_load_plots.py --setups single,single-seq,L0,L6fnxrel,L7
    python analysis/cb_load_plots.py --fig scaling       # minutes per task against team size, a panel per task type
    python analysis/cb_load_plots.py --fig breakdown     # where a task's time goes (cb_tool_time.json, cb_time_split.json)
    python analysis/cb_load_plots.py --fig conflicts     # conflicts and overwrites against team size (heavy, medium)

Needs matplotlib (not on the login node): run it in a job, e.g. with a venv in /scratch.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# dataviz default palette, light mode: categorical slots 1-3, text and axis inks
TYPES = [("heavy", "Heavy", "#257de0"), ("medium", "Medium", "#f47230"), ("sep", "Separable", "#00b894")]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
MARKERS = {"single": "o", "single-seq": "s", "L0": "^", "L6": "P", "L6srel": "X", "L6fnxrel": "D", "L7": "v"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # categorical slots, in order
XS = {"tokens": ("tokens_k", 1 / 1000, "Tokens per task (millions)"),
      "minutes": ("vwork_min", 1, "Minutes per task (dedicated-server scale)")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", choices=XS, default="tokens")
    ap.add_argument("--setups", default="single,single-seq,L0,L6fnxrel,L7")
    ap.add_argument("--fig", choices=["tradeoff", "scaling", "breakdown", "conflicts"], default="tradeoff")
    a = ap.parse_args()
    setups = a.setups.split(",")
    if a.fig == "scaling":
        return scaling(setups)
    if a.fig == "breakdown":
        return breakdown(setups)
    if a.fig == "conflicts":
        return conflicts(setups)
    key, scale, xlabel = XS[a.x]
    d = json.load(open(ROOT / "analysis" / "cb_load.json"))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharey=True, facecolor=SURFACE)
    for ax, n in zip(axes, ("2", "4", "6")):
        xmax = 0
        for t, _, color in TYPES:
            pts = []
            for s in setups:
                r = d.get(f"cpl{'' if n == '2' else n}_{t} {s}")
                if r and r.get(key) is not None:
                    pts.append((r[key] * scale, 100 * r["features"], s))
            pts.sort()
            xmax = max([xmax] + [p[0] for p in pts])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, solid_joinstyle="round",
                    solid_capstyle="round", zorder=2)
            for x, y, s in pts:
                ax.plot(x, y, marker=MARKERS.get(s, "o"), ms=9, color=color, mec=SURFACE, mew=1.6, zorder=3)
        ax.set_title(f"{n} agents ({n} features per task)", color=INK, fontsize=11, loc="left")
        ax.set_xlim(0, xmax * 1.08)
        ax.set_xlabel(xlabel)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Features passed (%)")
    axes[0].set_ylim(10, 65)

    type_handles = [Line2D([0], [0], color=c, lw=2, label=name) for _, name, c in TYPES]
    setup_handles = [Line2D([0], [0], marker=MARKERS.get(s, "o"), ls="none", ms=8, color=INK2, mec=SURFACE, label=s)
                     for s in setups]
    fig.legend(handles=type_handles + setup_handles, loc="lower center", ncol=len(type_handles) + len(setup_handles),
               frameon=False, fontsize=10, handlelength=1.8, columnspacing=1.6)
    what = "tokens" if a.x == "tokens" else "time"
    fig.text(0.01, 0.97, f"Features passed vs {what} per task, by team size", fontsize=13, color=INK, va="top")
    fig.text(0.01, 0.925, "CooperBench load experiment, gpt-oss-120b, 5 runs per point (30 tasks at 2 and 4 agents, 18 "
             "at 6). Each line joins one task type's setups in order of " + ("tokens." if a.x == "tokens" else "time."),
             fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    out = ROOT / "analysis" / "figures" / f"cb_load_features_vs_{a.x}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


def scaling(setups):
    """Minutes per task against team size (2, 4, 6 agents = features per task), a panel per task type, a line per setup
    (slots 1-5 of the default palette, validated: low contrast on white, hence the marker shapes and end labels)."""
    d = json.load(open(ROOT / "analysis" / "cb_load.json"))
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharey=True, facecolor=SURFACE)
    ymax = max(d[f"cpl{'' if n == 2 else n}_{t} {s}"]["vwork_min"] for t, _, _ in TYPES for s in setups for n in (2, 4, 6))
    for ax, (t, name, _) in zip(axes, TYPES):
        ends = []
        for s, color in zip(setups, SERIES):
            ys = [d[f"cpl{'' if n == 2 else n}_{t} {s}"]["vwork_min"] for n in (2, 4, 6)]
            ax.plot((2, 4, 6), ys, color=color, lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=2)
            for x, y in zip((2, 4, 6), ys):
                ax.plot(x, y, marker=MARKERS.get(s, "o"), ms=9, color=color, mec=SURFACE, mew=1.6, zorder=3)
            ends.append([ys[-1], s])
        ends.sort()  # end labels, nudged apart so they don't overlap
        gap = 0.055 * ymax
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, s in ends:
            ax.text(6.25, y, s, va="center", fontsize=9.5, color=INK)
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.set_xticks((2, 4, 6))
        ax.set_xticklabels(["2 agents", "4 agents", "6 agents"])
        ax.set_xlim(1.6, 7.4)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Minutes per task (dedicated-server scale)")
    axes[0].set_ylim(0, ymax * 1.08)
    fig.text(0.01, 0.97, "Time per task as features and agents are added", fontsize=13, color=INK, va="top")
    fig.text(0.01, 0.925, "CooperBench load experiment, gpt-oss-120b, 5 runs per point. Teams have one agent per "
             "feature; single and single-seq do the same tasks alone.", fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    out = ROOT / "analysis" / "figures" / "cb_load_minutes_by_size.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


def conflicts(setups):
    """Conflicts (edits to a file whose last edit was a teammate's) and overwrites (whole-file rewrites over a
    teammate's edit) per task against team size, heavy and medium (separable tasks have none: one codebase per agent).
    A line per team setup, colored as in --fig scaling (the color follows the setup)."""
    d = json.load(open(ROOT / "analysis" / "cb_load.json"))
    teams = [s for s in setups if not s.startswith("single")]
    color = dict(zip(setups, SERIES))
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharey="row", facecolor=SURFACE)
    rows = [("crossed", "Conflicts per task (edits interleaved with a teammate's in the same file)"),
            ("overwrites", "Overwrites per task (a whole file rewritten over a teammate's edit)")]
    for i, (key, ylabel) in enumerate(rows):
        ymax = max(d[f"cpl{'' if n == 2 else n}_{t} {s}"][key] for t in ("heavy", "medium") for s in teams
                   for n in (2, 4, 6))
        for j, (t, name, _) in enumerate(TYPES[:2]):
            ax = axes[i][j]
            ends = []
            for s in teams:
                ys = [d[f"cpl{'' if n == 2 else n}_{t} {s}"][key] for n in (2, 4, 6)]
                ax.plot((2, 4, 6), ys, color=color[s], lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=2)
                for x, y in zip((2, 4, 6), ys):
                    ax.plot(x, y, marker=MARKERS.get(s, "o"), ms=9, color=color[s], mec=SURFACE, mew=1.6, zorder=3)
                ends.append([ys[-1], s, ys[-1]])
            ends.sort()
            gap = 0.06 * ymax
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
            for y, s, v in ends:
                ax.text(6.25, y, f"{s}  {v:.1f}", va="center", fontsize=9.5, color=INK)
            ax.set_title(name, color=INK, fontsize=11, loc="left")
            ax.set_xticks((2, 4, 6))
            ax.set_xticklabels(["2 agents", "4 agents", "6 agents"])
            ax.set_xlim(1.6, 7.6)
            ax.set_ylim(0, ymax * 1.1)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        axes[i][0].set_ylabel(ylabel.split(" (")[0])
        axes[i][0].text(0.0, 1.13, ylabel, transform=axes[i][0].transAxes, fontsize=10, color=INK2)
    fig.text(0.01, 0.985, "Conflicts between teammates as the team grows", fontsize=13, color=INK, va="top")
    fig.text(0.01, 0.955, "CooperBench load experiment, gpt-oss-120b, 5 runs per point. Separable tasks have none (each "
             "agent has its own codebase). L7: the L6 log's agents taking turns.", fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=3.5)
    out = ROOT / "analysis" / "figures" / "cb_load_conflicts.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


def breakdown(setups):
    """Where a task's time goes: stacked bars per setup, a panel per team size (rows) and task type (columns). Teams
    working at once (L0, L6...): the agent that finished last (analysis/cb_tool_time.py); L7: every agent's turn; single
    agents: model calls and the rest (their traces don't time each command; analysis/cb_time_split.py)."""
    tt = json.load(open(ROOT / "analysis" / "cb_tool_time.json"))
    sp = json.load(open(ROOT / "analysis" / "cb_time_split.json"))
    parts = [("model", "Model calls", SERIES[0], None), ("tests", "Test runs", SERIES[1], None),
             ("other", "Other commands, edits, log tools", SERIES[2], None), ("wait", "Waiting for claims", SERIES[3], None),
             ("tools", "Commands and tools (not timed one by one)", "#9c9c9c", "////")]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "hatch.color": SURFACE, "hatch.linewidth": 1.0})
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5), sharey="row", facecolor=SURFACE)
    for i, n in enumerate(("2", "4", "6")):
        for j, (t, name, _) in enumerate(TYPES):
            ax = axes[i][j]
            cell = f"cpl{'' if n == '2' else n}_{t}"
            for x, s in enumerate(setups):
                if s.startswith("single"):
                    r = sp[f"{cell} {s}"]
                    vals = {"model": r["model_min"], "tools": r["tool_min"]}
                else:
                    r = tt[f"{cell} {s}"]
                    vals = {"model": r["crit_model_min"], "tests": r["crit_test_min"],
                            "other": r["crit_other_bash_min"] + r["crit_edit_wal_min"], "wait": r["crit_wait_min"]}
                bottom = 0.0
                for k, _, color, hatch in parts:
                    v = vals.get(k, 0.0)
                    if v > 0:
                        ax.bar(x, v, 0.68, bottom=bottom, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=1.2,
                               zorder=2)
                        bottom += v
            ax.set_xticks(range(len(setups)))
            ax.set_xticklabels(setups, fontsize=9)
            ax.set_title(f"{name}, {n} agents", color=INK, fontsize=11, loc="left")
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
        axes[i][0].set_ylabel("Minutes")
    handles = [matplotlib.patches.Patch(facecolor=c, hatch=h, edgecolor=SURFACE, label=lab) for _, lab, c, h in parts]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=len(parts), frameon=False,
               fontsize=10, handlelength=1.6, columnspacing=1.6)
    fig.text(0.01, 0.985, "Where a task's time goes", fontsize=13, color=INK, va="top")
    fig.text(0.01, 0.96, "The agent that finished last for teams working at once (L0, L6...); every agent's turn for L7; "
             "the one agent for single and single-seq. Model calls at dedicated-server latency, commands at their real "
             "duration.", fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = ROOT / "analysis" / "figures" / "cb_load_time_breakdown.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
