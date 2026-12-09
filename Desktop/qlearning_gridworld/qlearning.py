"""Tabular Q-learning in an 8x8 GridWorld, in a single file.

The file has four clearly separated sections:

    SECTION 1  ENVIRONMENT   the GridWorld: states, actions, rewards, rules
    SECTION 2  Q-LEARNING    config, epsilon-greedy, training loop, evaluation
    SECTION 3  EXPERIMENTS   all experiments, result tables and plots
    SECTION 4  ENTRY POINT   command-line interface

Usage
    python qlearning.py            full run (about 1 min), writes ./results
    python qlearning.py --quick    smoke test with 3 seeds (a few seconds)

Dependencies: numpy, matplotlib.
"""

import argparse
import csv
import json
import os
import warnings
from collections import deque
from dataclasses import asdict, dataclass, replace

import matplotlib
matplotlib.use("Agg")                # draw to files, no screen needed
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# SECTION 1: ENVIRONMENT (GridWorld)
#   Start (0,0), goal (7,7), 21 obstacles, 8x8 grid, 4 actions.
# ============================================================================


UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# Default 8x8 map: start (0,0), goal (7,7), 21 obstacles, shortest route
# of 14 steps.  S = start, G = goal, # = obstacle, . = free.
DEFAULT_MAP = [
    "S...#...",
    ".##.#.#.",
    ".#....#.",
    ".#.##.#.",
    "...#....",
    "##.#.##.",
    ".....#..",
    ".###...G",
]


class GridWorld:
    def __init__(self, grid=None, goal_reward=10.0, step_penalty=-1.0,
                 bump_penalty=0.0, max_steps=100, slip_prob=0.0, seed=0):
        grid = grid or DEFAULT_MAP
        self.grid = [list(r) for r in grid]
        self.n_rows = len(self.grid)
        self.n_cols = len(self.grid[0])
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4
        self.goal_reward = goal_reward
        self.step_penalty = step_penalty
        self.bump_penalty = bump_penalty
        self.max_steps = max_steps
        self.slip_prob = slip_prob
        self.rng = np.random.default_rng(seed)

        self.obstacles = set()
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                ch = self.grid[r][c]
                if ch == "S":
                    self.start = (r, c)
                elif ch == "G":
                    self.goal = (r, c)
                elif ch == "#":
                    self.obstacles.add((r, c))
        self.pos = self.start
        self.t = 0

    # ---- state encoding -------------------------------------------------
    def to_state(self, pos):
        return pos[0] * self.n_cols + pos[1]

    def to_pos(self, s):
        return divmod(s, self.n_cols)

    # ---- gym-like API ---------------------------------------------------
    def reset(self):
        self.pos = self.start
        self.t = 0
        return self.to_state(self.pos)

    def step(self, action):
        """Return (next_state, reward, terminated, truncated)."""
        if self.slip_prob > 0 and self.rng.random() < self.slip_prob:
            action = int(self.rng.integers(self.n_actions))
        dr, dc = ACTION_DELTAS[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        bumped = (not (0 <= r < self.n_rows and 0 <= c < self.n_cols)
                  or (r, c) in self.obstacles)
        if not bumped:
            self.pos = (r, c)
        self.t += 1

        terminated = self.pos == self.goal
        if terminated:
            reward = self.goal_reward
        else:
            reward = self.step_penalty + (self.bump_penalty if bumped else 0.0)
        truncated = (not terminated) and self.t >= self.max_steps
        return self.to_state(self.pos), reward, terminated, truncated

    # ---- helpers --------------------------------------------------------
    def shortest_path_length(self):
        """BFS shortest number of moves from start to goal (ground truth,
        used ONLY for reporting, never given to the agent)."""
        seen = {self.start: 0}
        q = deque([self.start])
        while q:
            p = q.popleft()
            if p == self.goal:
                return seen[p]
            for dr, dc in ACTION_DELTAS.values():
                n = (p[0] + dr, p[1] + dc)
                if (0 <= n[0] < self.n_rows and 0 <= n[1] < self.n_cols
                        and n not in self.obstacles and n not in seen):
                    seen[n] = seen[p] + 1
                    q.append(n)
        return None

    def render(self, path=None):
        """ASCII picture; if `path` (list of (r,c)) is given, mark it with *."""
        on_path = set(path or [])
        lines = []
        for r in range(self.n_rows):
            row = []
            for c in range(self.n_cols):
                ch = self.grid[r][c]
                if ch == "." and (r, c) in on_path:
                    ch = "*"
                row.append(ch)
            lines.append(" ".join(row))
        return "\n".join(lines)


# ============================================================================
# SECTION 2: Q-LEARNING AGENT
#   Hyper-parameters, epsilon-greedy action choice, the Q-learning update,
#   greedy evaluation and the random-action baseline.
#   Knows nothing about plots or tables.
# ============================================================================


@dataclass
class Config:
    # --- learning hyper-parameters
    alpha: float = 0.1            # learning rate
    gamma: float = 0.99           # discount factor
    episodes: int = 2000          # number of training episodes
    max_steps: int = 100          # max steps per episode (time limit)
    # --- epsilon-greedy schedule (multiplicative decay once per episode)
    eps_start: float = 1.0
    eps_min: float = 0.05
    eps_decay: float = 0.995
    # --- environment / reward scheme used for TRAINING
    goal_reward: float = 10.0
    step_penalty: float = -1.0
    bump_penalty: float = 0.0
    slip_prob: float = 0.0

    def to_dict(self):
        return asdict(self)


def epsilon_at(cfg, episode):
    """epsilon_k = max(eps_min, eps_start * eps_decay**k)."""
    return max(cfg.eps_min, cfg.eps_start * cfg.eps_decay ** episode)


def make_env(cfg, seed):
    return GridWorld(goal_reward=cfg.goal_reward, step_penalty=cfg.step_penalty,
                     bump_penalty=cfg.bump_penalty, max_steps=cfg.max_steps,
                     slip_prob=cfg.slip_prob, seed=seed + 1)


def epsilon_greedy(Q, s, eps, rng):
    """With prob eps pick a random action, otherwise a greedy one.
    Ties among equal Q-values are broken uniformly at random so that the
    untrained (all-zero) table does not bias the agent toward action 0."""
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def train(cfg, seed):
    """Run Q-learning. Returns Q-table and per-episode training statistics."""
    rng = np.random.default_rng(seed)
    env = make_env(cfg, seed)
    Q = np.zeros((env.n_states, env.n_actions))          # Q(s,a) initialised to 0
    ep_return, ep_steps, ep_success, ep_eps = [], [], [], []

    for k in range(cfg.episodes):
        eps = epsilon_at(cfg, k)
        s = env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            a = epsilon_greedy(Q, s, eps, rng)
            s2, r, terminated, truncated = env.step(a)
            # Q-learning update. Bootstrap from max_a' Q(s',a') unless s' is a
            # true terminal state. A time-limit truncation is NOT terminal.
            target = r if terminated else r + cfg.gamma * Q[s2].max()
            Q[s, a] += cfg.alpha * (target - Q[s, a])
            s = s2
            total += r
            steps += 1
            done = terminated or truncated
        ep_return.append(total)
        ep_steps.append(steps)
        ep_success.append(float(terminated))
        ep_eps.append(eps)

    stats = dict(returns=np.array(ep_return), steps=np.array(ep_steps),
                 success=np.array(ep_success), eps=np.array(ep_eps))
    return Q, stats


def evaluate(policy_fn, n_episodes=100, seed=0, slip_prob=0.0, max_steps=100):
    """Evaluate a policy in the STANDARD environment (same rewards for every
    experiment, so returns are comparable across runs).

    policy_fn(state, rng) -> action.  Returns dict of metrics and the route
    of the first episode.
    """
    env = GridWorld(max_steps=max_steps, slip_prob=slip_prob, seed=seed)
    rng = np.random.default_rng(seed)
    returns, succ_steps, successes = [], [], 0
    first_route = None
    for ep in range(n_episodes):
        s = env.reset()
        route = [env.pos]
        total, done = 0.0, False
        while not done:
            a = policy_fn(s, rng)
            s, r, terminated, truncated = env.step(a)
            route.append(env.pos)
            total += r
            done = terminated or truncated
        returns.append(total)
        if terminated:
            successes += 1
            succ_steps.append(env.t)
        if ep == 0:
            first_route = route
    sp = env.shortest_path_length()
    return dict(
        success_rate=100.0 * successes / n_episodes,
        avg_return=float(np.mean(returns)),
        avg_steps_to_goal=float(np.mean(succ_steps)) if succ_steps else float("nan"),
        n_success=successes,
        n_episodes=n_episodes,
        shortest_path=sp,
        route=first_route,
    )


def greedy_policy(Q):
    """Pure greedy (epsilon = 0). Ties -> lowest action index (deterministic)."""
    return lambda s, rng: int(np.argmax(Q[s]))


def random_policy(n_actions=4):
    return lambda s, rng: int(rng.integers(n_actions))


# ============================================================================
# SECTION 3: EXPERIMENTS, TABLES AND PLOTS
#   Runs the main experiment, the random baseline, the one-factor-at-a-time
#   sweeps and the slippery-world check; writes ./results.
# ============================================================================


OUT = "results"
SEEDS = list(range(10))        # 10 independent training runs per configuration
EVAL_EPISODES = 100            # greedy evaluation episodes per run
EVAL_SEED_OFFSET = 10_000      # evaluation RNG is separate from training RNG

BLUE, ORANGE, GRAY, INK = "#2b6cb0", "#d9822b", "#8a8f98", "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK})


# --------------------------------------------------------------------------
def run_config(cfg, seeds, n_eval=EVAL_EPISODES):
    """Train once per seed, then evaluate greedily. Returns per-seed metrics."""
    rows, curves, Qs = [], [], []
    for sd in seeds:
        Q, stats = train(cfg, sd)
        m = evaluate(greedy_policy(Q), n_eval, seed=EVAL_SEED_OFFSET + sd,
                     slip_prob=cfg.slip_prob, max_steps=cfg.max_steps)
        rows.append(m)
        curves.append(stats)
        Qs.append(Q)
    return rows, curves, Qs


def run_random(seeds, n_eval=EVAL_EPISODES, slip_prob=0.0):
    return [evaluate(random_policy(), n_eval, seed=EVAL_SEED_OFFSET + sd,
                     slip_prob=slip_prob) for sd in seeds]


def summarise(name, rows, group):
    """Mean +- std over seeds of the three required metrics (+ extras)."""
    def ms(key):
        v = np.array([r[key] for r in rows], dtype=float)
        with warnings.catch_warnings():       # all-NaN (0 successes) -> NaN, no warning
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmean(v)), float(np.nanstd(v))
    sp = rows[0]["shortest_path"]
    steps = ms("avg_steps_to_goal")
    return dict(group=group, name=name,
                success_mean=ms("success_rate")[0], success_std=ms("success_rate")[1],
                return_mean=ms("avg_return")[0], return_std=ms("avg_return")[1],
                steps_mean=steps[0], steps_std=steps[1],
                n_success_mean=ms("n_success")[0],
                efficiency=sp / steps[0] if steps[0] == steps[0] else float("nan"),
                runs_ok=int(sum(r["success_rate"] == 100 for r in rows)))


def fmt(x, d=1):
    return "n/a" if x != x else f"{x:.{d}f}"


# --------------------------------------------------------------------------

def main(quick=False):
    os.makedirs(OUT, exist_ok=True)
    seeds = SEEDS[:3] if quick else SEEDS
    base = Config()
    if quick:
        base = replace(base, episodes=300, eps_decay=0.98)
    env = GridWorld()
    sp = env.shortest_path_length()
    assert sp is not None, "goal unreachable"
    print(f"Grid {env.n_rows}x{env.n_cols}, shortest path = {sp} steps")

    summary = []

    # ---- 1. main experiment + random baseline -----------------------------
    rows, curves, Qs = run_config(base, seeds)
    summary.append(summarise("Q-learning (baseline)", rows, "Main"))
    rnd = run_random(seeds)
    summary.append(summarise("Random actions", rnd, "Main"))

    # ---- 2. one-factor-at-a-time ablations --------------------------------
    def sweeps(tag):
        return {
            f"Learning rate alpha {tag}": [("alpha=0.01", dict(alpha=0.01)),
                                    ("alpha=0.1 (base)", {}),
                                    ("alpha=0.5", dict(alpha=0.5)),
                                    ("alpha=1.0", dict(alpha=1.0))],
            f"Discount gamma {tag}": [("gamma=0.5", dict(gamma=0.5)),
                               ("gamma=0.9", dict(gamma=0.9)),
                               ("gamma=0.99 (base)", {})],
            f"Epsilon schedule {tag}": [("const 0.1", dict(eps_start=0.1, eps_decay=1.0, eps_min=0.1)),
                                 ("decay 0.95", dict(eps_decay=0.95)),
                                 ("decay 0.995 (base)", {}),
                                 ("decay 0.9995", dict(eps_decay=0.9995))],
            f"Reward design {tag}": [("step -1, goal +10 (base)", {}),
                              ("no step penalty", dict(step_penalty=0.0)),
                              ("bump penalty -2", dict(bump_penalty=-2.0))],
        }
    ablations = {"Training episodes": [("50", dict(episodes=50)),
                                       ("100", dict(episodes=100)),
                                       ("200", dict(episodes=200)),
                                       ("300", dict(episodes=300)),
                                       ("500", dict(episodes=500)),
                                       ("2000 (base)", {})]}
    ablations.update(sweeps("@2000 ep"))
    ablations.update(sweeps("@200 ep"))
    if quick:
        ablations = {k: v[:2] for k, v in list(ablations.items())[:1]}
    for group, items in ablations.items():
        gbase = replace(base, episodes=200) if "@200 ep" in group else base
        for label, change in items:
            if not change and gbase is base:    # identical to baseline: reuse
                r = rows
            else:
                r, _, _ = run_config(replace(gbase, **change), seeds)
            summary.append(summarise(label, r, group))
            print(f"  {group:20s} {label:28s} success={summary[-1]['success_mean']:.0f}%")

    # ---- 3. stochastic ("slippery") environment ---------------------------
    slip_cfg = replace(base, slip_prob=0.1)
    s_rows, _, _ = run_config(slip_cfg, seeds)
    summary.append(summarise("Q-learning, slip 10%", s_rows, "Stochastic env"))
    summary.append(summarise("Random, slip 10%", run_random(seeds, slip_prob=0.1),
                             "Stochastic env"))

    # ---- write tables -------------------------------------------------------
    with open(f"{OUT}/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(f"{OUT}/results_table.md", "w") as f:
        f.write(f"Mean +- std over {len(seeds)} training seeds; each run evaluated on "
                f"{EVAL_EPISODES} greedy episodes. Shortest possible path = {sp} steps.\n\n")
        f.write("| Group | Configuration | Success rate (%) | Avg return | "
                "Avg steps to goal | Successful eps / 100 | Route efficiency | Runs at 100% success |\n"
                "|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            f.write(f"| {s['group']} | {s['name']} | {fmt(s['success_mean'])} +- {fmt(s['success_std'])} "
                    f"| {fmt(s['return_mean'])} +- {fmt(s['return_std'])} "
                    f"| {fmt(s['steps_mean'])} +- {fmt(s['steps_std'])} "
                    f"| {fmt(s['n_success_mean'], 1)} | {'n/a' if s['efficiency']!=s['efficiency'] else format(s['efficiency']*100,'.0f')+'%'} | {s['runs_ok']}/{len(seeds)} |\n")

    # ---- learned route (seed 0) --------------------------------------------
    Q0 = Qs[0]
    m0 = evaluate(greedy_policy(Q0), EVAL_EPISODES, seed=EVAL_SEED_OFFSET)
    route = m0["route"]
    print(f"Learned greedy route (seed 0): {len(route) - 1} steps (shortest possible: {sp})")
    with open(f"{OUT}/config.json", "w") as f:
        json.dump(base.to_dict() | dict(seeds=seeds, eval_episodes=EVAL_EPISODES), f, indent=2)

    # ---- plots --------------------------------------------------------------
    plot_learning_curve(curves, base)
    plot_route(env, Q0, route)
    plot_comparison(summary)
    plot_ablations(summary)
    print("Done. See ./results")


# --------------------------------------------------------------------------
def moving(x, w=50):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid")


def plot_learning_curve(curves, cfg):
    R = np.array([moving(c["returns"]) for c in curves])
    S = np.array([moving(c["success"]) for c in curves]) * 100
    x = np.arange(R.shape[1]) + 50
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, Y, lab in [(ax[0], R, "Training return per episode"),
                      (ax[1], S, "Training episodes reaching goal (%)")]:
        m, s = Y.mean(0), Y.std(0)
        a.fill_between(x, m - s, m + s, color=BLUE, alpha=0.18, lw=0)
        a.plot(x, m, color=BLUE, lw=2)
        a.set_xlabel("Episode"); a.set_title(lab, loc="left", fontsize=10)
    eps = curves[0]["eps"]
    ax[2].plot(eps, color=ORANGE, lw=2)
    ax[2].axhline(cfg.eps_min, color=GRAY, ls="--", lw=1)
    ax[2].text(len(eps) * 0.98, cfg.eps_min + 0.03, f"min = {cfg.eps_min}", ha="right", color=INK)
    ax[2].set_xlabel("Episode"); ax[2].set_title("Exploration rate epsilon", loc="left", fontsize=10)
    fig.suptitle("Learning curves (mean +- std over seeds, 50-episode moving average)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/learning_curve.png", dpi=160)
    plt.close(fig)


def plot_route(env, Q, route):
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    V = np.full((env.n_rows, env.n_cols), np.nan)
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            if (r, c) not in env.obstacles:
                V[r, c] = Q[env.to_state((r, c))].max()
    ax.imshow(V, cmap="Blues", vmin=np.nanmin(V) - 5, vmax=np.nanmax(V) + 1)
    for (r, c) in env.obstacles:
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#3a3f47"))
    ys, xs = zip(*route)
    ax.plot(xs, ys, color=ORANGE, lw=3.5, solid_capstyle="round", zorder=3)
    ax.scatter(*env.start[::-1], s=260, color="white", edgecolor=INK, zorder=4)
    ax.scatter(*env.goal[::-1], s=260, marker="*", color="#f2c230", edgecolor=INK, zorder=4)
    ax.text(env.start[1], env.start[0], "S", ha="center", va="center", zorder=5, weight="bold")
    ax.set_xticks(range(env.n_cols)); ax.set_yticks(range(env.n_rows))
    ax.set_xticks(np.arange(-.5, env.n_cols), minor=True)
    ax.set_yticks(np.arange(-.5, env.n_rows), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"Learned greedy route: {len(route) - 1} steps\n"
                 "shading = max_a Q(s,a); dark squares = obstacles", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/route.png", dpi=160)
    plt.close(fig)


def plot_comparison(summary):
    sel = {s["name"]: s for s in summary if s["group"] == "Main"}
    names = ["Random actions", "Q-learning (baseline)"]
    metrics = [("success", "Success rate (%)"), ("return", "Average return"),
               ("steps", "Avg steps to goal")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (k, lab) in zip(ax, metrics):
        vals = [sel[n][f"{k}_mean"] for n in names]
        errs = [0 if e != e else e for e in (sel[n][f"{k}_std"] for n in names)]
        vals = [0 if v != v else v for v in vals]
        bars = a.bar(["Random", "Q-learning"], vals, yerr=errs, width=0.55,
                     color=[GRAY, BLUE], capsize=4, error_kw=dict(ecolor=INK, lw=1))
        span = max(abs(x) + e for x, e in zip(vals, errs)) or 1
        for b, v, e, n in zip(bars, vals, errs, names):
            txt = "n/a (0 successes)" if sel[n][f"{k}_mean"] != sel[n][f"{k}_mean"] else f"{v:.1f}"
            y = v - e - 0.03 * span if v < 0 else v + e + 0.03 * span
            a.text(b.get_x() + b.get_width() / 2, y, txt, ha="center",
                   va="top" if v < 0 else "bottom", fontsize=9)
        a.set_title(lab, loc="left", fontsize=10)
        a.margins(y=0.15)
    fig.suptitle("Trained agent vs random-action baseline (identical evaluation setup)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/comparison.png", dpi=160)
    plt.close(fig)


def plot_ablations(summary):
    groups = [g for g in dict.fromkeys(s["group"] for s in summary)
              if g not in ("Main", "Stochastic env") and "@2000" not in g]
    fig, axes = plt.subplots(2, len(groups), figsize=(3.3 * len(groups), 6), squeeze=False)
    for j, g in enumerate(groups):
        items = [s for s in summary if s["group"] == g]
        labels = [s["name"].replace(" (base)", "*").replace("step -1, goal +10*", "base*")
                  for s in items]
        for i, (k, lab) in enumerate([("success", "Success rate (%)"), ("steps", "Avg steps to goal")]):
            a = axes[i][j]
            v = np.array([it[f"{k}_mean"] for it in items]); e = np.array([it[f"{k}_std"] for it in items])
            v = np.nan_to_num(v); e = np.nan_to_num(e)
            colors = [BLUE if "*" in l else GRAY for l in labels]
            a.bar(range(len(v)), v, yerr=e, color=colors, width=0.6, capsize=3,
                  error_kw=dict(ecolor=INK, lw=1))
            a.set_xticks(range(len(v))); a.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            if i == 0:
                a.set_title(g, loc="left", fontsize=10); a.set_ylim(0, 112)
            a.set_ylabel(lab if j == 0 else "")
    fig.suptitle("One-factor-at-a-time experiments (blue = baseline setting, *; mean +- std over seeds)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/plots.png", dpi=160)
    plt.close(fig)


# ============================================================================
# SECTION 4: ENTRY POINT
#   Runs when the file is executed directly (not when imported).
# ============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
