# Tabular Q-learning in a GridWorld

A from-scratch (NumPy only) implementation of an 8x8 GridWorld and a tabular
Q-learning agent that learns the route from the start cell to the goal cell
purely by interacting with the environment. The agent is never told the
route. The shortest path (found by BFS) is used only to *report* how
efficient the learned route is.

## Quick start

```bash
pip install -r requirements.txt     # numpy, matplotlib
python run_experiments.py           # full run, ~40 s, writes ./results
python run_experiments.py --quick   # 3 seeds, few seconds (smoke test)
```



 Files
`qlearning.py`
| `results/` | `results_table.md`, `results.csv`, `route.txt`, `config.json`, and 4 PNG plots |


## 1. The environment (`gridworld.py`)

```
S . . . # . . .        S = start (0,0)     G = goal (7,7)
. # # . # . # .        # = obstacle        . = free cell
. # . . . . # .
. # . # # . # .        Shortest possible route: 14 steps
. . . # . . . .
# # . # . # # .
. . . . . # . .
. # # # . . . G
```

* **State**: one integer per cell, `s = row * 8 + col`, giving 64 states
  (of which 21 are obstacles and 43 are reachable cells; obstacle cells are
  never visited).
* **Actions**: 0 = UP, 1 = DOWN, 2 = LEFT, 3 = RIGHT (4 actions).
* **Movement / boundary rules**: the move is deterministic. If it would leave
  the grid or enter an obstacle, the agent stays in place (a "bump"). The
  step still costs time and is still penalised.
* **Rewards**: `+10` on entering the goal, `-1` for every other step
  (including bumps). The step penalty is what makes shorter routes better:
  a 14-step route returns `13 * (-1) + 10 = -3`.
* **Terminal condition**: reaching the goal (`terminated`).
* **Maximum episode length**: 100 steps. Hitting this limit ends the episode
  as `truncated` (a time limit, *not* a real terminal state; see the update
  rule below).
* **Optional stochasticity**: `slip_prob` replaces the chosen action with a
  random one with that probability. It is 0 in the main experiment and 0.1 in
  the extra robustness experiment.

The API follows the Gym convention: `reset() -> state`,
`step(action) -> (next_state, reward, terminated, truncated)`.

## 2. The Q-table

`Q` is a NumPy array of shape `(64, 4)`: one action-value estimate
`Q(s, a)` for each state and each action, initialised to **0**.
`Q(s, a)` estimates the expected discounted return of taking action `a` in
state `s` and acting well afterwards.

## 3. The Q-learning update

After every transition `(s, a, r, s')`:

```
target   = r                          if s' is the goal (terminal)
target   = r + gamma * max_a' Q(s', a')   otherwise
Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))
```

* `target - Q(s,a)` is the temporal-difference (TD) error: how wrong the
  current estimate was.
* `alpha` controls how far we move toward the target.
* `gamma` discounts the future. `max_a'` makes it **off-policy**: it learns
  the value of the greedy policy even though the behaviour is exploratory.
* At a true terminal state there is no future, so we do not bootstrap. At a
  time-limit truncation the episode ended artificially, so we **do** bootstrap
  (treating truncation as terminal would teach the agent that cells visited
  late in an episode are worthless).

## 4. Epsilon-greedy action selection

With probability `epsilon` pick a uniformly random action (explore),
otherwise pick `argmax_a Q(s, a)` (exploit). Ties are broken at random during
training, so the all-zero initial table does not bias the agent toward one
action.

Schedule, applied once per episode `k`:

```
epsilon_k = max(eps_min, eps_start * eps_decay ** k)
          = max(0.05,    1.0       * 0.995   ** k)
```

* Start at **1.0**: with an empty table, pure exploration is the only sensible
  choice.
* Decay by **0.995** per episode: epsilon reaches the floor after about 600
  episodes, after which most of the 2000 episodes are used to refine values.
* Floor **0.05**: keeps a little exploration so estimates keep being corrected.

## 5. Training setup (baseline)

| Item | Value |

| Learning rate alpha | 0.1 |
| Discount gamma | 0.99 |
| Training episodes | 2000 |
| Max steps per episode | 100 |
| epsilon start / decay / min | 1.0 / 0.995 per episode / 0.05 |
| Q-table initial value | 0 |
| Training seeds | 0-9 (10 independent runs; seed s seeds the agent, s+1 the environment) |
| Evaluation seeds | 10000 + training seed |

## 6. Evaluation method

After training, the policy is evaluated with **pure greedy selection
(epsilon = 0)** for **100 episodes** per training run (ties go to the lowest
action index, so the policy is deterministic). Conditions are identical for
every experiment: same grid, same start, same 100-step limit, same evaluation
seeds, and the **standard reward scheme** even when training used a modified
reward, so returns are comparable across runs.

Metrics reported for every experiment (mean +- std over the 10 training seeds):

* **Success rate**: % of evaluation episodes that reach the goal.
* **Average episode return**: mean total reward over *all* evaluation
  episodes, including failures (a failed episode scores -100).
* **Average steps to goal**: mean steps over *successful* episodes only;
  the number of successful episodes is also reported.

Extra metrics: **route efficiency** (shortest path / average steps to goal)
and **runs at 100% success** (how many of the 10 training seeds learned a
perfect policy; this matters because one seed's evaluation is all-or-nothing
in a deterministic world).

A **random-action baseline** (bonus) is evaluated under exactly the same
conditions.

## 7. Experiments

1. Main experiment: baseline Q-learning vs the random baseline.
2. One-factor-at-a-time sweeps of alpha, gamma, the epsilon schedule, the
   number of training episodes and the reward design. They are run in two
   regimes: **converged** (2000 episodes, where everything succeeds) and
   **budget-limited** (150 episodes, where the settings can be told apart).
3. A stochastic-environment check (10% random slips).

Outputs:
 `results/results_table.md` (table),
  `results/learning_curve.png`,
`results/route.png` 
and 
`results/comparison.png` (agent vs random),
 `results/plots.png`.

## 8. Dependencies

Python 3.9+, `numpy`, `matplotlib`.
