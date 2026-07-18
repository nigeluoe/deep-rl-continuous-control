# Deep Reinforcement Learning for Continuous Control: PPO vs SAC in MuJoCo

This repository is a compact study in deep reinforcement learning systems design, centered on a focused comparison between two influential continuous-control algorithms:

- **PPO**: an on-policy actor-critic method built around clipped policy updates
- **SAC**: an off-policy maximum-entropy method built around stochastic policies, twin Q-functions, and entropy-temperature adaptation

The project is implemented against **MuJoCo continuous-control benchmarks** and framed around a question that matters in real RL practice, not just in coursework:

> How do optimization stability, sample efficiency, and tuning sensitivity change when we move from an on-policy method to an off-policy method on the same control tasks?

Rather than treating PPO and SAC as black-box baselines, this repo exposes their core update logic, the surrounding training infrastructure, and the experimental workflow used to tune and compare them.

## Why This Project Is Interesting

This is not just a “run two agents and plot returns” repository.

The project sits at the intersection of:

- **algorithm implementation**, by filling in the critical mathematical update steps rather than only calling a library trainer;
- **experimental design**, by running hyperparameter sweeps and multi-seed comparisons instead of relying on a single lucky run;
- **RL systems engineering**, by dealing with normalization, replay, rollout collection, logging, checkpointing, and reproducibility details that often dominate whether an agent actually trains;
- **comparative analysis**, by looking at the practical tradeoffs between stability-oriented on-policy optimization and data-efficient off-policy learning.

For interviewers, the value here is less “I used PPO and SAC” and more “I understand what these algorithms are optimizing, why they fail, and how to structure an experiment that says something meaningful about them.”

## What The Repository Demonstrates

### 1. Algorithmic Understanding

Both agents are implemented in a way that surfaces the important moving parts instead of hiding them.

- In **PPO**, the code makes the policy ratio, clipping mechanism, GAE advantage estimation, and value-loss structure explicit.
- In **SAC**, the code exposes the Bellman target, stochastic actor objective, temperature adaptation, target-network updates, and replay-driven learning loop.

This makes the repo useful not only as a training artifact, but as a readable implementation reference.

### 2. Research-Style Experimental Workflow

The repo includes:

- hyperparameter sweep notebooks,
- final-run directories organized by environment and algorithm,
- saved learning-curve figures,
- rendering tools for trained policies,
- and a written report summarizing the experimental outcomes.

That means the project is presented as a **full RL experiment pipeline**, not just isolated scripts.

### 3. Nuanced Comparison Rather Than Simplistic Benchmarking

The interesting part of PPO vs SAC is not merely that one is on-policy and the other is off-policy. The real tradeoff is more nuanced:

- **PPO** tends to be optimization-stable and conceptually clean, but it pays for that stability with lower sample reuse.
- **SAC** can extract much more value from each transition via replay, but introduces additional interacting components: entropy tuning, target networks, replay distribution effects, and bootstrapping bias.
- The comparison therefore becomes one of **control over the update process** versus **efficiency of data usage**, which is much closer to the decisions practitioners actually face.

## Repository Structure

```text
.
├── agents/
│   ├── ppo.py
│   └── sac.py
├── notebooks/
│   ├── plot_results.ipynb
│   ├── plot_hyperparam_sweeps.ipynb
│   ├── render_policy.ipynb
│   ├── HalfCheetah-v4_learning_curves.pdf
│   ├── Hopper-v4_learning_curves.pdf
│   ├── ppo_hyperparam_sweep.pdf
│   ├── ppo_clip_coef_sweep.pdf
│   ├── ppo_num_minibatches_sweep.pdf
│   ├── ppo_heatmap.pdf
│   └── HalfCheetah-4_ppo.gif
├── output/
│   └── {env_id}/{algorithm}/final_run/seed{seed}/
├── requirements/
│   ├── requirements.txt
│   └── requirements-mujoco.txt
├── rrl_cw2.pdf
├── pyproject.toml
└── uv.lock
```

## Technical Highlights

### PPO Implementation

The PPO agent includes:

- generalized advantage estimation (GAE),
- clipped surrogate policy optimization,
- separate actor and critic networks,
- orthogonal initialization,
- rollout-based training with minibatch updates,
- reward and observation normalization wrappers,
- deterministic seeding and structured run output.

The implementation emphasizes the mechanisms that make PPO robust in practice: conservative policy improvement, smooth value learning, and stable optimization dynamics.

### SAC Implementation

The SAC agent includes:

- stochastic Gaussian policy learning,
- twin Q-networks,
- replay-buffer-based off-policy learning,
- automatic entropy-temperature adaptation,
- target-network soft updates,
- continuous-action MuJoCo training setup,
- run serialization for reproducibility and downstream analysis.

This is where the repo becomes especially compelling from an engineering standpoint: SAC is not difficult because the equation is long, but because many individually reasonable components must interact correctly for training to remain stable.

## Experimental Framing

The repo is set up to support a disciplined comparison rather than ad hoc cherry-picking.

Typical workflow:

1. Choose a MuJoCo environment.
2. Run a small grid search over two meaningful hyperparameters.
3. Inspect learning curves and sweep plots.
4. Select a final configuration.
5. Run multiple seeds for the chosen configuration.
6. Compare algorithms using both learning dynamics and final-return behaviour.

This matters because deep RL results are highly sensitive to:

- seed choice,
- optimizer settings,
- rollout horizon or replay update schedule,
- entropy/regularization settings,
- and environment-specific tuning.

The repository acknowledges that explicitly instead of pretending one run is enough.

## Results Artifacts

The repo includes ready-to-inspect artifacts such as:

- learning curve PDFs for `HalfCheetah-v4` and `Hopper-v4`,
- hyperparameter sweep plots,
- a trained-policy render GIF,
- and the accompanying PDF report.

These make the project legible to someone reviewing it quickly: they can see not just code, but evidence of experimentation and interpretation.

## Reproducibility and Engineering Discipline

Several design choices make this repo stronger as a public artifact:

- `pyproject.toml` and `uv.lock` support reproducible environments.
- CLI hyperparameters are surfaced through `tyro`, making runs easy to document and replay.
- Per-run outputs are saved with both timestamps and config snapshots.
- Final evaluation runs use stable directory layouts for multi-seed aggregation.
- Plotting notebooks are separated from training code, which keeps the experimentation workflow clearer.

These are small details, but they are exactly the kind of details that make a repo feel serious.

## Installation

**Python 3.10** is required (`>=3.10,<3.11`).

Using `uv`:

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements/requirements.txt
pip install -r requirements/requirements-mujoco.txt
```

## Running the Agents

### PPO

```bash
python agents/ppo.py --env-id HalfCheetah-v4 --seed 1 --total-timesteps 1000000
```

### SAC

```bash
python agents/sac.py --env-id Hopper-v4 --seed 1 --total-timesteps 1000000
```

All major hyperparameters are exposed as CLI flags. Use:

```bash
python agents/ppo.py --help
python agents/sac.py --help
```

Outputs are saved under:

```text
output/{env_id}/{algorithm}/{timestamp}_seed{seed}/
├── config.yaml
├── returns.npy
└── model.pt
```

For stable multi-seed comparisons, use `--final-run` to write to:

```text
output/{env_id}/{algorithm}/final_run/seed{seed}/
```

## Environments

The code supports multiple MuJoCo environments, including:

- `HalfCheetah-v4`
- `Hopper-v4`
- `Walker2d-v4`
- `Ant-v4`
- `Humanoid-v4`
- `Reacher-v4`
- and others exposed through the CLI

This keeps the repo extensible beyond the specific task emphasized in the report.

## Report and Notebooks

The top-level [rrl_cw2.pdf](rrl_cw2.pdf) provides the written analysis, while the notebooks support:

- plotting learning curves,
- comparing hyperparameter sweeps,
- and rendering trained agents.

If you are reviewing the project quickly, the most informative assets are usually:

- [agents/ppo.py](agents/ppo.py)
- [agents/sac.py](agents/sac.py)
- [notebooks/plot_hyperparam_sweeps.ipynb](notebooks/plot_hyperparam_sweeps.ipynb)
- [rrl_cw2.pdf](rrl_cw2.pdf)

## Limitations and Honest Framing

This repo is strongest when read as a careful, technically informed implementation-and-analysis project, not as a claim to novelty.

Some limitations are worth stating clearly:

- It is a focused comparison between two families of deep RL algorithms, not a broad benchmark suite.
- Performance remains environment- and hyperparameter-sensitive.
- The implementation is designed for clarity and experimental control rather than extreme throughput optimization.
- The codebase originates in coursework, but the engineering value comes from the way the algorithms were implemented, tuned, and analysed.

That honesty actually makes the project more credible in interview settings.

## If You’re Reviewing This Repo as a Hiring Signal

The strongest signals here are:

- comfort implementing RL losses from first principles,
- awareness of reproducibility and multi-seed evaluation,
- ability to connect algorithms to empirical behaviour,
- and care in structuring experiments rather than just producing a final score.

That combination is often a much better predictor of practical ML/RL ability than a flashy benchmark number on its own.
