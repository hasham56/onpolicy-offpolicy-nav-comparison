# On-Policy vs Off-Policy Deep RL for Multi-Objective Hazard-Response Navigation

A differential-drive robot uses a reinforcement-learning policy (PPO or SAC,
matched `[256,256]`/ReLU architecture) to locate three gas sources in a walled
Gazebo arena, avoid fire hazards, and return home within a 1500-step episode.

## Requirements

- Ubuntu 20.04 with ROS Noetic and Gazebo Classic 11
- Python 3.8+ with:

```bash
pip3 install stable-baselines3 gymnasium opencv-python
```

## Setup

Clone into a catkin workspace and build:

```bash
mkdir -p ~/catkin_ws/src && cd ~/catkin_ws/src
git clone <this-repository>
cd ~/catkin_ws
```

No manual `catkin_make` needed — the launch scripts below build the package,
generate the world, and source the workspace automatically.

## Demo (watch a trained policy)

Two terminals from the workspace root (`~/catkin_ws`):

```bash
# Terminal 1 — build + launch Gazebo with the fire oscillator
bash src/onpolicy_offpolicy_nav_comparison/demo.bash
```

```bash
# Terminal 2 — run a trained policy
python3 src/onpolicy_offpolicy_nav_comparison/scripts/demo.py --ppo             # PPO
python3 src/onpolicy_offpolicy_nav_comparison/scripts/demo.py --sac             # SAC
python3 src/onpolicy_offpolicy_nav_comparison/scripts/demo.py --ppo --seed 7    # other model seed (default 42)
```

## Training

```bash
# Terminal 1 — build + generate world + launch Gazebo (keep running)
bash src/onpolicy_offpolicy_nav_comparison/run.bash
```

```bash
# Terminal 2 — train one model per seed (42 / 123 / 7)
python3 src/onpolicy_offpolicy_nav_comparison/scripts/hazard_train_ppo.py --seed 42
python3 src/onpolicy_offpolicy_nav_comparison/scripts/hazard_train_sac.py --seed 42
```

Each run trains for 1,000,000 timesteps and auto-resumes from its latest
checkpoint if interrupted. Outputs go to `scripts/PPO_Training/seed_N/` and
`scripts/SAC_Training/seed_N/`. Pre-trained final models for all six
(algorithm, seed) combinations are already included.

## Evaluation

With Gazebo running (`run.bash`, Terminal 1):

```bash
python3 src/onpolicy_offpolicy_nav_comparison/scripts/test_cases.py --PPO --seed 42
python3 src/onpolicy_offpolicy_nav_comparison/scripts/test_cases.py --SAC --seed 42
# repeat for seeds 123 and 7
```

Each run evaluates one trained model over 20 fixed evaluation seeds (identical
gas layouts across all models) and writes per-episode results, including the
termination cause, to `scripts/eval_results/test_results_{PPO,SAC}_seed{N}.csv`.
The CSVs from the paper's evaluation are included there. Optional:
`--log-trajectories` additionally saves per-step trajectory data to
`scripts/trajectory_analysis/`.

## Project structure

```
scripts/
  hazard_env.py           # HazardWorldEnv (Gymnasium environment)
  hazard_train_ppo.py     # PPO trainer      (--seed N)
  hazard_train_sac.py     # SAC trainer      (--seed N)
  test_cases.py           # Evaluator        (--PPO/--SAC --seed N)
  demo.py                 # Visual demo      (--ppo/--sac [--seed N])
  generate_world.py       # Generates the world + spawn config
  fire_oscillator.py      # Moves the fire in a circle (demo only)
  PPO_Training/           # Trained PPO models + training logs (seeds 42/123/7)
  SAC_Training/           # Trained SAC models + training logs (seeds 42/123/7)
  eval_results/           # Evaluation CSVs
launch/main.launch        # Gazebo launch (world + robot)
urdf/                     # Robot model
worlds/                   # Generated world + spawn config
media/, msg/, sound/      # Textures, alert message type, alarm sound
run.bash                  # Training/evaluation entry point (Gazebo)
demo.bash                 # Demo entry point (Gazebo + fire oscillator)
```
