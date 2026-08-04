#!/usr/bin/env python3
"""
Evaluation test suite — 20 deterministic episodes for fair algorithm comparison.

Usage:
    python3 test_cases.py --PPO --seed 42
    python3 test_cases.py --SAC --seed 42

--seed selects WHICH TRAINED MODEL to load (PPO_Training/seed_42/ etc.).
It is unrelated to the 20 fixed evaluation seeds that define the test scenarios.

Results saved to test_results_PPO_seed42.csv / test_results_SAC_seed42.csv.
Both algorithms run on the same 20 gas layouts.
"""
import argparse
import os
import sys
import csv
import time
from collections import Counter

import numpy as np
import rospy
import rospkg
import warnings
import gymnasium as gym
from gymnasium.utils.seeding import np_random as gym_np_random

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

try:
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
except ImportError:
    print("stable-baselines3 not installed. Run: pip3 install stable-baselines3")
    sys.exit(1)

script_dir = os.path.join(rospkg.RosPack().get_path('onpolicy_offpolicy_nav_comparison'), 'scripts')
sys.path.insert(0, script_dir)

try:
    from hazard_env import HazardWorldEnv
except ImportError:
    print("Cannot find hazard_env.py in the same directory.")
    sys.exit(1)

# ------------------------------------------------------------------ #
#  Fixed seeds — identical for PPO and SAC (fair comparison)         #
# ------------------------------------------------------------------ #
SEEDS = [
     42,  137,  256,  391,  512,
    643,  754,  891,  923, 1047,
   1156, 1289, 1334, 1467, 1598,
   1623, 1754, 1891, 1923, 2048,
]
N_TESTS = len(SEEDS)

# ------------------------------------------------------------------ #
#  Model + env loaders                                                #
# ------------------------------------------------------------------ #

def load_ppo(model_seed, ppo_dir="PPO_Training"):
    seed_dir = os.path.join(script_dir, ppo_dir, f"seed_{model_seed}")
    model_path   = os.path.join(seed_dir, "model")
    vecnorm_path = os.path.join(seed_dir, "vecnormalize.pkl")
    for p in (model_path + ".zip", vecnorm_path):
        if not os.path.exists(p):
            print(f"ERROR: file not found: {p}")
            sys.exit(1)
    raw_env = DummyVecEnv([lambda: Monitor(
        HazardWorldEnv(randomise_gas=True, oscillate_fire=False, fire_danger_radius=0.3)
    )])
    env = VecNormalize.load(vecnorm_path, raw_env)
    env.training    = False
    env.norm_reward = False
    model = PPO.load(model_path, env=env, device="cpu")
    print(f"  PPO model : {model_path}.zip")
    return model, env


def load_sac(model_seed):
    seed_dir = os.path.join(script_dir, "SAC_Training", f"seed_{model_seed}")
    model_path   = os.path.join(seed_dir, "model")
    vecnorm_path = os.path.join(seed_dir, "vecnormalize.pkl")
    for p in (model_path + ".zip", vecnorm_path):
        if not os.path.exists(p):
            print(f"ERROR: file not found: {p}")
            sys.exit(1)
    raw_env = DummyVecEnv([lambda: Monitor(
        HazardWorldEnv(randomise_gas=True, oscillate_fire=False, fire_danger_radius=0.3)
    )])
    env = VecNormalize.load(vecnorm_path, raw_env)
    env.training    = False
    env.norm_reward = False   # SAC trained without reward normalisation
    model = SAC.load(model_path, env=env, device="cpu")
    print(f"  SAC model : {model_path}.zip")
    return model, env


# ------------------------------------------------------------------ #
#  Load-time seed flush                                                #
# ------------------------------------------------------------------ #

def flush_load_time_seed(env):
    """Consume the training seed SB3 plants in the VecEnv at model load.

    PPO.load/SAC.load -> _setup_model() -> set_random_seed(train_seed) ->
    env.seed(train_seed).  DummyVecEnv stores that seed and passes it into
    the NEXT reset(), where super().reset(seed=train_seed) would replace the
    per-episode pre-seeded generator — so episode 1's gas layout came from
    the TRAIN seed, not eval seed 42 (see trajectory_analysis/SUMMARY.md §8;
    verified bitwise on the instrumented run).  One throwaway reset consumes
    the stored seed (DummyVecEnv clears it afterwards); every subsequent
    pre-seed + reset then behaves exactly as documented in run_episode().
    """
    env.reset()


# ------------------------------------------------------------------ #
#  Single episode runner                                              #
# ------------------------------------------------------------------ #

def run_episode(model, env, seed, traj_ctx=None):
    """Run one episode seeded for deterministic gas placement.

    traj_ctx (optional, --log-trajectories): dict with keys algo, train_seed,
    raw_dir, timings.  Purely observational — reads the info dicts the env
    already returns; never touches the env's RNG or adds sim calls.
    """
    # Seed the inner env's np_random before reset so _randomise_gas_positions()
    # draws from a fixed generator.  super().reset(seed=None) inside
    # HazardWorldEnv.reset() leaves np_random unchanged when seed is None,
    # so this pre-set survives through the VecNormalize → DummyVecEnv chain.
    env.venv.envs[0].np_random, _ = gym_np_random(seed)
    obs   = env.reset()
    done  = False
    step  = 0
    infos = [{}]
    t0    = time.time()

    if traj_ctx is not None:
        # Statics must be read HERE: DummyVecEnv auto-resets after the terminal
        # step, which overwrites reset_infos with a throwaway layout.
        statics = dict(env.venv.reset_infos[0])
        traj = {k: [] for k in ("t", "sim_t", "wall_t", "x", "y", "yaw", "sources_found")}
        find_steps = [np.nan] * 3
        find_sim_t = [np.nan] * 3

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        done  = bool(dones[0])
        step += 1
        if traj_ctx is not None:
            i0 = infos[0]
            traj["t"].append(i0.get("step_idx", step))
            traj["sim_t"].append(i0.get("sim_time", np.nan))
            # env-side stamp: taken inside step(), before the terminal auto-reset
            traj["wall_t"].append(i0.get("wall_time", np.nan))
            traj["x"].append(i0.get("x", np.nan))
            traj["y"].append(i0.get("y", np.nan))
            traj["yaw"].append(i0.get("yaw", np.nan))
            traj["sources_found"].append(i0.get("sources_found", -1))
            for ev in i0.get("source_found", []):
                find_steps[ev["source_idx"]] = ev["step"]
                find_sim_t[ev["source_idx"]] = i0.get("sim_time", np.nan)

    elapsed = time.time() - t0

    ep_info           = infos[0].get("episode", {})
    raw_rew           = ep_info.get("r", 0.0)
    ep_steps          = int(ep_info.get("l", step))
    gas_found         = infos[0].get("gas_found", 0)
    outcome           = infos[0].get("outcome", "unknown")
    termination_cause = infos[0].get("termination_cause", "unknown")

    if gas_found == 3 and outcome == "success":
        explanation = "Mission complete (all gas + home)"
    elif gas_found == 3:
        explanation = "All gas found (timed out before home)"
    elif termination_cause == "fire":
        explanation = "Fire danger zone"
    elif termination_cause == "stuck":
        explanation = "Stuck at wall"
    elif termination_cause == "inverted":
        explanation = "Robot inverted"
    elif gas_found == 0:
        explanation = "No gas found, timed out"
    else:
        explanation = f"{gas_found}/3 gas found, timed out"

    if traj_ctx is not None:
        n = len(traj["t"])
        sim_t  = np.asarray(traj["sim_t"],  dtype=np.float64)
        wall_t = np.asarray(traj["wall_t"], dtype=np.float64)
        mean_sim_dt  = float(np.nanmean(np.diff(sim_t)))  if n > 1 else float("nan")
        mean_wall_dt = float(np.nanmean(np.diff(wall_t))) if n > 1 else float("nan")
        out_path = os.path.join(
            traj_ctx["raw_dir"],
            f"{traj_ctx['algo']}{traj_ctx.get('arch_tag', '')}"
            f"_train{traj_ctx['train_seed']}_eval{seed}.npz")
        np.savez_compressed(
            out_path,
            t             = np.asarray(traj["t"], dtype=np.int32),
            sim_t         = sim_t,
            wall_t        = wall_t,
            x             = np.asarray(traj["x"],   dtype=np.float64),
            y             = np.asarray(traj["y"],   dtype=np.float64),
            yaw           = np.asarray(traj["yaw"], dtype=np.float64),
            sources_found = np.asarray(traj["sources_found"], dtype=np.int32),
            find_steps    = np.asarray(find_steps, dtype=np.float64),
            find_sim_t    = np.asarray(find_sim_t, dtype=np.float64),
            gas_positions  = np.asarray(statics.get("gas_positions",  []), dtype=np.float64),
            fire_positions = np.asarray(statics.get("fire_positions", []), dtype=np.float64),
            home           = np.asarray(statics.get("home", (np.nan, np.nan)), dtype=np.float64),
            algo              = traj_ctx["algo"],
            train_seed        = traj_ctx["train_seed"],
            eval_seed         = seed,
            termination_cause = termination_cause,
            outcome           = outcome,
            total_steps       = ep_steps,
            sources_at_end    = gas_found,
            raw_reward        = float(raw_rew),
            mean_sim_dt       = mean_sim_dt,
            mean_wall_dt      = mean_wall_dt,
            wall_time_s       = elapsed,
        )
        traj_ctx["timings"].append((mean_sim_dt, mean_wall_dt, n))

    return {
        "raw_reward":        round(float(raw_rew), 2),
        "gas_found":         gas_found,
        "steps":             ep_steps,
        "outcome":           outcome,
        "termination_cause": termination_cause,
        "time_s":            round(elapsed, 1),
        "explanation":       explanation,
    }


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Run 20 deterministic test episodes for PPO or SAC."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--PPO", action="store_true", help="Evaluate PPO policy")
    group.add_argument("--SAC", action="store_true", help="Evaluate SAC policy")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Model seed — selects the seed_N model directory. "
             "Required for --PPO and --SAC."
    )
    parser.add_argument(
        "--ppo-dir", default="PPO_Training",
        help="PPO training folder (default: PPO_Training, the [256,256]/ReLU runs)."
    )
    parser.add_argument(
        "--log-trajectories", action="store_true",
        help="Save per-episode trajectory .npz files to trajectory_analysis/raw/. "
             "The results CSV then goes to trajectory_analysis/eval_csv/ so the "
             "published eval_results/ CSVs are never overwritten."
    )
    args = parser.parse_args()

    if (args.PPO or args.SAC) and args.seed is None:
        parser.error("--seed is required when using --PPO or --SAC")

    # Derive a tag from --ppo-dir so CSV filenames never collide.
    # "PPO_Training" (default) → "";  any custom dir contributes its suffix.
    _arch_tag = args.ppo_dir[len("PPO_Training"):] if args.ppo_dir != "PPO_Training" else ""

    algo = "PPO" if args.PPO else "SAC"
    rospy.init_node(f"hazard_{algo.lower()}_testcases", anonymous=True)

    seed_tag = f"_seed{args.seed}" if args.seed is not None else ""
    print("\n" + "=" * 65)
    print(f"  {algo} Evaluation — {N_TESTS} test cases"
          + (f"  (model seed={args.seed})" if args.seed is not None else ""))
    print("=" * 65)

    if args.PPO:
        model, env = load_ppo(args.seed, ppo_dir=args.ppo_dir)
    else:
        model, env = load_sac(args.seed)
    flush_load_time_seed(env)

    traj_ctx = None
    if args.log_trajectories:
        raw_dir = os.path.join(script_dir, "trajectory_analysis", "raw")
        os.makedirs(raw_dir, exist_ok=True)
        traj_ctx = {"algo": algo, "train_seed": args.seed,
                    "arch_tag": _arch_tag,  # keeps npz names collision-free like the CSVs
                    "raw_dir": raw_dir, "timings": []}
        print(f"  Trajectory logging ON → {raw_dir}")

    print(f"\n  {'Test':<6} {'Seed':<6} {'Reward':>8} {'Gas':>5} {'Steps':>6} "
          f"{'Outcome':<12} {'Time(s)':>7}")
    print("  " + "-" * 53)

    results = []
    try:
        for i, seed in enumerate(SEEDS):
            r = run_episode(model, env, seed, traj_ctx=traj_ctx)
            results.append(r)
            print(f"  {i+1:<6} {seed:<6} {r['raw_reward']:>+8.1f} "
                  f"{r['gas_found']:>3}/3 {r['steps']:>6} "
                  f"{r['outcome']:<12} {r['time_s']:>6.1f}s")
    except (KeyboardInterrupt, SystemExit):
        print("\n[test] Interrupted early.")
    finally:
        env.close()
        if not rospy.is_shutdown():
            rospy.signal_shutdown(f"{algo} test complete")

    if not results:
        return

    # ------------------------------------------------------------------ #
    #  Save CSV                                                           #
    # ------------------------------------------------------------------ #
    if args.log_trajectories:
        # Instrumented reruns must never overwrite the published CSVs.
        results_dir = os.path.join(script_dir, "trajectory_analysis", "eval_csv")
    else:
        results_dir = os.path.join(script_dir, "eval_results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"test_results_{algo}{_arch_tag}{seed_tag}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["test", "seed", "raw_reward", "gas_found",
                           "steps", "outcome", "termination_cause", "time_s", "explanation"]
        )
        writer.writeheader()
        for i, r in enumerate(results):
            writer.writerow({"test": i + 1, "seed": SEEDS[i], **r})

    # ------------------------------------------------------------------ #
    #  Summary table                                                      #
    # ------------------------------------------------------------------ #
    rewards   = [r["raw_reward"] for r in results]
    gas       = [r["gas_found"]  for r in results]
    steps     = [r["steps"]      for r in results]
    times     = [r["time_s"]     for r in results]
    successes = sum(1 for r in results if r["gas_found"] == 3)
    outcomes  = Counter(r["outcome"] for r in results)

    print("\n" + "=" * 65)
    print(f"  {algo} RESULTS  ({len(results)}/{N_TESTS} episodes completed)"
          + (f"  model seed={args.seed}" if args.seed is not None else ""))
    print("=" * 65)
    print(f"  *** {successes}/{len(results)} successes  |  "
          f"mean reward {np.mean(rewards):+.1f} ± {np.std(rewards):.1f} ***")
    print(f"  Success rate     : {successes}/{len(results)}  "
          f"({100 * successes / len(results):.0f}%)")
    print(f"  Avg reward       : {np.mean(rewards):+.1f}  ±  {np.std(rewards):.1f}")
    print(f"  Min / Max reward : {min(rewards):+.1f}  /  {max(rewards):+.1f}")
    print(f"  Avg gas found    : {np.mean(gas):.2f} / 3")
    print(f"  Avg steps        : {np.mean(steps):.0f}  (max {max(steps)})")
    print(f"  Avg time         : {np.mean(times):.1f}s")
    print(f"  Outcome breakdown:")
    for outcome, count in sorted(outcomes.items()):
        bar = "#" * count
        print(f"    {outcome:<12} {count:>3}  {bar}")
    print("=" * 65)
    if traj_ctx is not None and traj_ctx["timings"]:
        sim_dts  = [t[0] for t in traj_ctx["timings"] if not np.isnan(t[0])]
        wall_dts = [t[1] for t in traj_ctx["timings"] if not np.isnan(t[1])]
        print(f"  Control period   : {np.mean(sim_dts):.4f}s sim/step  |  "
              f"{np.mean(wall_dts):.4f}s wall/step  "
              f"(mean over {len(traj_ctx['timings'])} episodes)")
    print(f"\n  Results saved → {csv_path}\n")


if __name__ == "__main__":
    main()
