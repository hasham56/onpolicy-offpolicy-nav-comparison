#!/usr/bin/env python3
"""
Post-training visual demo for the hazard-navigation policy.

Usage:
    python3 demo.py --ppo [--seed 42]
    python3 demo.py --sac [--seed 42]

Loads a trained model and runs one episode in Gazebo (fixed gas, oscillating
fire) so the policy can be watched live. --ppo loads from PPO_Training/seed_N/,
--sac loads from SAC_Training/seed_N/.
"""
import os
import sys
import argparse
import rospy
import rospkg
import warnings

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


def main():
    parser = argparse.ArgumentParser(
        description="Run a visual demo of the trained PPO or SAC policy."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ppo", action="store_true",
                       help="Demo the PPO policy (loads PPO_Training/seed_N/)")
    group.add_argument("--sac", action="store_true",
                       help="Demo the SAC policy (loads SAC_Training/seed_N/)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Model seed directory to load (default: 42)")
    args = parser.parse_args()

    algo      = "PPO" if args.ppo else "SAC"
    train_dir = "PPO_Training" if args.ppo else "SAC_Training"
    seed_dir  = os.path.join(script_dir, train_dir, f"seed_{args.seed}")
    model_path   = os.path.join(seed_dir, "model")
    vecnorm_path = os.path.join(seed_dir, "vecnormalize.pkl")

    for path in (model_path + ".zip", vecnorm_path):
        if not os.path.exists(path):
            print(f"ERROR: required file not found: {path}")
            sys.exit(1)

    rospy.init_node(f"hazard_{algo.lower()}_demo", anonymous=True)

    print("\n" + "=" * 60)
    print(f"  DEMO: {algo} policy  (seed {args.seed})")
    print(f"  Model  : {model_path}.zip")
    print(f"  VecNorm: {vecnorm_path}")
    print("=" * 60 + "\n")

    raw_env = DummyVecEnv([lambda: Monitor(
        HazardWorldEnv(randomise_gas=False, oscillate_fire=True)
    )])
    env = VecNormalize.load(vecnorm_path, raw_env)
    env.training    = False
    env.norm_reward = False

    Algo  = PPO if args.ppo else SAC
    model = Algo.load(model_path, env=env, device="cpu")

    obs       = env.reset()
    done      = False
    step      = 0
    total_rew = 0.0
    infos     = [{}]

    try:
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            done       = bool(dones[0])
            total_rew += float(rewards[0])
            step      += 1
    except (KeyboardInterrupt, SystemExit):
        print("\n[demo] Episode stopped early")
    finally:
        env.close()
        if not rospy.is_shutdown():
            rospy.signal_shutdown(f"{algo} demo complete")

    print("\n" + "=" * 60)
    print(f"  Steps : {step}")
    if infos and "episode" in infos[0]:
        ep = infos[0]["episode"]
        print(f"  Reward: {ep['r']:.2f}  |  Length: {ep['l']}")
    if infos and "outcome" in infos[0]:
        print(f"  Gas found : {infos[0]['gas_found']}/3")
        print(f"  Outcome   : {infos[0]['outcome']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
