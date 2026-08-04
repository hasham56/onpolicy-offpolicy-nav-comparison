#!/usr/bin/env python3
import argparse
import os
import sys
import time
import rospy
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.utils import set_random_seed
except ImportError:
    print("❌ stable-baselines3 not installed. Run: pip3 install stable-baselines3")
    sys.exit(1)

import torch.nn as nn

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

try:
    from hazard_env import HazardWorldEnv
except ImportError:
    print("❌ Cannot find hazard_env.py in the same directory.")
    sys.exit(1)


CHECKPOINT_FREQ = 5_000


class ProgressCallback(BaseCallback):
    """Prints a one-line progress bar to stdout every N steps."""

    PRINT_EVERY = 500

    def __init__(self, total_steps: int, checkpoint_freq: int, verbose=0):
        super().__init__(verbose)
        self.total_steps     = total_steps
        self.checkpoint_freq = checkpoint_freq
        self._t0             = None
        self._ep_rewards     = []
        self._ep_count       = 0

    def _on_training_start(self):
        self._t0             = time.time()
        self._steps_at_start = self.num_timesteps
        print("\n" + "=" * 70)
        print(f"  Training started — {self.total_steps:,} total steps")
        print(f"  Checkpoint every {self.checkpoint_freq:,} steps")
        print("=" * 70)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_count += 1

        if self.num_timesteps % self.PRINT_EVERY != 0:
            return True

        step          = self.num_timesteps
        elapsed       = time.time() - self._t0
        session_steps = step - self._steps_at_start
        sps           = session_steps / elapsed if elapsed > 0 else 0
        remaining     = (self.total_steps - step) / sps if sps > 0 else 0
        pct           = step / self.total_steps * 100
        til_save      = self.checkpoint_freq - (step % self.checkpoint_freq)

        bar_len = 30
        filled  = int(bar_len * step / self.total_steps)
        bar     = "#" * filled + "-" * (bar_len - filled)

        avg_rew = (sum(self._ep_rewards[-20:]) / len(self._ep_rewards[-20:])
                   if self._ep_rewards else float("nan"))

        eta_h, eta_rem = divmod(int(remaining), 3600)
        eta_m = eta_rem // 60

        print(
            f"[{bar}] {pct:5.1f}%  "
            f"step {step:>7,}/{self.total_steps:,}  "
            f"{sps:5.1f} sps  "
            f"ETA {eta_h}h{eta_m:02d}m  "
            f"next save in {til_save:,}  "
            f"ep {self._ep_count}  "
            f"avg_rew(20) {avg_rew:.1f}"
        )
        return True


class HourlySaveCallback(BaseCallback):
    """Saves model + VecNormalize stats once per hour of wall time."""

    def __init__(self, model_path: str, vecnorm_path: str, interval_s: int = 3600, verbose=0):
        super().__init__(verbose)
        self.model_path   = model_path
        self.vecnorm_path = vecnorm_path
        self.interval_s   = interval_s
        self._last_save   = None

    def _on_training_start(self):
        self._last_save = time.time()

    def _on_step(self) -> bool:
        now = time.time()
        if now - self._last_save >= self.interval_s:
            self.model.save(self.model_path + "_latest")
            if hasattr(self.training_env, 'save'):
                self.training_env.save(self.vecnorm_path + ".latest")
            self._last_save = now
            print(f"\n[HourlySave] Saved latest model at step {self.num_timesteps:,}\n")
        return True


class ProgressCSVCallback(BaseCallback):
    """Appends one row per episode to progress.csv."""

    def __init__(self, csv_path: str, verbose=0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self._ep_count = 0
        self._t0 = None

    def _on_training_start(self):
        self._t0 = time.time()
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w") as f:
                f.write("episode,timesteps,reward,wall_time_s\n")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_count += 1
                elapsed = time.time() - self._t0
                with open(self.csv_path, "a") as f:
                    f.write(f"{self._ep_count},{self.num_timesteps},"
                            f"{info['episode']['r']:.4f},{elapsed:.1f}\n")
        return True


def make_env(log_dir):
    return Monitor(HazardWorldEnv(), filename=os.path.join(log_dir, "monitor_ppo.csv"))


def main():
    parser = argparse.ArgumentParser(description="Train PPO on HazardWorldEnv")
    parser.add_argument("--seed",       type=int, required=True,
                        help="Random seed (required for reproducible runs)")
    parser.add_argument("--timesteps",  type=int, default=1_000_000,
                        help="Total training timesteps (default: 1000000)")
    args = parser.parse_args()

    SEED        = args.seed
    TOTAL_STEPS = args.timesteps

    rospy.init_node("hazard_ppo_trainer", anonymous=True)

    seed_dir       = os.path.join(script_dir, "PPO_Training", f"seed_{SEED}")
    checkpoint_dir = os.path.join(seed_dir, "checkpoints")
    tensorboard_dir = os.path.join(seed_dir, "tensorboard")
    os.makedirs(seed_dir,        exist_ok=True)
    os.makedirs(checkpoint_dir,  exist_ok=True)

    model_path   = os.path.join(seed_dir, "model")
    vecnorm_path = os.path.join(seed_dir, "vecnormalize.pkl")
    csv_path     = os.path.join(seed_dir, "progress.csv")
    # EVAL NOTE (for test_cases.py --PPO):
    #   env_raw = DummyVecEnv([lambda: HazardWorldEnv(randomise_gas=True,
    #                                                  oscillate_fire=False,
    #                                                  fire_danger_radius=0.3)])
    #   env = VecNormalize.load(vecnorm_path, env_raw)
    #   env.training    = False   # freeze running stats — never update at eval time
    #   env.norm_reward = False   # don't normalise rewards during evaluation
    #   model = PPO.load(model_path, env=env, device="cpu")

    print(f"--- PPO seed={SEED}  total_steps={TOTAL_STEPS:,} ---")
    print(f"    output dir: {seed_dir}")

    # Seed Python, numpy, torch globally
    set_random_seed(SEED)

    use_tb = True
    try:
        import tensorboard
    except ImportError:
        print("⚠️  tensorboard not installed — logging to stdout only.")
        use_tb = False

    # ------------------------------------------------------------------ #
    #  Build vectorised + normalised environment                           #
    # ------------------------------------------------------------------ #
    raw_env = DummyVecEnv([lambda: make_env(seed_dir)])

    vecnorm_candidates = [
        vecnorm_path,
        vecnorm_path + ".interrupted",
        vecnorm_path + ".latest",
    ]
    vecnorm_from = next((p for p in vecnorm_candidates if os.path.exists(p)), None)

    if vecnorm_from is not None:
        print(f"--- LOADING VecNormalize stats: {vecnorm_from} ---")
        try:
            env = VecNormalize.load(vecnorm_from, raw_env)
            expected = raw_env.observation_space.shape
            if env.obs_rms.mean.shape != expected:
                raise ValueError(
                    f"obs shape mismatch: pkl={env.obs_rms.mean.shape} env={expected}"
                )
            env.training    = True
            env.norm_reward = True
        except Exception as e:
            print(f"⚠️  VecNormalize load failed ({e}) — discarding stale stats.")
            os.rename(vecnorm_from, vecnorm_from + ".incompatible")
            env = VecNormalize(
                raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.98
            )
    else:
        print("--- CREATING new VecNormalize ---")
        env = VecNormalize(
            raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.98
        )

    # ------------------------------------------------------------------ #
    #  Callbacks                                                           #
    # ------------------------------------------------------------------ #
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=checkpoint_dir,
        name_prefix="hazard_ppo",
    )
    progress_callback = ProgressCallback(
        total_steps=TOTAL_STEPS,
        checkpoint_freq=CHECKPOINT_FREQ,
    )
    hourly_callback = HourlySaveCallback(
        model_path=model_path,
        vecnorm_path=vecnorm_path,
        interval_s=3600,
    )
    csv_callback = ProgressCSVCallback(csv_path=csv_path)

    # ------------------------------------------------------------------ #
    #  Load or create PPO model                                            #
    # ------------------------------------------------------------------ #
    candidate_paths = [
        model_path + ".zip",
        model_path + "_interrupted.zip",
        model_path + "_latest.zip",
    ]
    load_from = next((p for p in candidate_paths if os.path.exists(p)), None)
    model = None

    if load_from is not None:
        print(f"--- RESUMING FROM: {load_from} ---")
        try:
            model = PPO.load(
                load_from.replace(".zip", ""),
                env=env,
                device="cpu",
                tensorboard_log=tensorboard_dir if use_tb else None,
            )
        except Exception as e:
            print(f"⚠️  Could not load model ({e}). Starting fresh.")
            os.rename(load_from, load_from + ".incompatible")
            model = None

    if model is None:
        print("--- CREATING NEW MODEL ---")
        _policy_kwargs = dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.ReLU
        )
        model = PPO(
            policy="MlpPolicy",
            env=env,
            seed=SEED,
            verbose=1,
            learning_rate=3e-4,
            n_steps=4096,
            batch_size=256,
            n_epochs=10,
            gamma=0.98,
            ent_coef=0.015,
            clip_range=0.2,
            tensorboard_log=tensorboard_dir if use_tb else None,
            device="cpu",
            policy_kwargs=_policy_kwargs or None,
        )

    # ------------------------------------------------------------------ #
    #  Architecture self-report                                            #
    # ------------------------------------------------------------------ #
    print("\n--- Policy architecture ---")
    print(model.policy)
    n_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    print(f"    Trainable parameters: {n_params:,}")
    print(f"    Architecture tag: [256,256]/ReLU")
    print("--- End policy architecture ---\n")

    already_done = model.num_timesteps
    remaining    = max(0, TOTAL_STEPS - already_done)
    print(f"--- STARTING TRAINING on {model.device} ---")
    print(f"    target={TOTAL_STEPS:,}  already_done={already_done:,}  remaining={remaining:,}")

    if remaining == 0:
        print("--- Target already reached — saving and exiting ---")
        model.save(model_path)
        env.save(vecnorm_path)
        env.close()
        return

    try:
        model.learn(
            total_timesteps=remaining,
            callback=[checkpoint_callback, progress_callback, hourly_callback, csv_callback],
            log_interval=1,
            reset_num_timesteps=False,
        )
        model.save(model_path)
        env.save(vecnorm_path)
        print("--- SUCCESS: model and VecNormalize stats saved ---")

    except KeyboardInterrupt:
        print("\n--- STOPPED BY USER — saving checkpoint ---")
        model.save(model_path + "_interrupted")
        env.save(vecnorm_path + ".interrupted")
        print(f"--- Saved to {model_path}_interrupted ---")

    except Exception as e:
        print(f"--- CRITICAL ERROR: {e} ---")

    finally:
        env.close()
        if not rospy.is_shutdown():
            rospy.signal_shutdown("Training finished")


if __name__ == "__main__":
    main()
