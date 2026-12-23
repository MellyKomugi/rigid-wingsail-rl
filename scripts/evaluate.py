"""Evaluate PPO, SAC, PID and lookup table on held-out wind regimes.

The test regimes (wind.TEST_REGIMES) were never used during training:
this is the out-of-distribution comparison reported in the README.
Writes results/eval.csv with mean episode reward and mean thrust.
"""
import sys, pathlib, csv
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from wingsail.env import WingsailEnv
from wingsail.wind import TEST_REGIMES
from wingsail.baselines import PIDController, LookupTableController

N_EPISODES = 20


def run(controller, env):
    rewards, thrusts = [], []
    for _ in range(N_EPISODES):
        obs, _ = env.reset()
        controller.reset()
        total, thrust_sum, n = 0.0, 0.0, 0
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(controller.act(obs))
            total += r
            thrust_sum += info["thrust"]
            n += 1
            done = term or trunc
        rewards.append(total)
        thrusts.append(thrust_sum / n)
    return np.mean(rewards), np.std(rewards), np.mean(thrusts)


class SB3Wrapper:
    def __init__(self, path, cls):
        self.model = cls.load(path)

    def reset(self):
        pass

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


if __name__ == "__main__":
    env = WingsailEnv(regimes=TEST_REGIMES, seed=123)
    controllers = {
        "pid": PIDController(),
        "lookup": LookupTableController(),
    }
    try:
        from stable_baselines3 import PPO, SAC
        controllers["ppo"] = SB3Wrapper("runs/ppo_wingsail", PPO)
        controllers["sac"] = SB3Wrapper("runs/sac_wingsail", SAC)
    except (ImportError, FileNotFoundError):
        print("Trained models not found yet: evaluating baselines only.")

    pathlib.Path("results").mkdir(exist_ok=True)
    with open("results/eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "mean_reward", "std_reward", "mean_thrust_kN"])
        for name, c in controllers.items():
            m, s, t = run(c, env)
            w.writerow([name, f"{m:.2f}", f"{s:.2f}", f"{t:.3f}"])
            print(f"{name:8s} reward {m:8.2f} +/- {s:.2f}   thrust {t:.3f} kN")
