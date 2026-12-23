"""Train PPO on the wingsail environment (training wind regimes only)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import yaml
from stable_baselines3 import PPO
from wingsail.env import WingsailEnv

cfg = yaml.safe_load(open(pathlib.Path(__file__).resolve().parents[1]
                          / "configs" / "default.yaml"))
env = WingsailEnv(cfg=cfg, seed=cfg["seed"])
model = PPO("MlpPolicy", env, seed=cfg["seed"], verbose=1)
model.learn(total_timesteps=cfg["total_timesteps"])
model.save("runs/ppo_wingsail")
