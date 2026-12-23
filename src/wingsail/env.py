"""Gymnasium environment: set the angle of attack of a rigid wingsail.

Simplified aerodynamics: piecewise-linear lift curve with stall.
TODO (Melly): refine the polar (Cl/Cd curves), reward weights, and the
observation of wind variation before the full training runs.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .wind import WindGenerator, TRAIN_REGIMES


def lift_coefficient(aoa_deg, stall_deg=15.0):
    """Piecewise-linear Cl: linear up to stall, then sharp drop."""
    a = abs(aoa_deg)
    if a <= stall_deg:
        cl = 0.11 * a                 # ~2*pi*alpha in degrees, simplified
    else:
        cl = max(0.0, 0.11 * stall_deg - 0.08 * (a - stall_deg))
    return np.sign(aoa_deg) * cl


class WingsailEnv(gym.Env):
    """Observation: [wind speed, d(wind)/dt, angle of attack].
    Action: change of angle of attack (continuous, bounded)."""

    def __init__(self, regimes=TRAIN_REGIMES, cfg=None, seed=None):
        cfg = cfg or {}
        self.dt = cfg.get("dt", 0.5)
        self.steps_max = cfg.get("episode_steps", 600)
        self.rho = cfg.get("air_density", 1.225)
        self.area = cfg.get("sail_area", 12.0)
        self.stall = cfg.get("stall_angle_deg", 15.0)
        self.aoa_max = cfg.get("max_aoa_deg", 30.0)
        self.rate_max = cfg.get("max_aoa_rate_deg", 5.0)
        self.w_thrust = cfg.get("w_thrust", 1.0)
        self.w_act = cfg.get("w_actuation", 0.05)
        self.w_stall = cfg.get("w_stall", 1.0)
        self.regimes = regimes
        self.rng = np.random.default_rng(seed)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        high = np.array([30.0, 10.0, self.aoa_max], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

    def _obs(self):
        return np.array([self.wind_speed, self.wind_delta, self.aoa],
                        dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        regime = self.regimes[self.rng.integers(len(self.regimes))]
        self.wind = WindGenerator(regime, dt=self.dt, rng=self.rng)
        self.wind_speed = self.wind.reset()
        self.wind_delta = 0.0
        self.aoa = 0.0
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        d_aoa = float(np.clip(action[0], -1, 1)) * self.rate_max
        self.aoa = float(np.clip(self.aoa + d_aoa, -self.aoa_max, self.aoa_max))

        new_speed = self.wind.step()
        self.wind_delta = (new_speed - self.wind_speed) / self.dt
        self.wind_speed = new_speed

        cl = lift_coefficient(self.aoa, self.stall)
        thrust = 0.5 * self.rho * self.area * self.wind_speed**2 * cl / 1000.0

        stalled = abs(self.aoa) > self.stall
        reward = (self.w_thrust * thrust
                  - self.w_act * abs(d_aoa)
                  - self.w_stall * float(stalled))

        self.t += 1
        terminated = False
        truncated = self.t >= self.steps_max
        return self._obs(), reward, terminated, truncated, {"thrust": thrust}
