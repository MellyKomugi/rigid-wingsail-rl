"""Classical baselines: PID controller and lookup-table controller."""
import numpy as np

from .env import lift_coefficient


class PIDController:
    """Tracks a target angle of attack just under stall."""

    def __init__(self, target_aoa=12.0, kp=0.5, ki=0.01, kd=0.1, rate_max=5.0):
        self.target = target_aoa
        self.kp, self.ki, self.kd = kp, ki, kd
        self.rate_max = rate_max
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def act(self, obs):
        _, _, aoa = obs
        error = self.target - aoa
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error
        u = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.array([np.clip(u / self.rate_max, -1, 1)], dtype=np.float32)


class LookupTableController:
    """Best static angle of attack per wind-speed bin (from the polar).
    With the simplified polar the optimum is just under stall for all
    speeds; the table structure is kept so a finer polar can change it."""

    def __init__(self, stall_deg=15.0, rate_max=5.0):
        speeds = np.arange(0, 31, 2)
        self.table = {s: self._best_aoa(stall_deg) for s in speeds}
        self.rate_max = rate_max

    @staticmethod
    def _best_aoa(stall_deg):
        grid = np.linspace(0, stall_deg, 50)
        return grid[np.argmax([lift_coefficient(a, stall_deg) for a in grid])]

    def reset(self):
        pass

    def act(self, obs):
        wind, _, aoa = obs
        key = min(self.table, key=lambda s: abs(s - wind))
        error = self.table[key] - aoa
        return np.array([np.clip(error / self.rate_max, -1, 1)],
                        dtype=np.float32)
