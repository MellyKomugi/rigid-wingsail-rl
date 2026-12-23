"""Gusty wind generator: Ornstein-Uhlenbeck fluctuations plus gust fronts.

Train and test regimes are kept separate so that evaluation is
out-of-distribution: test regimes use mean speeds and gust intensities
never seen during training.
"""
import numpy as np

# (mean speed m/s, OU sigma, gust amplitude m/s, gust probability per step)
TRAIN_REGIMES = [
    (6.0, 0.8, 3.0, 0.005),
    (9.0, 1.2, 4.0, 0.010),
    (12.0, 1.5, 5.0, 0.015),
]
TEST_REGIMES = [
    (7.5, 1.0, 6.0, 0.020),   # stronger, more frequent gusts
    (14.0, 2.0, 7.0, 0.020),  # mean speed above anything seen in training
]


class WindGenerator:
    def __init__(self, regime, dt=0.5, theta=0.3, rng=None):
        self.mean, self.sigma, self.gust_amp, self.gust_p = regime
        self.dt = dt
        self.theta = theta            # OU mean-reversion rate
        self.rng = rng or np.random.default_rng()
        self.reset()

    def reset(self):
        self.speed = self.mean
        self.gust = 0.0
        return self.speed

    def step(self):
        # Ornstein-Uhlenbeck around the regime mean
        noise = self.rng.normal(0.0, self.sigma * np.sqrt(self.dt))
        self.speed += self.theta * (self.mean - self.speed) * self.dt + noise
        # Occasional gust front, decaying exponentially
        if self.rng.random() < self.gust_p:
            self.gust = self.gust_amp * self.rng.uniform(0.5, 1.0)
        self.gust *= 0.95
        return max(0.0, self.speed + self.gust)
