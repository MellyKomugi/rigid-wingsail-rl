import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from wingsail.env import WingsailEnv


def test_reset_and_step():
    env = WingsailEnv(seed=0)
    obs, _ = env.reset()
    assert obs.shape == (3,)
    obs, reward, term, trunc, info = env.step([0.5])
    assert obs.shape == (3,)
    assert "thrust" in info
