# Rigid Wingsail Control with Reinforcement Learning (work in progress)

Personal research project — Mouhamadou Moustapha Diop.

Goal: train RL agents (PPO and SAC) to set the angle of attack of a rigid
wingsail under simulated gusty wind, and compare them with two classical
baselines: a PID controller and a lookup-table controller derived from the
static polar. Agents are evaluated on wind regimes **excluded from training**
(out-of-distribution evaluation).

## Status

- [x] Project structure
- [x] Gust model (Ornstein-Uhlenbeck process + gust fronts), train/test regimes
- [x] Gymnasium environment (simplified aerodynamics, to be refined)
- [x] PID and lookup-table baselines
- [ ] Reward shaping finalized
- [ ] PPO and SAC training runs
- [ ] Out-of-distribution evaluation report (plots + tables)

## Structure

```
src/wingsail/wind.py        wind generator and regimes
src/wingsail/env.py         Gymnasium environment
src/wingsail/baselines.py   PID and lookup-table controllers
scripts/train_ppo.py        PPO training (stable-baselines3)
scripts/train_sac.py        SAC training (stable-baselines3)
scripts/evaluate.py         compare PPO / SAC / PID / lookup table on held-out winds
configs/default.yaml        physical and training parameters
```

## Install and run

```bash
pip install -r requirements.txt
python scripts/train_ppo.py
python scripts/train_sac.py
python scripts/evaluate.py
```
