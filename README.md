# RL Control of an Inverted Pendulum

A complete Python project for **reinforcement learning control of an inverted pendulum on a cart** using **PyTorch**.

This repository combines:
- a nonlinear physical model of the cart-pole system
- a PyTorch DQN controller
- an LQR baseline around the upright equilibrium
- quantitative evaluation
- reproducible plots and metrics

## Repository structure

```bash
rl_inverted_pendulum_control/
├── README.md
├── requirements.txt
├── configs/default.json
├── scripts/
│   ├── train_dqn.py
│   ├── evaluate_agents.py
│   └── generate_results.py
├── src/pendulum_rl/
│   ├── envs/cartpole_env.py
│   ├── agents/dqn_agent.py
│   ├── control/lqr_controller.py
│   └── utils/plotting.py
└── results/
```

## Run

```bash
python scripts/train_dqn.py
python scripts/evaluate_agents.py
```

## Example bundled results

- RL success rate: **96%**
- RL mean return: **472.4**
- RL mean stabilization time: **0.84 s**
- LQR success rate: **100%**
- LQR mean return: **491.8**
