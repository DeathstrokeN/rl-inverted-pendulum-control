from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def moving_average(x, window=10):
    if len(x) < window: return np.array(x)
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")

def plot_training(rewards, lengths, losses, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8,4))
    plt.plot(rewards, alpha=0.35, label="episode reward")
    ma = moving_average(rewards, 10)
    plt.plot(range(len(ma)), ma, linewidth=2, label="moving average (10)")
    plt.xlabel("Episode"); plt.ylabel("Return"); plt.title("DQN training reward"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "training_rewards.png", dpi=180); plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(lengths)
    plt.xlabel("Episode"); plt.ylabel("Episode length"); plt.title("Episode duration during training"); plt.tight_layout()
    plt.savefig(out_dir / "training_lengths.png", dpi=180); plt.close()

def plot_episode(states, actions, title, prefix, out_dir):
    out_dir = Path(out_dir)
    states = np.asarray(states); t = np.arange(len(states))
    fig, axs = plt.subplots(3,1, figsize=(8,7), sharex=True)
    axs[0].plot(t, states[:,0], label="cart position"); axs[0].plot(t, states[:,2], label="pole angle [rad]"); axs[0].legend(); axs[0].grid(True)
    axs[1].plot(t, states[:,1], label="cart velocity"); axs[1].plot(t, states[:,3], label="pole angular velocity"); axs[1].legend(); axs[1].grid(True)
    axs[2].step(np.arange(len(actions)), actions, where="post"); axs[2].grid(True); axs[2].set_xlabel("Time step")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(out_dir / f"{prefix}_episode.png", dpi=180); plt.close()

def save_metrics(metrics, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
