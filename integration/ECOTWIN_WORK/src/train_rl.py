"""Train a parameter-shared PPO agent (NumPy) on EcoTwinEnv, evaluate it and save the results.

Run from the project root:  python src/train_rl.py            (full training)
                            python src/train_rl.py --iters 5  (quick smoke test)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.environment import MAX_GREEN, N_FEATURES, EcoTwinEnv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ecotwin_ppo.npz"
OUT = ROOT / "outputs" / "rl"
VAL_SEEDS = range(1000, 1006)    # model selection, 2025 weather
TEST_SEEDS = range(5000, 5030)   # final report only, 2026 weather
METRICS = ["reward", "mean_queue", "co2_kg", "wait_s_per_junction_visit", "throughput", "sensitive_conc"]


# -------------------------------------------------------------------- network
class MLP:
    """Two tanh hidden layers, manual backprop, Adam."""

    def __init__(self, n_in, hidden=64, out_scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, hidden, hidden, 1]
        self.p = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = out_scale if i == 2 else 1.0
            self.p += [rng.normal(0, scale / np.sqrt(a), (a, b)), np.zeros(b)]
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.t = 0

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.p
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return (h2 @ w3 + b3)[:, 0], (x, h1, h2)

    def step(self, cache, dout, lr, max_norm=0.5):
        x, h1, h2 = cache
        _, _, w2, _, w3, _ = self.p
        g = dout[:, None]
        gw3, gb3 = h2.T @ g, g.sum(0)
        d2 = (g @ w3.T) * (1 - h2**2)
        gw2, gb2 = h1.T @ d2, d2.sum(0)
        d1 = (d2 @ w2.T) * (1 - h1**2)
        grads = [x.T @ d1, d1.sum(0), gw2, gb2, gw3, gb3]
        norm = np.sqrt(sum((g**2).sum() for g in grads))
        clip = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for i, g in enumerate(grads):
            g = g * clip
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9**self.t)
            vh = self.v[i] / (1 - 0.999**self.t)
            self.p[i] = self.p[i] - lr * mh / (np.sqrt(vh) + 1e-8)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def save_model(actor, critic, path=MODEL_PATH, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"actor_{i}": p for i, p in enumerate(actor.p)}
    arrays |= {f"critic_{i}": p for i, p in enumerate(critic.p)}
    np.savez(path, meta=json.dumps(meta), **arrays)


def load_model(path=MODEL_PATH):
    data = np.load(path)
    actor, critic = MLP(N_FEATURES), MLP(N_FEATURES)
    actor.p = [data[f"actor_{i}"] for i in range(6)]
    critic.p = [data[f"critic_{i}"] for i in range(6)]
    return actor, critic


# -------------------------------------------------------------------- controllers
def ppo_policy(actor):
    return lambda env, obs: (actor.forward(obs)[0] > 0).astype(int)


def fixed_time(green_steps):
    return lambda env, obs: (env.since >= green_steps).astype(int)


def longest_queue(env, obs):
    """Adaptive rule: switch when the red approaches hold more vehicles than the green ones."""
    return (obs[:, 2:4].sum(1) > obs[:, 0:2].sum(1)).astype(int)


def evaluate(policy, seeds, split="val"):
    env = EcoTwinEnv(split=split)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        tot = dict.fromkeys(["reward", "queue", "co2", "wait", "served", "conc"], 0.0)
        done, steps = False, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy(env, obs))
            done, steps = term or trunc, steps + 1
            for key, val in zip(tot, [r, info["mean_queue"], info["co2_kg"], info["waiting_veh_s"],
                                      info["served"], info["sensitive_conc"]]):
                tot[key] += val
        rows.append([tot["reward"], tot["queue"] / steps, tot["co2"],
                     tot["wait"] / max(tot["served"], 1), tot["served"], tot["conc"] / steps])
    return dict(zip(METRICS, np.mean(rows, axis=0).round(3).tolist()))


# -------------------------------------------------------------------- PPO
def train(iters=150, n_envs=2, seed=42, lr=1e-3, gamma=0.95, lam=0.95, clip=0.2,
          entropy=0.01, epochs=3, minibatch=4096, eval_every=10, verbose=True):
    rng = np.random.default_rng(seed)
    actor = MLP(N_FEATURES, out_scale=0.01, seed=seed)
    critic = MLP(N_FEATURES, seed=seed + 1)
    envs = [EcoTwinEnv() for _ in range(n_envs)]
    steps, n = envs[0].episode_steps, envs[0].n
    history, best = [], -np.inf
    episode_seed = 10_000   # training seeds never overlap the validation or test seeds

    for it in range(1, iters + 1):
        obs = np.stack([env.reset(seed=episode_seed + k)[0] for k, env in enumerate(envs)])
        episode_seed += n_envs
        O = np.zeros((steps, n_envs, n, N_FEATURES), np.float32)
        A, LP, R, V = (np.zeros((steps, n_envs, n)) for _ in range(4))
        ep = np.zeros((n_envs, 3))
        for t in range(steps):
            flat = obs.reshape(-1, N_FEATURES)
            prob = sigmoid(actor.forward(flat)[0])
            act = (rng.random(prob.shape) < prob).astype(float)
            O[t], A[t] = obs, act.reshape(n_envs, n)
            LP[t] = np.log(np.where(act == 1, prob, 1 - prob) + 1e-8).reshape(n_envs, n)
            V[t] = critic.forward(flat)[0].reshape(n_envs, n)
            for k, env in enumerate(envs):
                obs[k], r, _, _, info = env.step(A[t, k])
                R[t, k] = info["local_rewards"]
                ep[k] += [r, info["mean_queue"] / steps, info["co2_kg"]]

        # Episodes end by time limit, so bootstrap from the last state
        next_v = critic.forward(obs.reshape(-1, N_FEATURES))[0].reshape(n_envs, n)
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(steps)):
            delta = R[t] + gamma * next_v - V[t]
            gae = delta + gamma * lam * gae
            adv[t], next_v = gae, V[t]
        ret = adv + V

        X, a, lp = O.reshape(-1, N_FEATURES), A.ravel(), LP.ravel()
        advf, retf = adv.ravel(), ret.ravel()
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        frac = 1 - 0.9 * (it - 1) / iters   # linear learning-rate decay
        for _ in range(epochs):
            order = rng.permutation(len(a))
            for s in range(0, len(a), minibatch):
                b = order[s:s + minibatch]
                z, cache = actor.forward(X[b])
                p = sigmoid(z)
                new_lp = np.log(np.where(a[b] == 1, p, 1 - p) + 1e-8)
                ratio = np.exp(new_lp - lp[b])
                unclipped = ratio * advf[b] <= np.clip(ratio, 1 - clip, 1 + clip) * advf[b]
                dz = -(unclipped * ratio * advf[b]) * (a[b] - p)   # policy loss gradient
                dz += entropy * z * p * (1 - p)                    # minus entropy gradient
                actor.step(cache, dz / len(b), lr * frac)
                value, cache = critic.forward(X[b])
                critic.step(cache, (value - retf[b]) / len(b), lr * frac)

        row = {"iteration": it, "env_steps": it * steps * n_envs, "train_reward": ep[:, 0].mean(),
               "train_queue": ep[:, 1].mean(), "train_co2_kg": ep[:, 2].mean(), "val_reward": ""}
        if it % eval_every == 0 or it == iters:
            row["val_reward"] = evaluate(ppo_policy(actor), VAL_SEEDS)["reward"]
            if row["val_reward"] > best:
                best = row["val_reward"]
                save_model(actor, critic, iteration=it, val_reward=best, seed=seed)
            if verbose:
                print(f"iter {it:4d} | train reward {row['train_reward']:8.1f} | "
                      f"val reward {row['val_reward']:8.1f} | best {best:8.1f}", flush=True)
        history.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0])
        w.writeheader()
        w.writerows(history)
    return history


# -------------------------------------------------------------------- reporting
def plot_training():
    with open(OUT / "training_log.csv") as f:
        h = list(csv.DictReader(f))
    x = np.array([int(r["iteration"]) for r in h])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, key, title in zip(axes, ["train_reward", "train_queue", "train_co2_kg"],
                              ["Episode reward", "Mean queue per junction (vehicles)", "CO2 per episode (kg)"]):
        y = np.array([float(r[key]) for r in h])
        k = min(10, len(y))
        ax.plot(x, y, alpha=0.3, color="#1d3557", label="per iteration")
        ax.plot(x[k - 1:], np.convolve(y, np.ones(k) / k, "valid"), color="#1d3557", lw=2,
                label=f"{k}-iteration average")
        ax.set_title(title)
        ax.set_xlabel("PPO iteration")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150)
    return fig


def final_report():
    """Compare PPO with baselines on held-out test seeds."""
    actor, _ = load_model()
    # The conventional controller gets its best green time, chosen on validation seeds
    g = max(range(2, MAX_GREEN + 1), key=lambda k: evaluate(fixed_time(k), VAL_SEEDS)["reward"])
    controllers = {f"Fixed-time ({g * 10}s green)": fixed_time(g),
                   "Longest-queue rule": longest_queue,
                   "PPO agent": ppo_policy(actor)}
    results = {name: evaluate(p, TEST_SEEDS, "test") for name, p in controllers.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "evaluation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", *METRICS])
        for name, m in results.items():
            w.writerow([name, *m.values()])

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, key, title in zip(axes, ["wait_s_per_junction_visit", "mean_queue", "co2_kg", "sensitive_conc"],
                              ["Wait per junction visit (s)", "Mean queue", "CO2 (kg/hour)",
                               "Concentration at sensitive zone"]):
        vals = [m[key] for m in results.values()]
        bars = ax.bar(["Fixed", "Longest\nqueue", "PPO"], vals, color=["#9aa0a6", "#e9a03b", "#2a9d8f"])
        ax.bar_label(bars, fmt="%.1f" if max(vals) > 10 else "%.2f")
        ax.set_title(title + " (lower is better)", fontsize=10)
        ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(OUT / "controller_comparison.png", dpi=150)

    env = EcoTwinEnv(split="test")
    obs, _ = env.reset(seed=0, options={"time": "2026-01-15 18:00"})
    policy = ppo_policy(actor)
    for _ in range(env.episode_steps):
        obs, *_ = env.step(policy(env, obs))
    fig2, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(env.conc, cmap="inferno")
    for r, c in (divmod(i, env.cols) for i in env.sensitive):
        ax.plot(c, r, "s", mfc="none", mec="cyan", ms=22, mew=2)
    ax.set_title("Dispersed CO2, 15 Jan 2026, 18:00-19:00 (PPO)\ncyan boxes: sensitive sites", fontsize=10)
    fig2.colorbar(im, ax=ax, label="relative excess CO2 (kg per cell)")
    fig2.tight_layout()
    fig2.savefig(OUT / "dispersion_map.png", dpi=150)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train(iters=args.iters, seed=args.seed)
    plot_training()
    for name, m in final_report().items():
        print(name, m)
