"""EcoTwin digital twin: a 10x10 grid of signalised junctions with a CO2 dispersal layer.

One step = 10 s. One junction sits in each 250 m map cell. Each junction has 4 approaches
(0=N, 1=S, 2=E, 3=W) and 2 phases (0 = North-South green, 1 = East-West green).
Action per junction: 0 keep, 1 switch. Wind comes from hourly Delhi weather data.
Traffic and emission constants are modelling assumptions, not field measurements.
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

try:
    from .reward_function import RewardWeights, compute_reward
    from .weather import load_weather, start_indices
except ImportError:  # run as a plain script from inside src/
    from reward_function import RewardWeights, compute_reward
    from weather import load_weather, start_indices

STEP_SECONDS = 10
CELL_METRES = 250
SATURATION = 5          # vehicles one approach can discharge per green step (0.5 veh/s)
SWITCH_CAPACITY = 3     # capacity in the step where the signal switches (~4 s lost)
MIN_GREEN, MAX_GREEN = 2, 12   # steps (20 s and 120 s)
WARMUP_STEPS = 30       # fills the road network before the episode is scored
IDLE_G = 6.0            # g CO2 per queued vehicle per step (0.6 g/s)
CROSS_G = 25.0          # g CO2 per vehicle crossing a junction
STOP_G = 10.0           # extra g CO2 when an arriving vehicle must stop at red
TURN_PROBS = (0.7, 0.15, 0.15)  # straight, left, right
# NEXT_APPROACH[a] = approach a vehicle from approach a joins next (straight, left, right)
NEXT_APPROACH = ((0, 3, 2), (1, 2, 3), (2, 0, 1), (3, 1, 0))
NEIGHBOUR = ((1, 0), (-1, 0), (0, -1), (0, 1))  # grid offset, indexed by the next approach
SENSITIVE_SITES = ((2, 2), (4, 5), (7, 7))      # schools / hospitals (assumed locations)
EXPOSURE_NORM = 2.0
BACKGROUND_FILE = Path(__file__).resolve().parents[1] / "models" / "background_no2_delhi.json"
N_FEATURES = 15


def demand_curve(hour):
    """Assumed commuter demand multiplier: morning and evening rush hours."""
    return (0.35 + 0.55 * np.exp(-0.5 * ((hour - 9.0) / 1.8) ** 2)
            + 0.65 * np.exp(-0.5 * ((hour - 18.5) / 2.0) ** 2))


class EcoTwinEnv(gym.Env):
    """Observation: (n_junctions, 15) local features. Action: MultiDiscrete keep/switch."""

    metadata = {"render_modes": []}

    def __init__(self, rows=10, cols=10, episode_steps=360, peak_rate=0.18,
                 weights=RewardWeights(), split="train"):
        super().__init__()
        self.rows, self.cols, self.n = rows, cols, rows * cols
        self.episode_steps, self.peak_rate, self.weights = episode_steps, peak_rate, weights
        self.split = split
        self.weather = load_weather()
        self.wind_table = self.weather[["east_ms", "south_ms"]].to_numpy()
        self.starts = start_indices(split)
        self.sensitive = [r * cols + c for r, c in SENSITIVE_SITES if r < rows and c < cols]
        self.sensitivity = np.ones(self.n)
        self.sensitivity[self.sensitive] = 2.0
        self.background = None
        if BACKGROUND_FILE.exists():
            self.background = np.array(json.loads(BACKGROUND_FILE.read_text())["no2_ug_m3"])

        # Road network lookup tables
        r, c = np.divmod(np.arange(self.n), cols)
        self.boundary = np.stack([r == 0, r == rows - 1, c == cols - 1, c == 0], axis=1)
        self.dest = np.full((self.n, 4, 3), -1)   # flat index into transit (junction*4 + approach)
        for a in range(4):
            for k, nxt in enumerate(NEXT_APPROACH[a]):
                rr, cc = r + NEIGHBOUR[nxt][0], c + NEIGHBOUR[nxt][1]
                inside = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
                self.dest[:, a, k] = np.where(inside, (rr * cols + cc) * 4 + nxt, -1)
        self.observation_space = spaces.Box(-5.0, 10.0, (self.n, N_FEATURES), np.float32)
        self.action_space = spaces.MultiDiscrete([2] * self.n)

    # ---------------------------------------------------------------- helpers
    def _set_weather(self):
        """Use the weather row for the current clock hour."""
        offset = int(self.t * STEP_SECONDS // 3600)
        idx = min(self.start_idx + offset, len(self.weather) - 1)
        self.wind_ms = self.wind_table[idx]
        self.wind = self.wind_ms * STEP_SECONDS / CELL_METRES   # cells per step (east, south)

    def _hour(self):
        return (self.start_hour + self.t * STEP_SECONDS / 3600) % 24

    def _disperse(self, source_kg):
        """Upwind advection + diffusion + decay on an open-boundary grid."""
        u, v = self.wind
        c = self.conc
        p = np.pad(c, 1)
        adv = c - (abs(u) + abs(v)) * c
        adv += abs(u) * (p[1:-1, :-2] if u > 0 else p[1:-1, 2:])
        adv += abs(v) * (p[:-2, 1:-1] if v > 0 else p[2:, 1:-1])
        q = np.pad(adv, 1)
        diff = 0.08 * (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] - 4 * adv)
        self.conc = (adv + diff) * 0.95 + source_kg.reshape(self.rows, self.cols)

    def _local_conc(self):
        p = np.pad(self.conc, 1, mode="edge")
        total = sum(p[i:i + self.rows, j:j + self.cols] for i in range(3) for j in range(3))
        return (total / 9).ravel()

    def _obs(self):
        hour = self._hour()
        ns = self.phase == 0
        green = np.where(ns[:, None], self.queues[:, :2], self.queues[:, 2:])
        red = np.where(ns[:, None], self.queues[:, 2:], self.queues[:, :2])
        in_green = np.where(ns[:, None], self.transit[:, :2], self.transit[:, 2:]).sum(1)
        in_red = np.where(ns[:, None], self.transit[:, 2:], self.transit[:, :2]).sum(1)
        obs = np.empty((self.n, N_FEATURES), np.float32)
        obs[:, 0:2], obs[:, 2:4] = green / 10, red / 10
        obs[:, 4], obs[:, 5] = in_green / 5, in_red / 5
        obs[:, 6], obs[:, 7] = self.since / MAX_GREEN, self.since >= MIN_GREEN
        obs[:, 8] = demand_curve(hour)
        obs[:, 9], obs[:, 10] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        obs[:, 11:13] = self.wind_ms / 5
        obs[:, 13] = self._local_conc() / EXPOSURE_NORM
        obs[:, 14] = self.sensitivity - 1
        return np.clip(obs, -5, 10)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        """options={"time": "2026-01-15 18:00"} replays that date; otherwise sampled from split."""
        super().reset(seed=seed)
        rng = self.np_random
        # A separate traffic generator gives every controller the same outside arrivals per seed
        self.traffic_rng = np.random.default_rng(int(rng.integers(2**32)))
        self.turn_rng = np.random.default_rng(int(rng.integers(2**32)))
        self.start_idx = int(rng.choice(self.starts))
        if options and "time" in options:
            when = pd.Timestamp(options["time"]).floor("h")
            match = np.flatnonzero((self.weather.time == when).to_numpy())
            if not len(match):
                raise ValueError(f"No weather data for {when}.")
            self.start_idx = int(match[0])
        self.start_time = self.weather.time.iloc[self.start_idx]
        self.start_hour = float(self.start_time.hour)
        self.axis_load = rng.uniform(0.6, 1.4, size=2)     # unequal NS / EW demand
        self.queues = np.zeros((self.n, 4))
        self.transit = np.zeros((self.n, 4))               # arrives at the next step
        self.phase = rng.integers(0, 2, self.n)
        self.since = rng.integers(MIN_GREEN, 5, self.n)
        self.conc = np.zeros((self.rows, self.cols))
        self.t = 0
        self._set_weather()
        for _ in range(WARMUP_STEPS):                      # fixed 30 s signals while filling
            self._advance((self.since >= 3).astype(int))
        self.t = 0
        return self._obs(), {"start_time": str(self.start_time)}

    def _advance(self, action):
        """Move the simulation forward 10 s."""
        self._set_weather()
        switched = ((action == 1) & (self.since >= MIN_GREEN)) | (self.since >= MAX_GREEN)
        self.phase = np.where(switched, 1 - self.phase, self.phase)
        self.since = np.where(switched, 1, self.since + 1)

        arrivals = self.transit.copy()
        lam = self.peak_rate * STEP_SECONDS * demand_curve(self._hour())
        outside = self.traffic_rng.poisson(lam * self.axis_load[[0, 0, 1, 1]], size=(self.n, 4))
        arrivals += outside * self.boundary

        ns = self.phase == 0
        green = np.stack([ns, ns, ~ns, ~ns], axis=1)
        stopped = (arrivals * ~green).sum(axis=1)
        self.queues += arrivals
        capacity = np.where(switched, SWITCH_CAPACITY, SATURATION)[:, None]
        served = np.minimum(self.queues, capacity * green)
        self.queues -= served

        split = self.turn_rng.multinomial(served.astype(int), TURN_PROBS)   # (n, 4, 3)
        inside = self.dest >= 0
        self.transit = np.bincount(self.dest[inside], weights=split[inside],
                                   minlength=self.n * 4).reshape(self.n, 4)

        co2_g = IDLE_G * self.queues.sum(1) + CROSS_G * served.sum(1) + STOP_G * stopped
        self._disperse(co2_g / 1000)
        return served, switched, co2_g

    def step(self, action):
        served, switched, co2_g = self._advance(np.asarray(action).astype(int))
        exposure = self._local_conc()
        local, parts = compute_reward(self.queues, co2_g, exposure, self.sensitivity,
                                      switched, self.weights)
        hour = self._hour()
        self.t += 1
        info = {
            "local_rewards": local,
            "reward_parts": parts,
            "mean_queue": float(self.queues.sum(1).mean()),
            "co2_kg": float(co2_g.sum() / 1000),
            "served": float(served.sum()),
            "waiting_veh_s": float(self.queues.sum() * STEP_SECONDS),
            "sensitive_conc": float(exposure[self.sensitive].mean()) if self.sensitive else 0.0,
            "wind_ms": self.wind_ms.copy(),
            "background_no2": None if self.background is None else float(self.background[int(hour)]),
        }
        return self._obs(), float(local.mean()), False, self.t >= self.episode_steps, info
