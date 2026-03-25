from __future__ import annotations
import math
import numpy as np

class CartPolePhysics:
    def __init__(self, M=1.0, m=0.1, l=0.5, g=9.81, force_mag=10.0, dt=0.02, x_limit=2.4, theta_limit_deg=25.0):
        self.M = M
        self.m = m
        self.l = l
        self.g = g
        self.force_mag = force_mag
        self.dt = dt
        self.x_limit = x_limit
        self.theta_limit = math.radians(theta_limit_deg)

    def dynamics(self, state, force):
        x, x_dot, theta, theta_dot = state
        M, m, l, g = self.M, self.m, self.l, self.g
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        total_mass = M + m
        denom = total_mass - m * cos_t * cos_t
        x_ddot = (force + m * sin_t * (l * theta_dot**2 + g * cos_t)) / denom
        theta_ddot = (-force * cos_t - m * l * theta_dot**2 * cos_t * sin_t - total_mass * g * sin_t) / (l * denom)
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot], dtype=np.float64)

    def step(self, state, action):
        force_map = {-1: -self.force_mag, 0: 0.0, 1: self.force_mag}
        force = force_map[int(action)]
        dt = self.dt
        f = lambda s: self.dynamics(s, force)
        k1 = f(state); k2 = f(state + 0.5 * dt * k1); k3 = f(state + 0.5 * dt * k2); k4 = f(state + dt * k3)
        ns = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        ns[2] = ((ns[2] + np.pi) % (2 * np.pi)) - np.pi
        return ns

class CartPoleEnv:
    def __init__(self, force_mag=10.0, dt=0.02):
        self.physics = CartPolePhysics(force_mag=force_mag, dt=dt)
        self.state = None
        self.action_values = np.array([-1, 0, 1], dtype=np.int64)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.state = np.array([
            rng.uniform(-0.15, 0.15),
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.18, 0.18),
            rng.uniform(-0.25, 0.25),
        ], dtype=np.float64)
        return self.state.copy()

    def reward(self, state, done):
        x, x_dot, theta, theta_dot = state
        cost = 4.5 * theta**2 + 0.35 * theta_dot**2 + 0.15 * x**2 + 0.05 * x_dot**2
        r = 1.6 - cost
        if done:
            r -= 25.0
        return float(r)

    def is_done(self, state):
        x, _, theta, _ = state
        return abs(x) > self.physics.x_limit or abs(theta) > self.physics.theta_limit

    def step(self, action_index):
        action = self.action_values[action_index]
        self.state = self.physics.step(self.state, int(action))
        done = self.is_done(self.state)
        reward = self.reward(self.state, done)
        return self.state.copy(), reward, done, {"action": int(action)}
