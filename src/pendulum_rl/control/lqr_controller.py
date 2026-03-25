from __future__ import annotations
import numpy as np
from scipy.linalg import solve_continuous_are

def linearized_matrices(M=1.0, m=0.1, l=0.5, g=9.81):
    A = np.array([[0,1,0,0],[0,0,m*g/M,0],[0,0,0,1],[0,0,-(M+m)*g/(l*M),0]], dtype=float)
    B = np.array([[0],[1/M],[0],[-1/(l*M)]], dtype=float)
    return A, B

class LQRController:
    def __init__(self, M=1.0, m=0.1, l=0.5, g=9.81, force_mag=10.0):
        A, B = linearized_matrices(M, m, l, g)
        Q = np.diag([8.0, 1.0, 40.0, 4.0]); R = np.array([[0.15]])
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.inv(R) @ B.T @ P
        self.force_mag = force_mag
    def act(self, state):
        u = -float(self.K @ np.asarray(state).reshape(-1, 1))
        if u > 0.5 * self.force_mag: return 2
        if u < -0.5 * self.force_mag: return 0
        return 1
