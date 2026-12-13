"""Gaussian Hidden Markov Model from scratch (NumPy)."""
import numpy as np


class GaussianHMM:
    def __init__(self, n_states=3, n_iter=50):
        self.k, self.n_iter = n_states, n_iter

    def _emission(self, x):
        p = np.exp(-0.5 * (x[:, None] - self.mu) ** 2 / self.var) / np.sqrt(2 * np.pi * self.var)
        return p + 1e-300

    def _forward(self, B):
        alpha, c = np.zeros_like(B), np.zeros(len(B))
        a = self.pi * B[0]
        for t in range(len(B)):
            if t:
                a = (alpha[t - 1] @ self.A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        return alpha, c

    def fit(self, x):
        k = self.k
        self.pi = np.full(k, 1 / k)
        self.A = np.full((k, k), 0.1 / (k - 1))
        np.fill_diagonal(self.A, 0.9)
        self.mu = np.quantile(x, (np.arange(k) + 0.5) / k)
        self.var = np.full(k, x.var())
        for _ in range(self.n_iter):          # Baum-Welch (EM)
            B = self._emission(x)
            alpha, c = self._forward(B)
            beta = np.ones_like(B)
            for t in range(len(x) - 2, -1, -1):
                beta[t] = self.A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
            g = alpha * beta
            g /= g.sum(1, keepdims=True)
            xi = self.A * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
            self.pi = g[0]
            self.A = xi / xi.sum(1, keepdims=True)
            self.mu = g.T @ x / g.sum(0)
            self.var = (g * (x[:, None] - self.mu) ** 2).sum(0) / g.sum(0) + 1e-3
        return self

    def log_likelihoods(self, x):
        """log P(x_t | x_1..x_{t-1}) for every time step."""
        return np.log(self._forward(self._emission(x))[1])
