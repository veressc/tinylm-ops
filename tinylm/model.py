"""A causal feed-forward language model using only NumPy."""

import numpy as np

from .records import CONTEXT


def log_softmax(logits):
    centered = logits - logits.max(axis=1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))


class Bigram:
    """Estimate P(next token | last token) with additive smoothing."""

    def __init__(self, vocab_size, x, y, alpha=0.1):
        counts = np.full((vocab_size, vocab_size), alpha, dtype=float)
        np.add.at(counts, (x[:, -1], y), 1)
        self.log_probs = np.log(counts / counts.sum(axis=1, keepdims=True))

    def predict(self, x):
        return self.log_probs[x[:, -1]]


class TinyLM:
    def __init__(self, vocab_size, seed=7, embedding=12, hidden=48):
        rng = np.random.default_rng(seed)
        width = CONTEXT * embedding
        self.params = {
            "E": rng.normal(0, 0.2, (vocab_size, embedding)),
            "W1": rng.normal(0, width**-0.5, (width, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, hidden**-0.5, (hidden, vocab_size)),
            "b2": np.zeros(vocab_size),
        }

    def _forward(self, x):
        p = self.params
        flat = p["E"][x].reshape(len(x), -1)
        h = np.tanh(flat @ p["W1"] + p["b1"])
        return flat, h, log_softmax(h @ p["W2"] + p["b2"])

    def predict(self, x):
        return self._forward(x)[2]

    def loss_and_grads(self, x, y):
        """Mean cross-entropy and its derivatives for one minibatch."""
        flat, h, logp = self._forward(x)
        rows = np.arange(len(x))
        loss = -logp[rows, y].mean()
        # Combined derivative of log-softmax and mean negative log likelihood.
        dz = np.exp(logp)
        dz[rows, y] -= 1
        dz /= len(x)
        dh = (dz @ self.params["W2"].T) * (1 - h**2)
        dflat = dh @ self.params["W1"].T
        dE = np.zeros_like(self.params["E"])
        # A token may occur repeatedly, even in the same context.
        np.add.at(dE, x, dflat.reshape(*x.shape, -1))
        return loss, {
            "E": dE,
            "W1": flat.T @ dh,
            "b1": dh.sum(axis=0),
            "W2": h.T @ dz,
            "b2": dz.sum(axis=0),
        }


class Adam:
    def __init__(self, params, lr=0.01):
        self.lr, self.step_number = lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.step_number += 1
        t = self.step_number
        for key, g in grads.items():
            self.m[key] = 0.9 * self.m[key] + 0.1 * g
            self.v[key] = 0.999 * self.v[key] + 0.001 * g * g
            m_hat = self.m[key] / (1 - 0.9**t)
            v_hat = self.v[key] / (1 - 0.999**t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
