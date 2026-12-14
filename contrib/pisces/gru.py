"""A small NumPy GRU with a scalar readout for the CPU pilot."""

import numpy as np


def sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -30, 30)))


class GRU:
    def __init__(self, width, units, seed):
        random = np.random.default_rng(seed)
        self.units = units
        self.weights = {}
        for gate in ("update", "reset", "candidate"):
            self.weights[f"{gate}_in"] = self.random_weights(random, width, units)
            self.weights[f"{gate}_state"] = self.random_weights(random, units, units)
            self.weights[f"{gate}_bias"] = np.zeros(units, dtype=np.float32)
        self.weights["readout"] = self.random_weights(random, units, 1).ravel()
        self.weights["offset"] = np.zeros(1, dtype=np.float32)

    @staticmethod
    def random_weights(random, inputs, outputs):
        return (random.standard_normal((inputs, outputs)) / np.sqrt(inputs)).astype(np.float32)

    def forward(self, inputs, *, training=False, initial_state=None, update_mask=None):
        weights = self.weights
        hidden = np.zeros((len(inputs), self.units), dtype=np.float32) if initial_state is None else initial_state
        if update_mask is not None and update_mask.shape != inputs.shape[:2]:
            raise ValueError("update mask must provide one flag per input frame")
        cache = []
        for index, frame in enumerate(inputs.transpose(1, 0, 2)):
            active = None if update_mask is None else update_mask[:, index, None]
            if active is not None and not active.any():
                continue
            previous = hidden
            update = sigmoid(frame @ weights["update_in"] + previous @ weights["update_state"] + weights["update_bias"])
            reset = sigmoid(frame @ weights["reset_in"] + previous @ weights["reset_state"] + weights["reset_bias"])
            candidate = np.tanh(frame @ weights["candidate_in"] + (reset * previous) @ weights["candidate_state"]
                                + weights["candidate_bias"])
            hidden = (1 - update) * previous + update * candidate
            if active is not None:
                hidden = np.where(active, hidden, previous)
            if training:
                cache.append((frame, previous, update, reset, candidate, active))
        return hidden, cache

    def probability(self, hidden):
        return sigmoid(hidden @ self.weights["readout"] + self.weights["offset"])

    def gradients(self, inputs, labels, *, update_mask=None):
        hidden, cache = self.forward(inputs, training=True, update_mask=update_mask)
        error = (self.probability(hidden) - labels) / len(inputs)
        gradients = {name: np.zeros_like(weight) for name, weight in self.weights.items()}
        gradients["readout"] = hidden.T @ error
        gradients["offset"][0] = error.sum()
        carry = error[:, None] * self.weights["readout"]
        for frame, previous, update, reset, candidate, active in reversed(cache):
            if active is not None:
                copied = np.where(active, 0, carry)
                carry = np.where(active, carry, 0)
            candidate_error = carry * update * (1 - candidate ** 2)
            update_error = carry * (candidate - previous) * update * (1 - update)
            reset_state_error = candidate_error @ self.weights["candidate_state"].T
            reset_error = reset_state_error * previous * reset * (1 - reset)
            carry = carry * (1 - update) + reset_state_error * reset
            for gate, part, state in (("update", update_error, previous), ("reset", reset_error, previous),
                                      ("candidate", candidate_error, reset * previous)):
                gradients[f"{gate}_in"] += frame.T @ part
                gradients[f"{gate}_state"] += state.T @ part
                gradients[f"{gate}_bias"] += part.sum(axis=0)
            carry += update_error @ self.weights["update_state"].T + reset_error @ self.weights["reset_state"].T
            if active is not None:
                carry += copied
        return gradients

    def fit(self, inputs, labels, *, seed, epochs=100, batch_size=64, rate=.008, update_mask=None):
        random = np.random.default_rng(seed)
        momentum = {name: np.zeros_like(weight) for name, weight in self.weights.items()}
        variance = {name: np.zeros_like(weight) for name, weight in self.weights.items()}
        step = 0
        for _ in range(epochs):
            order = random.permutation(len(inputs))
            for start in range(0, len(inputs), batch_size):
                step += 1
                batch = order[start:start + batch_size]
                batch_mask = None if update_mask is None else update_mask[batch]
                gradients = self.gradients(inputs[batch], labels[batch], update_mask=batch_mask)
                norm = np.sqrt(sum((gradient ** 2).sum() for gradient in gradients.values()))
                for name, gradient in gradients.items():
                    gradient = gradient / max(1, norm)
                    momentum[name] = .9 * momentum[name] + .1 * gradient
                    variance[name] = .999 * variance[name] + .001 * gradient ** 2
                    corrected_mean = momentum[name] / (1 - .9 ** step)
                    corrected_var = variance[name] / (1 - .999 ** step)
                    self.weights[name] -= rate * corrected_mean / (np.sqrt(corrected_var) + 1e-7)
