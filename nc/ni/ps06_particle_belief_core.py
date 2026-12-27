"""Bounded population update for a fixed, numeric binary factor model."""
import numpy as np

SIZE = 12
EDGES = 18
PARTICLES = 24
TICKS = 8
WIDTH = 3 + SIZE
OUTPUT = SIZE
SCHEDULE = np.linspace(0.0, 1.0, TICKS + 1)
SPINS = np.array([-1, 1], dtype=np.int8)
SHAPES = {
    "field": ((SIZE,), np.dtype("float64")),
    "edges": ((EDGES, 2), np.dtype("uint8")),
    "coupling": ((EDGES,), np.dtype("float64")),
    "particles": ((PARTICLES, SIZE), np.dtype("int32")),
    "tick": ((1,), np.dtype("int32")),
    "rng": ((1,), np.dtype("int32")),
}
STATE_B = sum(int(np.prod(shape)) * dtype.itemsize for shape, dtype in SHAPES.values())
ACTIVE_B = 65536


def generator(seed, tick, stream):
    return np.random.default_rng(np.random.SeedSequence((int(seed), tick, stream)))


def unary(rng, field, count):
    return np.where(rng.random((count, SIZE)) < plus_probability(field), 1, -1).astype(np.int8)


def plus_probability(log_weight):
    return 1.0 / (1.0 + np.exp(-2.0 * log_weight))


def energy(state, particles):
    edges = state["edges"]
    return (particles[:, edges[:, 0]] * particles[:, edges[:, 1]]) @ state["coupling"]


def weights(logs):
    value = np.exp(logs - logs.max())
    return value / value.sum()


def population(state, field, stream=0):
    return unary(generator(state["rng"][0], 0, stream), field, PARTICLES).astype(np.int32)


def resample_step(state, field, particles, index, stream=0, schedule=SCHEDULE):
    seed = state["rng"][0]
    rng = generator(seed, index, stream)
    beta, previous = schedule[index], schedule[index - 1]
    base_energy = energy(state, particles)
    mass = np.cumsum(weights((beta - previous) * base_energy))
    mass[-1] = 1.0
    ancestors = np.searchsorted(mass, (rng.random() + np.arange(PARTICLES)) / PARTICLES)
    moved = particles[ancestors]
    candidate = moved.copy()
    first = rng.integers(SIZE, size=PARTICLES)
    candidate[np.arange(PARTICLES), first] *= -1
    # Mix symmetric single-spin moves with a uniformly chosen edge flip.
    paired = rng.random(PARTICLES) < 0.5
    edges = state["edges"][rng.integers(EDGES, size=PARTICLES)]
    candidate[paired] = moved[paired]
    candidate[np.flatnonzero(paired)[:, None], edges[paired]] *= -1
    delta = (candidate - moved) @ field + beta * (energy(state, candidate) - base_energy[ancestors])
    return np.where((np.log(rng.random(PARTICLES)) < delta)[:, None], candidate, moved)


def static_importance(state, field, use_pairs):
    """Independent proposal rows with no feedback from earlier candidates."""
    rng = generator(state["rng"][0], TICKS, 11 + int(use_pairs))
    count = PARTICLES * TICKS * 2
    proposal = unary(rng, field, count)
    adjusted = state["coupling"].copy()
    if use_pairs:
        choices = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.int8)
        occupied = set()
        for edge in np.argsort(-np.abs(adjusted), kind="stable"):
            left, right = map(int, state["edges"][edge])
            if left in occupied or right in occupied:
                continue
            occupied.update((left, right))
            interaction = adjusted[edge]
            mass = weights(choices @ field[[left, right]] + interaction * choices.prod(axis=1))
            prefix = mass.cumsum()
            prefix[-1] = 1.0
            selection = np.searchsorted(prefix, rng.random(count))
            proposal[:, [left, right]] = choices[selection]
            adjusted[edge] = 0.0
    return proposal, energy({**state, "coupling": adjusted}, proposal)


def weighted_marginal(particles, log_weights):
    return np.clip(.5 + .5 * (weights(log_weights) @ particles), 0, 1).astype(np.float32)


def query_fields(q):
    if (q.shape != (WIDTH,) or not np.isfinite(q).all()
            or q[0] not in (0, 1) or not np.all(np.abs(q[1:-2]) <= 2)
            or np.count_nonzero(q[1:1 + SIZE]) > 2
            or not np.all(q[-2:] == 0)):
        raise ValueError("invalid numeric question")
    return int(q[0]), q[1:1 + SIZE].astype(np.float64)


class ParticleCore:
    def initialize(self, seed=0):
        state = {key: np.zeros(shape, dtype) for key, (shape, dtype) in SHAPES.items()}
        left = np.arange(SIZE)
        state["edges"][:] = np.concatenate((
            np.column_stack((left, (left + 1) % SIZE)),
            np.column_stack((left[:6], left[6:])),
        ))
        state["rng"][0] = seed
        state["particles"] = population(state, state["field"])
        return state

    def checkpoint(self, state):
        return {key: array.copy() for key, array in state.items()}

    def restore(self, state):
        if set(state) != set(SHAPES):
            raise ValueError("unexpected state fields")
        for key, (shape, dtype) in SHAPES.items():
            if state[key].shape != shape or state[key].dtype != dtype:
                raise ValueError("unexpected state shape or type")
        edges = state["edges"]
        if (np.any(edges >= SIZE) or np.any(edges[:, 0] == edges[:, 1])
                or np.unique(np.sort(edges, axis=1), axis=0).shape[0] != EDGES
                or not np.all(np.abs(state["field"]) <= 5)
                or not np.all(np.abs(state["coupling"]) <= 5)
                or not np.isin(state["particles"], SPINS).all()
                or not 0 <= state["tick"][0] <= TICKS or state["rng"][0] < 0):
            raise ValueError("invalid numeric state")
        return self.checkpoint(state)

    def advance(self, state, elapsed, ticks, freeze=False):
        result = self.checkpoint(state)
        previous = int(state["tick"][0])
        if not 0 <= ticks <= TICKS - previous:
            raise ValueError("invalid idle tick budget")
        if freeze:
            return result
        for step in range(previous + 1, previous + ticks + 1):
            result["particles"] = resample_step(
                state, state["field"], result["particles"], step)
        result["tick"][0] += ticks
        return result

    def begin_query(self, state, q, elapsed_active_time=0):
        mode, hint = query_fields(q)
        field = state["field"] if mode else state["field"] + hint
        return {
            "persistent": state,
            "mode": np.array([mode], dtype=np.uint8),
            "hint": hint,
            "particles": state["particles"].copy() if mode else population(state, field),
            "field": field.copy(),
            "tick": np.zeros(1, dtype=np.int32),
        }

    def think(self, work, ticks):
        previous = int(work["tick"][0])
        if not 0 <= ticks <= TICKS - previous or ticks and work["mode"][0]:
            raise ValueError("invalid query tick budget")
        result = {key: val if key == "persistent" else val.copy() for key, val in work.items()}
        for step in range(previous + 1, previous + ticks + 1):
            result["particles"] = resample_step(
                work["persistent"], work["field"], result["particles"], step)
        result["tick"][0] += ticks
        return result

    def readout(self, work):
        particles = work["particles"]
        extra = particles @ work["hint"] if work["mode"][0] else np.zeros(PARTICLES)
        return weighted_marginal(particles, extra)

    def export_query_state(self, work):
        return ({f"p_{key}": val for key, val in work["persistent"].items()}
                | {key: val for key, val in work.items() if key != "persistent"})


def load_core(path):
    with np.load(path, allow_pickle=False) as model:
        if not np.array_equal(model["contract"], np.array([SIZE, EDGES, PARTICLES, TICKS])):
            raise ValueError("unexpected population model contract")
    core = ParticleCore()
    core.restore(core.initialize())
    return core
