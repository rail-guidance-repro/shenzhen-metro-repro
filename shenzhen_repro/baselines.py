"""Fixed-route comparators with offline proposals and whole-plan SUMO feedback."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, fsum
from operator import index

import numpy as np


ITERATION_LIMITS = {"a-so": 200, "msa": 200, "ce": 200, "a2": 60}


@dataclass(frozen=True)
class BaselineFeedback:
    """Observed passenger costs and their slot estimator from the same replay."""

    costs: Sequence[float] | np.ndarray
    estimate: Callable[[int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class BaselineResult:
    departure_times: tuple[int, ...]
    passenger_costs: tuple[float, ...]
    history: tuple[float, ...]
    evaluations: int

    @property
    def objective(self) -> float:
        return self.history[-1]


@dataclass(frozen=True)
class _Plan:
    times: tuple[int, ...]
    costs: np.ndarray
    total: float


def _seconds(value: int) -> int:
    seconds = index(value)
    if seconds < 0:
        raise ValueError("Departure times must be nonnegative integer seconds")
    return seconds


def _candidate_grids(candidate_times: Sequence[Sequence[int]]) -> list[np.ndarray]:
    # Many passengers share exactly the same decision grid, particularly when
    # the entire study window is available to everyone.
    ranges = {}
    grids = []
    for choices in candidate_times:
        if isinstance(choices, range):
            if choices not in ranges:
                ranges[choices] = np.array(sorted(map(_seconds, choices)), dtype=np.int64)
            grids.append(ranges[choices])
        else:
            grids.append(np.array(sorted(set(map(_seconds, choices))), dtype=np.int64))
    return grids


def optimize_departures(
    method: str,
    original_times: Sequence[int],
    candidate_times: Sequence[Sequence[int]],
    evaluate: Callable[[list[int]], BaselineFeedback],
    *,
    seed: int = 0,
    max_iterations: int | None = None,
) -> BaselineResult:
    """Search all passenger slots offline and replay each changed joint proposal.

    The original departure is always feasible. An empty slot list fixes that
    passenger's departure. The callback runs the original plan once, then each
    changed joint proposal once. The estimator never runs SUMO. History tracks
    the best observed total cost, including the initial plan, while every replay
    supplies the next round's estimate.
    """
    method = method.lower()
    if method not in ITERATION_LIMITS:
        raise ValueError(f"Unknown departure baseline: {method}")
    limit = ITERATION_LIMITS[method]
    if max_iterations is not None:
        if not 1 <= max_iterations <= limit:
            raise ValueError(f"max_iterations for {method} must be between 1 and {limit}")
        limit = max_iterations
    if len(original_times) != len(candidate_times):
        raise ValueError("Expected one set of feasible slots per passenger")

    original = tuple(map(_seconds, original_times))
    grids = _candidate_grids(candidate_times)
    eligible = [
        passenger for passenger, choices in enumerate(grids)
        if choices.size > 1 or (choices.size == 1 and choices[0] != original[passenger])
    ]
    rng = np.random.default_rng(seed)
    evaluations = 0

    def replay(times: tuple[int, ...]) -> tuple[_Plan, BaselineFeedback]:
        nonlocal evaluations
        feedback = evaluate(list(times))
        costs = np.array(feedback.costs, dtype=np.float64, copy=True)
        if costs.shape != (len(times),) or not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Replay must return one finite, nonnegative cost per passenger")
        evaluations += 1
        return _Plan(times, costs, fsum(costs)), feedback

    def passenger_slots(passenger: int) -> np.ndarray:
        choices = grids[passenger]
        start = original[passenger]
        position = choices.searchsorted(start)
        if position < choices.size and choices[position] == start:
            return choices
        return np.insert(choices, position, start)

    def estimate_slots(plan: _Plan, feedback: BaselineFeedback, passenger: int,
                       choices: np.ndarray) -> tuple[np.ndarray, int]:
        costs = np.array(feedback.estimate(passenger, choices), dtype=np.float64, copy=True)
        if costs.shape != choices.shape or not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("The estimator must return one finite, nonnegative cost per candidate slot")
        current = int(choices.searchsorted(plan.times[passenger]))
        costs[current] = plan.costs[passenger]
        return costs, current

    def unilateral_choices(plan: _Plan, feedback: BaselineFeedback) -> list[tuple[float, int, int]]:
        moves = []
        for passenger in eligible:
            choices = passenger_slots(passenger)
            costs, current = estimate_slots(plan, feedback, passenger, choices)
            best = int(costs.argmin())
            saving = float(costs[current] - costs[best])
            if saving > 0:
                moves.append((saving, passenger, int(choices[best])))
        return moves

    def apply_moves(plan: _Plan, moves: Sequence[tuple[float, int, int]]) -> tuple[int, ...]:
        times = list(plan.times)
        for _, passenger, time in moves:
            times[passenger] = time
        return tuple(times)

    probabilities: list[np.ndarray | None] = [None] * len(eligible) if method == "ce" else []

    def cross_entropy(plan: _Plan, feedback: BaselineFeedback) -> tuple[int, ...]:
        # Score the incumbent and sampled profiles on the same snapshot. Store
        # only sampled slot indices, then derive the elite frequency per rider.
        sampled = np.empty((len(eligible), 16), dtype=np.int32)
        totals = np.zeros(sampled.shape[1])
        changed = np.zeros(sampled.shape[1], dtype=bool)
        for row, passenger in enumerate(eligible):
            choices = passenger_slots(passenger)
            costs, current = estimate_slots(plan, feedback, passenger, choices)
            sampled[row, 0] = current
            sampled[row, 1:] = rng.choice(choices.size, size=15, p=probabilities[row])
            totals += costs[sampled[row]]
            changed |= sampled[row] != current
        ranking = totals.argsort(kind="stable")
        if not changed.any():
            return plan.times
        elite = ranking[:4]
        selected = ranking[0]
        times = list(plan.times)
        for row, passenger in enumerate(eligible):
            choices = passenger_slots(passenger)
            weights = probabilities[row]
            if weights is None:
                weights = np.full(choices.size, 1 / choices.size, dtype=np.float32)
                probabilities[row] = weights
            weights *= 0.35
            np.add.at(weights, sampled[row, elite], 0.65 / elite.size)
            times[passenger] = int(choices[sampled[row, selected]])
        return tuple(times)

    plan, feedback = replay(original)
    best = plan
    history = [best.total]
    stagnant = 0
    fractions = (0.25, 0.5, 1.0)
    fraction_index = 0
    for iteration in range(1, limit + 1):
        if not eligible or best.total == 0:
            break
        if method == "ce":
            proposal = cross_entropy(plan, feedback)
        else:
            moves = unilateral_choices(plan, feedback)
            if method == "a-so":
                moves.sort(key=lambda move: (-move[0], move[1]))
                moves = moves[:ceil(len(moves) * fractions[fraction_index])]
            elif method == "msa":
                chosen = rng.permutation(len(moves))[:ceil(len(moves) / iteration)]
                moves = [moves[i] for i in chosen]
            proposal = apply_moves(plan, moves)
        if proposal == plan.times:
            if method != "ce":
                break
            stagnant += 1
            if stagnant >= 5:
                break
            continue

        previous_round = plan.total
        plan, feedback = replay(proposal)
        if method == "a-so":
            change = 1 if plan.total < previous_round else -1
            fraction_index = min(len(fractions) - 1, max(0, fraction_index + change))
        previous = best.total
        if plan.total < previous:
            best = plan
        history.append(best.total)
        stagnant = stagnant + 1 if previous - best.total < 0.001 * previous else 0
        if stagnant == 5:
            break

    if method == "a-so" and eligible:
        for _ in range(2):
            if best.total == 0:
                break
            moves = unilateral_choices(plan, feedback)
            if not moves:
                break
            move = max(moves, key=lambda candidate: (candidate[0], -candidate[1]))
            plan, feedback = replay(apply_moves(plan, [move]))
            if plan.total < best.total:
                best = plan
            history.append(best.total)

    return BaselineResult(best.times, tuple(best.costs.tolist()), tuple(history), evaluations)
