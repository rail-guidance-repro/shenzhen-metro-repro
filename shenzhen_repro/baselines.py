"""Small-demand fixed-route comparators for Section 5.3.5 of the manuscript.

The simulator replays a joint departure plan, so crowding and missed trains can
change any passenger's cost. Each replay must use the same network, demand,
random seed and treatment of unfinished trips. Direct replay of individual slot
alternatives is intended for small cohorts and short candidate lists.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, fsum, isfinite
from operator import index
from random import Random


ITERATION_LIMITS = {"a-so": 200, "msa": 200, "ce": 200, "a2": 60}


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
    costs: tuple[float, ...]
    total: float


def _with_departure(times: tuple[int, ...], passenger: int, time: int) -> tuple[int, ...]:
    return times[:passenger] + (time,) + times[passenger + 1 :]


def _seconds(value: int) -> int:
    seconds = index(value)
    if seconds < 0:
        raise ValueError("Departure times must be nonnegative integer seconds")
    return seconds


def optimize_departures(
    method: str,
    original_times: Sequence[int],
    candidate_times: Sequence[Sequence[int]],
    evaluate: Callable[[list[int]], Sequence[float]],
    *,
    seed: int = 0,
    max_iterations: int | None = None,
) -> BaselineResult:
    """Optimize the sum of per-passenger costs from a deterministic replay.

    The original departure is always feasible. Supply an empty slot list for
    each passenger whose departure is fixed. The callback returns one finite,
    nonnegative cost per passenger, in input order. History reports the best
    total cost at baseline and after each replayed optimization round.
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
    slots = tuple(
        tuple(sorted({planned, *map(_seconds, candidates)}))
        for planned, candidates in zip(original, candidate_times)
    )
    eligible = [passenger for passenger, choices in enumerate(slots) if len(choices) > 1]
    random = Random(seed)
    evaluations = 0

    @lru_cache(maxsize=128)
    def replay(times: tuple[int, ...]) -> _Plan:
        nonlocal evaluations
        costs = tuple(float(cost) for cost in evaluate(list(times)))
        if len(costs) != len(times) or any(not isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("Replay must return one finite, nonnegative cost per passenger")
        evaluations += 1
        return _Plan(times, costs, fsum(costs))

    def unilateral_choices(plan: _Plan) -> list[tuple[float, int, int]]:
        moves = []
        for passenger in eligible:
            best = plan
            for time in slots[passenger]:
                if time != plan.times[passenger]:
                    trial = replay(_with_departure(plan.times, passenger, time))
                    if trial.costs[passenger] < best.costs[passenger]:
                        best = trial
            saving = plan.costs[passenger] - best.costs[passenger]
            if saving > 0:
                moves.append((saving, passenger, best.times[passenger]))
        return moves

    def apply_moves(plan: _Plan, moves: list[tuple[float, int, int]]) -> _Plan:
        times = list(plan.times)
        for _, passenger, time in moves:
            times[passenger] = time
        return replay(tuple(times))

    def local_refinement(plan: _Plan) -> _Plan:
        for passenger in eligible:
            trials = (
                replay(_with_departure(plan.times, passenger, time))
                for time in slots[passenger]
                if time != plan.times[passenger]
            )
            choice = min(trials, key=lambda trial: trial.total)
            if choice.total < plan.total:
                plan = choice
        return plan

    probabilities = [[1 / len(choices)] * len(choices) for choices in slots] if method == "ce" else []

    def cross_entropy(plan: _Plan) -> _Plan:
        # Keep the incumbent in the elite pool and smooth the probability
        # update so that other feasible slots can still be sampled later.
        trials = [plan]
        for _ in range(15):
            sampled = tuple(
                random.choices(choices, weights=weights)[0]
                for choices, weights in zip(slots, probabilities)
            )
            trials.append(replay(sampled))
        elite = sorted(trials, key=lambda trial: trial.total)[:4]
        for passenger in eligible:
            weights = probabilities[passenger]
            for i, time in enumerate(slots[passenger]):
                frequency = sum(trial.times[passenger] == time for trial in elite) / len(elite)
                weights[i] = 0.35 * weights[i] + 0.65 * frequency
        return elite[0]

    plan = best = replay(original)
    history = [best.total]
    stagnant = 0
    for iteration in range(1, limit + 1):
        if not eligible or best.total == 0:
            break
        if method == "ce":
            plan = cross_entropy(plan)
        else:
            moves = unilateral_choices(plan)
            if method == "a-so":
                moves.sort(key=lambda move: (-move[0], move[1]))
                trials = [plan]
                for fraction in (0.25, 0.5, 1.0):
                    trials.append(apply_moves(plan, moves[: ceil(len(moves) * fraction)]))
                plan = min(trials, key=lambda trial: trial.total)
            elif method == "msa":
                random.shuffle(moves)
                trial = apply_moves(plan, moves[: ceil(len(moves) / iteration)])
                if trial.total < plan.total:
                    plan = trial
            else:  # A2 updates the full set of individual recommendations.
                plan = apply_moves(plan, moves)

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
            refined = local_refinement(best)
            history.append(refined.total)
            if refined.total == best.total:
                break
            best = refined

    return BaselineResult(best.times, best.costs, tuple(history), evaluations)
