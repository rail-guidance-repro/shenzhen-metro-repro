"""Solve fixed-timetable system optimum from explicitly enumerated itineraries.

Each segment ID identifies one train trip between consecutive stops. Export
feasible itineraries with all occupied segments, including those after a
transfer. Segment capacities must be residual seats if other passengers are
already assigned. The result certifies the supplied timetable assignment
model and candidate set. Boarding and travel times for this model are inputs.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from pathlib import Path
from time import perf_counter

from shenzhen_repro.settings import load_settings


@dataclass(frozen=True)
class _Itinerary:
    departure: int
    segments: tuple[str, ...]
    cost: float


def _nonnegative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _read_problem(
    problem: Mapping[str, object], horizon_seconds: int | None
) -> tuple[dict[str, int], dict[str, list[_Itinerary]]]:
    if not isinstance(problem, Mapping):
        raise ValueError("The problem must be a JSON object")
    capacities = problem.get("segment_capacities")
    if not isinstance(capacities, dict) or any(
        not isinstance(name, str) or not name or not _nonnegative_int(capacity)
        for name, capacity in capacities.items()
    ):
        raise ValueError("Provide segment_capacities with named segments and integer seat counts")
    passengers = problem.get("passengers")
    if not isinstance(passengers, list) or not passengers:
        raise ValueError("Provide a nonempty passengers list")
    itineraries = {}
    for passenger in passengers:
        if not isinstance(passenger, dict):
            raise ValueError("Each passenger must be a JSON object")
        name = passenger.get("id")
        if not isinstance(name, str) or not name or name in itineraries:
            raise ValueError("Each passenger must have a unique nonempty string id")
        journeys = passenger.get("itineraries")
        if not isinstance(journeys, list) or not journeys:
            raise ValueError(f"Passenger {name!r} needs at least one feasible itinerary")
        options = []
        for option_idx, journey in enumerate(journeys):
            label = f"Passenger {name!r}, itinerary {option_idx}"
            if not isinstance(journey, dict):
                raise ValueError(f"{label} must be a JSON object")
            departure = journey.get("departure")
            if not _nonnegative_int(departure):
                raise ValueError(f"{label} needs a nonnegative integer departure time")
            if horizon_seconds is not None and departure >= horizon_seconds:
                raise ValueError(f"{label} departure must be below the {horizon_seconds}-second horizon")
            segments = journey.get("segments")
            if not isinstance(segments, list) or any(
                not isinstance(segment, str) or segment not in capacities for segment in segments
            ):
                raise ValueError(f"{label} must list known segment IDs")
            if len(set(segments)) != len(segments):
                raise ValueError(f"{label} occupies a segment more than once")
            cost = journey.get("cost")
            if type(cost) not in (int, float) or cost < 0:
                raise ValueError(f"{label} needs a finite nonnegative cost")
            try:
                cost = float(cost)
            except OverflowError as error:
                raise ValueError(f"{label} needs a finite nonnegative cost") from error
            if not isfinite(cost):
                raise ValueError(f"{label} needs a finite nonnegative cost")
            options.append(_Itinerary(departure, tuple(segments), cost))
        itineraries[name] = options
    return capacities, itineraries


def _check_assignment(solution, itineraries, capacities):
    """Check integrality, one option per passenger, and all seat limits."""
    loads = dict.fromkeys(capacities, 0)
    assignments = []
    column = 0
    for name, options in itineraries.items():
        chosen = []
        for option_idx, option in enumerate(options):
            value = float(solution[column])
            column += 1
            if abs(value) <= 1e-6:
                continue
            if not isfinite(value) or abs(value - 1) > 1e-6:
                raise RuntimeError("The solver did not return an integral assignment")
            chosen.append((option_idx, option))
        if len(chosen) != 1:
            raise RuntimeError(f"The assignment must select one itinerary for {name!r}")
        option_idx, option = chosen[0]
        for segment in option.segments:
            loads[segment] += 1
        assignments.append({
            "id": name,
            "itinerary_index": option_idx,
            "departure": option.departure,
            "segments": list(option.segments),
            "cost": option.cost,
        })
    if any(load > capacities[segment] for segment, load in loads.items()):
        raise RuntimeError("The solver assignment exceeds a segment's capacity")
    return assignments, loads


def solve_exact_assignment(
    problem: Mapping[str, object],
    *,
    time_limit: float | None = None,
    horizon_seconds: int | None = None,
) -> dict:
    """Minimize summed itinerary cost subject to each train segment's capacity.

    If a horizon is supplied, all itinerary departures must precede it.
    """
    if horizon_seconds is not None and (not _nonnegative_int(horizon_seconds) or horizon_seconds == 0):
        raise ValueError("The horizon must be a positive integer number of seconds")
    capacities, itineraries = _read_problem(problem, horizon_seconds)
    if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
        raise ValueError("The time limit must be a positive number of seconds")
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as error:
        raise RuntimeError("Exact SO requires SciPy. Install with python -m pip install '.[exact]'") from error

    n_passengers = len(itineraries)
    segment_rows = {name: row for row, name in enumerate(capacities, start=n_passengers)}
    rows, columns, costs = [], [], []
    for passenger_row, options in enumerate(itineraries.values()):
        for option in options:
            column = len(costs)
            costs.append(option.cost)
            rows.append(passenger_row)
            rows.extend(segment_rows[segment] for segment in option.segments)
            columns.extend([column] * (1 + len(option.segments)))

    shape = n_passengers + len(capacities), len(costs)
    coefficients = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=shape).tocsc()
    lower = np.r_[np.ones(n_passengers), np.full(len(capacities), -np.inf)]
    upper = np.r_[np.ones(n_passengers), [min(n_passengers, seats) for seats in capacities.values()]]
    options = {"mip_rel_gap": 0.0}
    if time_limit is not None:
        options["time_limit"] = time_limit

    started = perf_counter()
    result = milp(
        c=costs,
        integrality=np.ones(len(costs), dtype=np.uint8),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(coefficients, lower, upper),
        options=options,
    )
    solve_seconds = perf_counter() - started

    status = {0: "unverified", 1: "limit_reached", 2: "infeasible", 3: "unbounded"}.get(
        result.status, "solver_error"
    )
    dual_bound = result.get("mip_dual_bound")
    dual_bound = float(dual_bound) if dual_bound is not None and isfinite(dual_bound) else None
    gap = result.get("mip_gap")
    gap = float(gap) if gap is not None and isfinite(gap) else None
    assignments, loads, objective = None, None, None
    if result.x is not None:
        assignments, loads = _check_assignment(result.x, itineraries, capacities)
        objective = fsum(choice["cost"] for choice in assignments)
        if result.fun is None or not isclose(objective, result.fun, rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError("The checked assignment does not match the solver objective")
        if (
            result.status == 0 and gap == 0.0 and dual_bound is not None
            and isclose(objective, dual_bound, rel_tol=1e-9, abs_tol=1e-9)
        ):
            status = "optimal"
    return {
        "status": status,
        "solver_message": result.message,
        "solve_seconds": solve_seconds,
        "objective": objective,
        "objective_lower_bound": dual_bound,
        "relative_gap": gap,
        "assignments": assignments,
        "segment_loads": loads,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with passengers and segment_capacities")
    parser.add_argument("--output", type=Path, help="Write JSON to this path (default stdout)")
    parser.add_argument("--time-limit", type=float, help="MILP solution time limit in seconds")
    parser.add_argument("--horizon", type=int,
                        help="Exclusive departure bound in scenario seconds (default: Shenzhen preset)")
    args = parser.parse_args()
    try:
        horizon = args.horizon if args.horizon is not None else load_settings().simulation.horizon_seconds
        problem = json.loads(args.input.read_text(encoding="utf-8-sig"))
        solution = solve_exact_assignment(problem, time_limit=args.time_limit, horizon_seconds=horizon)
        payload = json.dumps(solution, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(payload, end="")
        else:
            args.output.write_text(payload, encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 0 if solution["status"] == "optimal" else 1


if __name__ == "__main__":
    raise SystemExit(main())
