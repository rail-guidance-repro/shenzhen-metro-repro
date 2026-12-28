"""Score candidate departures against the preceding SUMO run's timetable."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .simulation import Leg


@dataclass(frozen=True, slots=True)
class ObservedStop:
    platform: str
    arrival: float
    departure: float
    remaining_capacity: int


@dataclass(frozen=True, slots=True)
class ObservedTrain:
    vehicle_id: str
    line: str
    stops: tuple[ObservedStop, ...]


RideKey = tuple[str, str, str]
# Departure from the boarding platform, arrival at it, and arrival at the destination.
RideWindow = tuple[float, float, float]


class DepartureForecaster:
    """Estimate wait across a passenger's fixed ride legs without calling SUMO.

    Each candidate is an independent estimate. All candidates see the same
    residual capacities from the preceding replay, which the next joint SUMO
    run updates after changes to the complete passenger departure plan.
    """

    def __init__(
        self,
        *,
        trains: Sequence[ObservedTrain],
        legs: Sequence[tuple[Leg, ...]],
        walking_times: Sequence[tuple[float, ...]],
        horizon: int,
        access_seconds: int,
        unfinished_wait: float,
        boarded_vehicles: Sequence[tuple[str | None, ...]] | None = None,
    ) -> None:
        self.legs = legs
        self.walking_times = walking_times
        self.horizon = horizon
        self.access_seconds = access_seconds
        self.unfinished_wait = unfinished_wait
        self.boarded_vehicles = boarded_vehicles
        self._train_chunks: dict[tuple[str, str], list[tuple[ObservedStop, ...]]] = defaultdict(list)
        self._held_seats: dict[tuple[str, RideKey], RideWindow | None] = {}
        available: dict[RideKey, list[RideWindow]] = defaultdict(list)
        for train in trains:
            self._train_chunks[train.line, train.vehicle_id].append(train.stops)
            for i, boarding in enumerate(train.stops[:-1]):
                for segment, alighting in zip(train.stops[i:], train.stops[i + 1:]):
                    # An additional rider needs a seat through every segment of this leg.
                    if segment.remaining_capacity <= 0:
                        break
                    window = self._window(boarding, alighting)
                    if window is not None:
                        available[train.line, boarding.platform, alighting.platform].append(window)
        self._available = {key: np.asarray(sorted(windows), dtype=float).T
                           for key, windows in available.items()}

    def _window(self, boarding: ObservedStop, alighting: ObservedStop) -> RideWindow | None:
        if 0 <= boarding.arrival <= boarding.departure < alighting.arrival <= self.horizon:
            return boarding.departure, boarding.arrival, alighting.arrival
        return None

    def _held_window(self, vehicle: str, key: RideKey) -> RideWindow | None:
        """Recover the observed seat if its original boarded leg is unambiguous."""
        cache_key = vehicle, key
        if cache_key not in self._held_seats:
            line, origin, destination = key
            windows = []
            for stops in self._train_chunks.get((line, vehicle), ()):
                for i, boarding in enumerate(stops[:-1]):
                    if boarding.platform != origin:
                        continue
                    for alighting in stops[i + 1:]:
                        if alighting.platform == destination:
                            window = self._window(boarding, alighting)
                            if window is not None:
                                windows.append(window)
            self._held_seats[cache_key] = windows[0] if len(windows) == 1 else None
        return self._held_seats[cache_key]

    def estimate(self, passenger: int, times: np.ndarray) -> np.ndarray:
        """Return the predicted station wait for each candidate home departure."""
        ready = np.asarray(times, dtype=float) + self.access_seconds
        waits = np.zeros_like(ready)
        held_vehicles = None if self.boarded_vehicles is None else self.boarded_vehicles[passenger]
        for index, leg in enumerate(self.legs[passenger]):
            if index:
                ready = ready + self.walking_times[passenger][index - 1]
            key = leg.line, leg.origin, leg.destination
            departure = np.full_like(ready, np.inf)
            boarding_arrival = np.full_like(ready, np.inf)
            alighting_arrival = np.full_like(ready, np.inf)
            if (available := self._available.get(key)) is not None:
                departures, boardings, alightings = available
                # The doors must still be open when the passenger reaches the platform.
                first = np.searchsorted(departures, ready, side="right")
                found = first < len(departures)
                departure[found] = departures[first[found]]
                boarding_arrival[found] = boardings[first[found]]
                alighting_arrival[found] = alightings[first[found]]
            if held_vehicles is not None and (vehicle := held_vehicles[index]) is not None:
                held_window = self._held_window(vehicle, key)
                if held_window is not None:
                    held_dep, held_board, held_alight = held_window
                    earlier = (held_dep < departure) | ((held_dep == departure) & (held_board < boarding_arrival))
                    use_held = (ready < held_dep) & earlier
                    departure[use_held] = held_dep
                    alighting_arrival[use_held] = held_alight
            boarded = np.isfinite(alighting_arrival)
            if not boarded.any():
                return np.full_like(waits, self.unfinished_wait)
            # SUMO's ride waitingTime includes dwell up to the vehicle's departure.
            waits[boarded] += departure[boarded] - ready[boarded]
            ready = alighting_arrival
        return np.where(np.isfinite(ready), waits, self.unfinished_wait)
