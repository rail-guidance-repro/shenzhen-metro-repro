"""Build the offline baseline snapshot from one completed SUMO replay."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from .baseline_forecast import DepartureForecaster, ObservedStop, ObservedTrain

if TYPE_CHECKING:
    from .simulation import ShenzhenSimulation


def _output_rows(path: Path, tag: str) -> Iterator[ET.Element]:
    events = iter(ET.iterparse(path, events=("start", "end")))
    _, document = next(events)
    depth = 0
    for event, element in events:
        if event == "start":
            depth += 1
            continue
        if depth == 1:
            if element.tag == tag:
                yield element
            document.remove(element)
        depth -= 1


def _read_trains(sim: ShenzhenSimulation, path: Path) -> list[ObservedTrain]:
    observations: dict[str, list[tuple[int, ObservedStop]]] = defaultdict(list)
    next_stop_index: dict[str, int] = defaultdict(int)
    train_lines: dict[str, str] = {}
    for node in _output_rows(path, "stopinfo"):
        platform = node.get("busStop") or node.get("trainStop")
        vehicle_id = node.get("id")
        if not platform or not vehicle_id:
            continue
        service = sim.services_by_id.get(vehicle_id) or sim.services_by_id.get(vehicle_id.rpartition(".")[0])
        if service is None:
            continue
        try:
            stop_index = service.stops.index(platform, next_stop_index[vehicle_id])
        except ValueError:
            continue
        next_stop_index[vehicle_id] = stop_index + 1

        arrival = float(node.get("started", "-1"))
        departure = float(node.get("ended", "-1"))
        if not 0 <= arrival <= departure <= sim.horizon:
            continue
        capacity = sim.capacities.get(node.get("type"), 0)
        onboard = (int(node.get("initialPersons", "0")) + int(node.get("loadedPersons", "0"))
                   - int(node.get("unloadedPersons", "0")))
        remaining_capacity = max(0, capacity - max(0, onboard))
        stop = ObservedStop(platform, arrival, departure, remaining_capacity)
        observations[vehicle_id].append((stop_index, stop))
        train_lines[vehicle_id] = service.line

    trains = []
    for vehicle_id, events in observations.items():
        line = train_lines[vehicle_id]
        segment = []
        last_index = -1
        for stop_index, stop in events:
            if stop_index != last_index + 1:
                if len(segment) >= 2:
                    trains.append(ObservedTrain(vehicle_id, line, tuple(segment)))
                segment = []
            segment.append(stop)
            last_index = stop_index
        if len(segment) >= 2:
            trains.append(ObservedTrain(vehicle_id, line, tuple(segment)))
    return trains


def _read_passenger_feedback(
    sim: ShenzhenSimulation, path: Path,
) -> tuple[list[tuple[float, ...]], list[tuple[str | None, ...]]]:
    observed_walks: dict[int, list[float | None]] = {}
    walked_by_transfer: dict[tuple[str, str], list[float]] = defaultdict(list)
    boarded_vehicles: list[tuple[str | None, ...]] = [(None,) * len(p.legs) for p in sim.passengers]
    for node in _output_rows(path, "personinfo"):
        passenger = sim.passenger_index.get(node.get("id", ""))
        if passenger is None:
            continue
        legs = sim.passengers[passenger].legs
        walks: list[float | None] = [None] * (len(legs) - 1)
        vehicles: list[str | None] = [None] * len(legs)
        leg_index = 0
        for stage in node:
            if leg_index >= len(legs):
                break
            if stage.tag == "ride":
                vehicle_id = stage.get("vehicle")
                boarded_at = float(stage.get("depart", "-1"))
                if vehicle_id and vehicle_id != "NULL" and 0 <= boarded_at <= sim.horizon:
                    vehicles[leg_index] = vehicle_id
                leg_index += 1
            elif stage.tag == "walk" and leg_index > 0:
                arrived_at = float(stage.get("arrival", "-1"))
                duration = float(stage.get("duration", "-1"))
                if 0 <= arrived_at <= sim.horizon and math.isfinite(duration) and duration >= 0:
                    walks[leg_index - 1] = duration
        for walk, first, second in zip(walks, legs, legs[1:]):
            if walk is not None:
                walked_by_transfer[first.destination, second.origin].append(walk)
        if walks:
            observed_walks[passenger] = walks
        boarded_vehicles[passenger] = tuple(vehicles)

    transfer_medians = {pair: median(samples) for pair, samples in walked_by_transfer.items()}
    walking_times = []
    for passenger, record in enumerate(sim.passengers):
        legs = record.legs
        observed = observed_walks.get(passenger, ())
        transfers = []
        for step, (first, second) in enumerate(zip(legs, legs[1:])):
            walk = observed[step] if observed else None
            if walk is None:
                walk = transfer_medians.get((first.destination, second.origin), sim.transfer_estimate_seconds)
            transfers.append(walk)
        walking_times.append(tuple(transfers))
    return walking_times, boarded_vehicles


def build_forecaster(sim: ShenzhenSimulation, work: Path, unfinished_wait: float) -> DepartureForecaster:
    """Extract fixed-direction train and passenger observations for candidate scoring."""
    trains = _read_trains(sim, work / "stops.xml")
    walking_times, boarded_vehicles = _read_passenger_feedback(sim, work / "tripinfo.xml")
    return DepartureForecaster(
        trains=trains,
        legs=[passenger.legs for passenger in sim.passengers],
        walking_times=walking_times,
        boarded_vehicles=boarded_vehicles,
        horizon=sim.horizon,
        access_seconds=sim.access_seconds,
        unfinished_wait=unfinished_wait,
    )
