"""SUMO environment for Shenzhen departure-time guidance."""

from __future__ import annotations

import bisect
import heapq
import math
import os
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import sumolib
import traci
from sumolib.geomhelper import positionAtShapeOffset
from sumolib.miscutils import parseTime

REPORT_INTERVAL = 1800


@dataclass(frozen=True)
class Platform:
    edge: str
    position: float
    start: float


@dataclass(frozen=True)
class Leg:
    origin: str
    destination: str
    line: str
    transfer_edges: tuple[str, ...] = ()


@dataclass(frozen=True)
class Passenger:
    id: str
    original_departure: int
    legs: tuple[Leg, ...]
    type_id: str


@dataclass(frozen=True)
class Service:
    id: str
    line: str
    stops: tuple[str, ...]
    departures: tuple[float, ...]
    dwell: tuple[float, ...]
    arrival_offsets: tuple[float | None, ...]
    until_offsets: tuple[float | None, ...]
    max_speed: float
    vehicle_class: str


@dataclass
class Snapshot:
    station_features: np.ndarray
    edge_load: np.ndarray
    next_train: np.ndarray


@dataclass
class Run:
    departures: np.ndarray
    waits: np.ndarray
    rides: np.ndarray
    travel: np.ndarray
    completed: np.ndarray
    station_waiting: list[tuple[int, np.ndarray]]
    station_interval_counts: np.ndarray
    stranded_by_line: dict[str, set[int]]
    policy_seconds: float


Decide = Callable[[int, Snapshot, np.ndarray], np.ndarray]


def sumo_binary() -> str:
    binary = shutil.which("sumo")
    if binary:
        return binary
    if home := os.environ.get("SUMO_HOME"):
        for name in ("sumo", "sumo.exe"):
            candidate = Path(home) / "bin" / name
            if candidate.is_file():
                return str(candidate)
    raise RuntimeError("Install Eclipse SUMO and add its bin directory to PATH or set SUMO_HOME.")


def service_departures(element: ET.Element, horizon: int) -> tuple[float, ...]:
    if element.tag in ("vehicle", "trip"):
        return (float(element.get("depart", "0")),)
    begin = float(element.get("begin", "0"))
    declared_end = float(element.get("end", str(horizon)))
    end = min(declared_end, horizon)
    number = int(element.get("number", "0"))
    if "period" in element.attrib:
        period = float(element.attrib["period"])
    elif "vehsPerHour" in element.attrib:
        period = 3600 / float(element.attrib["vehsPerHour"])
    elif number:
        period = (declared_end - begin) / number
    else:
        raise ValueError(f"Service {element.get('id')} requires a fixed headway or vehicle count.")
    if end <= begin:
        return ()
    if period <= 0:
        raise ValueError(f"Invalid headway for {element.get('id')}")
    count = math.ceil((end - begin) / period)
    if number:
        count = min(count, number)
    return tuple(begin + i * period for i in range(count))


def stop_time_offset(stop: ET.Element, name: str, departure_base: float) -> float | None:
    raw = stop.get(name)
    if raw is None:
        return None
    seconds = parseTime(raw)
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid SUMO stop {name} time: {raw}")
    return seconds - departure_base


class ShenzhenSimulation:
    def __init__(self, network: Path, additional: Path, routes: Path, work_dir: Path,
                 horizon: int, access_seconds: int, decision_interval: int = 60, *,
                 step_seconds: int = 1, transfer_estimate_seconds: int = 116,
                 strict_timetable: bool = False):
        if step_seconds != 1:
            raise ValueError("The Shenzhen simulation uses one-second steps.")
        if transfer_estimate_seconds < 0:
            raise ValueError("Estimated transfer time must be nonnegative.")
        self.network = network.resolve()
        self.additional = additional.resolve()
        self.horizon = horizon
        self.access_seconds = access_seconds
        self.decision_interval = decision_interval
        self.step_seconds = int(step_seconds)
        self.transfer_estimate_seconds = transfer_estimate_seconds
        self.strict_timetable = strict_timetable
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.net = sumolib.net.readNet(str(network), withInternal=True)
        self.platforms = {}
        self.station_xy = {}
        for element in ET.parse(additional).getroot():
            if element.tag in ("busStop", "trainStop"):
                lane = self.net.getLane(element.attrib["lane"])
                start = float(element.get("startPos", "0"))
                end = float(element.get("endPos", str(lane.getLength())))
                station = element.attrib["id"]
                position = (start + end) / 2
                self.platforms[station] = Platform(lane.getEdge().getID(), position, start)
                self.station_xy[station] = positionAtShapeOffset(lane.getShape(), position)
        self.stations = sorted(self.platforms)
        self.station_index = {name: index for index, name in enumerate(self.stations)}
        root = ET.parse(routes).getroot()
        self.passengers = [self._read_passenger(node) for node in root.findall("person")]
        self.passenger_index = {p.id: i for i, p in enumerate(self.passengers)}
        if len(self.passenger_index) != len(self.passengers) or not self.passengers:
            raise ValueError("Expected at least one passenger with unique IDs.")
        self.services = self._read_services(root)
        if not self.services:
            raise ValueError("No fixed public transport services were found in the routes.")
        self.services_by_id = {service.id: service for service in self.services}
        self.capacities = {node.attrib["id"]: int(node.attrib["personCapacity"])
                           for node in root.findall("vType") if "personCapacity" in node.attrib}
        self.service_file = self.work_dir / ".service.rou.xml"
        service_root = ET.Element("routes")
        service_root.extend(element for element in root if element.tag != "person")
        ET.ElementTree(service_root).write(self.service_file, encoding="utf-8", xml_declaration=True)
        self.origin = np.array([self.station_index[p.legs[0].origin] for p in self.passengers])
        self.destination = np.array([self.station_index[p.legs[-1].destination] for p in self.passengers])
        self.original = np.array([p.original_departure for p in self.passengers])
        edges = sorted({(self.station_index[a], self.station_index[b])
                        for service in self.services for a, b in zip(service.stops, service.stops[1:])})
        self.edge_index = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
        self._edge_index = {edge: index for index, edge in enumerate(edges)}
        self.scheduled_arrivals, self.leg_times = self._scheduled_timetable()
        first_legs = [(p.legs[0].line, p.legs[0].origin, p.legs[0].destination) for p in self.passengers]
        self.first_leg_services = sorted(set(first_legs))
        service_index = {key: index for index, key in enumerate(self.first_leg_services)}
        self.origin_services = np.array([service_index[key] for key in first_legs])
        self.estimated_trip = np.array([self._estimated_trip(p) for p in self.passengers], dtype=np.float32)

    def _read_passenger(self, node: ET.Element) -> Passenger:
        legs = []
        boarding = None
        transfer_edges = ()
        for stage in node:
            if stage.tag == "walk":
                boarding = stage.get("busStop") or stage.get("trainStop")
                transfer_edges = tuple(stage.get("edges", "").split())
            elif stage.tag == "ride":
                target = stage.get("busStop") or stage.get("trainStop")
                line = stage.get("lines") or stage.get("line", "")
                if boarding not in self.platforms or target not in self.platforms or len(line.split()) != 1:
                    raise ValueError(f"{node.get('id')} requires fixed boarding stops, alighting stops and line IDs.")
                legs.append(Leg(boarding, target, line, transfer_edges if legs else ()))
                boarding = None
            elif stage.tag != "param":
                raise ValueError(f"Unsupported passenger stage {stage.tag} for {node.get('id')}")
        if not legs or boarding is not None:
            raise ValueError(f"Incomplete itinerary for {node.get('id')}")
        departure = math.ceil(float(node.attrib["depart"]))
        if not 0 <= departure < self.horizon:
            raise ValueError(f"{node.get('id')} departs outside the experiment window.")
        return Passenger(node.attrib["id"], departure, tuple(legs), node.get("type", "DEFAULT_PEDTYPE"))

    def _read_services(self, root: ET.Element) -> list[Service]:
        routes = {node.get("id"): node for node in root.findall("route")}
        types = {node.get("id"): node for node in root.findall("vType")}
        services = []
        for element in root:
            if element.tag not in ("vehicle", "flow", "trip") or not element.get("line"):
                continue
            stops = element.findall("stop")
            referenced_route = False
            if not stops:
                route = element.find("route")
                if route is None:
                    route = routes.get(element.get("route"))
                    referenced_route = route is not None
                if route is not None:
                    stops = route.findall("stop")
            platform_ids = tuple(stop.get("busStop") or stop.get("trainStop") for stop in stops)
            if len(platform_ids) < 2 or not all(stop in self.platforms for stop in platform_ids):
                raise ValueError(f"Service {element.get('id')} requires known ordered stops.")
            vehicle_type = types.get(element.get("type"), {})
            if self.strict_timetable and int(vehicle_type.get("personCapacity", "0")) <= 0:
                raise ValueError(f"Service {element.get('id')} requires a positive vType personCapacity.")
            # SUMO times in a named route are relative to each vehicle. Inline
            # stop times use the first vehicle's absolute schedule in a flow.
            start_attribute = "begin" if element.tag == "flow" else "depart"
            departure_base = 0.0 if referenced_route else float(element.get(start_attribute, "0"))
            services.append(Service(
                element.attrib["id"], element.attrib["line"], platform_ids,
                service_departures(element, self.horizon),
                tuple(max(0.0, float(stop.get("duration", "0"))) for stop in stops),
                tuple(stop_time_offset(stop, "arrival", departure_base) for stop in stops),
                tuple(stop_time_offset(stop, "until", departure_base) for stop in stops),
                float(vehicle_type.get("maxSpeed", "17")), vehicle_type.get("vClass", "bus")))
        return services

    @lru_cache(maxsize=None)
    def _seconds_between(self, edge_a: str, pos_a: float, edge_b: str, pos_b: float,
                         max_speed: float, vehicle_class: str) -> float:
        first, last = self.net.getEdge(edge_a), self.net.getEdge(edge_b)
        if first == last:
            return max(0, pos_b - pos_a) / max(1, min(last.getSpeed(), max_speed))
        route, _ = self.net.getShortestPath(first, last, vClass=vehicle_class, withInternal=True)
        if not route:
            raise ValueError(f"No {vehicle_class} path from {edge_a} to {edge_b}")
        seconds = max(0, first.getLength() - pos_a) / max(1, min(first.getSpeed(), max_speed))
        seconds += sum(edge.getLength() / max(1, min(edge.getSpeed(), max_speed)) for edge in route[1:-1])
        return seconds + pos_b / max(1, min(last.getSpeed(), max_speed))

    def _scheduled_timetable(self) -> tuple[dict, dict]:
        """Index arrivals by line and the directional boarding and alighting platforms."""
        arrivals = defaultdict(set)
        leg_times = {}
        for service in self.services:
            offsets = []
            previous_departure = 0.0
            for i, destination in enumerate(service.stops):
                arrival = service.arrival_offsets[i]
                until = service.until_offsets[i]
                dwell = service.dwell[i]
                if self.strict_timetable:
                    if arrival is None or until is None:
                        raise ValueError(f"Service {service.id} stop {destination} requires arrival and until times.")
                    if arrival < previous_departure or until < arrival + dwell:
                        raise ValueError(f"Service {service.id} stop {destination} has inconsistent timetable times.")
                elif arrival is not None:
                    arrival = max(previous_departure, arrival)
                elif until is not None:
                    arrival = max(previous_departure, until - dwell)
                elif i:
                    first, last = self.platforms[service.stops[i - 1]], self.platforms[destination]
                    travel = self._seconds_between(first.edge, first.position, last.edge, last.position,
                                                   service.max_speed, service.vehicle_class)
                    arrival = previous_departure + travel
                else:
                    arrival = previous_departure
                offsets.append(arrival)
                previous_departure = arrival + dwell
                if until is not None:
                    previous_departure = max(previous_departure, until)
            for i, origin in enumerate(service.stops[:-1]):
                scheduled_times = tuple(dep + offsets[i] for dep in service.departures)
                for j in range(i + 1, len(service.stops)):
                    key = (service.line, origin, service.stops[j])
                    arrivals[key].update(scheduled_times)
                    duration = offsets[j] - offsets[i]
                    leg_times[key] = min(leg_times.get(key, math.inf), duration)
        return {key: sorted(values) for key, values in arrivals.items()}, leg_times

    def _estimated_trip(self, passenger: Passenger) -> float:
        estimate = self.access_seconds + self.transfer_estimate_seconds * (len(passenger.legs) - 1)
        for leg in passenger.legs:
            try:
                estimate += self.leg_times[leg.line, leg.origin, leg.destination]
            except KeyError as exc:
                raise ValueError(f"{passenger.id} cannot ride {leg.line} from {leg.origin} to {leg.destination}") from exc
        return estimate

    def _start_walk(self, conn, passenger: Passenger, transfer_cache: dict) -> None:
        start = self.platforms[passenger.legs[0].origin]
        conn.person.add(passenger.id, start.edge, max(start.start, start.position - 0.1),
                        typeID=passenger.type_id)
        conn.person.appendWalkingStage(passenger.id, [start.edge], start.position,
                                       duration=self.step_seconds, stopID=passenger.legs[0].origin)
        for i, leg in enumerate(passenger.legs):
            if i:
                last_id = passenger.legs[i - 1].destination
                a, b = self.platforms[last_id], self.platforms[leg.origin]
                key = (last_id, leg.origin)
                edges = leg.transfer_edges or transfer_cache.get(key)
                if edges is None:
                    stages = conn.simulation.findIntermodalRoute(
                        a.edge, b.edge, departPos=a.position, arrivalPos=b.position,
                        pType=passenger.type_id, destStop=leg.origin)
                    edges = tuple(edge for stage in stages for edge in stage.edges)
                    if not edges:
                        raise ValueError(f"Cannot walk from {last_id} to {leg.origin}.")
                    transfer_cache[key] = edges
                conn.person.appendWalkingStage(passenger.id, edges, b.position, stopID=leg.origin)
            end = self.platforms[leg.destination]
            conn.person.appendDrivingStage(passenger.id, end.edge, leg.line, stopID=leg.destination)

    def _snapshot(self, conn, now: int, historical_max: np.ndarray, vehicle_types: dict) -> Snapshot:
        current = np.fromiter((conn.busstop.getPersonCount(s) for s in self.stations),
                              count=len(self.stations), dtype=np.float32)
        np.maximum(historical_max, current, out=historical_max)
        load = np.ones(self.edge_index.shape[1], dtype=np.float32)
        next_train = np.full(len(self.first_leg_services), np.inf, dtype=np.float32)
        for vehicle in conn.vehicle.getIDList():
            if not conn.vehicle.getLine(vehicle):
                continue
            upcoming = conn.vehicle.getStops(vehicle, limit=1)
            previous = conn.vehicle.getStops(vehicle, limit=-1)
            if not upcoming or not previous or conn.vehicle.isStopped(vehicle):
                continue
            next_stop = upcoming[0].stoppingPlaceID
            last_stop = previous[-1].stoppingPlaceID
            if next_stop not in self.platforms or last_stop not in self.platforms:
                continue
            edge = self._edge_index.get((self.station_index[last_stop], self.station_index[next_stop]))
            if edge is None:
                continue
            vehicle_type = conn.vehicle.getTypeID(vehicle)
            if vehicle_type not in vehicle_types:
                vehicle_types[vehicle_type] = conn.vehicletype.getPersonCapacity(vehicle_type)
            capacity = vehicle_types[vehicle_type]
            if capacity > 0:
                load[edge] = conn.vehicle.getPersonNumber(vehicle) / capacity
        for i, key in enumerate(self.first_leg_services):
            arrivals = self.scheduled_arrivals[key]
            j = bisect.bisect_left(arrivals, now)
            if j < len(arrivals):
                next_train[i] = arrivals[j]
        return Snapshot(np.column_stack((current, historical_max)), load, next_train)

    def run(self, label: str, seed: int, *, guided: np.ndarray | None = None,
            decide: Decide | None = None, departure_plan: np.ndarray | None = None,
            sample_state: bool = True) -> Run:
        count = len(self.passengers)
        guided = np.array([], dtype=np.int64) if guided is None else np.asarray(guided, dtype=np.int64)
        if guided.size and (decide is None or departure_plan is not None):
            raise ValueError("Guided passengers require a policy and no fixed departure plan.")
        departures = np.array(self.original if departure_plan is None else departure_plan, dtype=np.int64)
        if departures.shape != (count,) or np.any(departures < 0) or np.any(departures >= self.horizon):
            raise ValueError("Provide one valid departure time per passenger.")
        departures[guided] = -1
        # Access is outside SUMO. Allow one second for the walk onto the platform.
        platform_walk_offset = max(0, self.access_seconds - self.step_seconds)
        queue = [(int(time) + platform_walk_offset, i)
                 for i, time in enumerate(departures) if time >= 0]
        heapq.heapify(queue)
        work = self.work_dir / label
        work.mkdir(parents=True, exist_ok=True)
        trip_out, stop_out = work / "tripinfo.xml", work / "stops.xml"
        command = [sumo_binary(), "-n", str(self.network), "-a", str(self.additional),
                   "-r", str(self.service_file), "--begin", "0", "--end", str(self.horizon),
                   "--step-length", str(self.step_seconds), "--seed", str(seed), "--no-step-log", "true",
                   "--duration-log.disable", "true", "--time-to-teleport", "-1",
                   "--tripinfo-output", str(trip_out), "--tripinfo-output.write-unfinished", "true",
                   "--stop-output", str(stop_out), "--error-log", str(work / "sumo-errors.log")]
        pending = guided.copy()
        station_waiting = []
        historical_max = np.zeros(len(self.stations), dtype=np.float32)
        transfer_cache, vehicle_types = {}, {}
        policy_seconds = 0.0
        completed = np.zeros(count, dtype=bool)
        with (work / "sumo.log").open("w", encoding="utf-8") as logfile:
            traci.start(command, label=label, stdout=logfile, doSwitch=False)
            conn = traci.getConnection(label)
            try:
                for now in range(0, self.horizon, self.step_seconds):
                    if now % self.decision_interval == 0 and (sample_state or pending.size):
                        if pending.size:
                            snapshot = self._snapshot(conn, now, historical_max, vehicle_types)
                            station_waiting.append((now, snapshot.station_features[:, 0]))
                            start = perf_counter()
                            depart = np.asarray(decide(now, snapshot, pending), dtype=bool)
                            policy_seconds += perf_counter() - start
                            if depart.shape != pending.shape:
                                raise ValueError("The policy must return one action per eligible passenger.")
                            departures[pending[depart]] = now
                            for i in pending[depart]:
                                heapq.heappush(queue, (now + platform_walk_offset, int(i)))
                            pending = pending[~depart]
                        else:
                            waits = np.fromiter((conn.busstop.getPersonCount(s) for s in self.stations),
                                                count=len(self.stations), dtype=np.float32)
                            station_waiting.append((now, waits))
                    while queue and queue[0][0] <= now:
                        _, index = heapq.heappop(queue)
                        self._start_walk(conn, self.passengers[index], transfer_cache)
                    conn.simulationStep()
                    for passenger_id in conn.simulation.getArrivedPersonIDList():
                        completed[self.passenger_index[passenger_id]] = True
            finally:
                conn.close()
        return self._read_outcomes(trip_out, stop_out, departures, completed, station_waiting, policy_seconds)

    def _read_outcomes(self, trip_out: Path, stop_out: Path, departures: np.ndarray, completed: np.ndarray,
                       station_waiting: list, policy_seconds: float) -> Run:
        count = len(departures)
        waits = np.full(count, np.nan)
        rides = np.full(count, np.nan)
        travel = np.full(count, np.nan)
        # Retain passenger identity across missed trains and separate ride legs.
        waiting_intervals = defaultdict(list)
        interval_waiters = defaultdict(set)

        def add_wait(i: int, leg: Leg, ready: float, boarded: float) -> None:
            if not 0 <= ready < self.horizon:
                return
            key = leg.line, leg.origin, leg.destination
            waiting_intervals[key].append((i, ready, boarded if boarded >= 0 else math.inf))
            end = min(boarded, self.horizon) if boarded >= 0 else self.horizon
            first = math.floor(ready / REPORT_INTERVAL)
            stop = math.ceil(end / REPORT_INTERVAL)
            if end > ready:
                for block in range(first, stop):
                    interval_waiters[block, self.station_index[leg.origin]].add(i)

        root = ET.iterparse(trip_out, events=("start", "end"))
        _, document = next(root)
        for event, node in root:
            if event != "end":
                continue
            if node.tag == "personinfo":
                i = self.passenger_index[node.attrib["id"]]
                legs = self.passengers[i].legs
                ride_index = 0
                platform_arrival = -1.0
                for stage in node:
                    if stage.tag == "walk":
                        platform_arrival = float(stage.get("arrival", "-1"))
                    elif stage.tag == "ride":
                        leg = legs[ride_index]
                        boarded = float(stage.get("depart", "-1"))
                        add_wait(i, leg, platform_arrival, boarded)
                        ride_index += 1
                if ride_index < len(legs) and len(node) and node[-1].tag == "walk" and platform_arrival >= 0:
                    add_wait(i, legs[ride_index], platform_arrival, -1)
                if completed[i]:
                    rail_stages = node.findall("ride")
                    waits[i] = sum(float(stage.get("waitingTime", "0")) for stage in rail_stages)
                    rides[i] = sum(float(stage.get("duration", "0")) for stage in rail_stages)
                    arrival = float(node[-1].get("arrival", "-1"))
                    travel[i] = arrival - departures[i]
                document.remove(node)
            elif node.tag == "tripinfo":
                document.remove(node)
        stranded = self._stranded_passengers(stop_out, waiting_intervals)
        counts = np.zeros((math.ceil(self.horizon / REPORT_INTERVAL), len(self.stations)), dtype=np.int64)
        for key, waiters in interval_waiters.items():
            counts[key] = len(waiters)
        return Run(departures, waits, rides, travel, completed, station_waiting, counts,
                   stranded, policy_seconds)

    def _stranded_passengers(
        self,
        stop_out: Path,
        waiting_intervals: dict[tuple[str, str, str], list[tuple[int, float, float]]],
    ) -> dict[str, set[int]]:
        """Find distinct passengers left behind by a full train serving their ride."""
        full_departures = defaultdict(list)
        next_stop_index = defaultdict(int)
        for _, node in ET.iterparse(stop_out):
            if node.tag != "stopinfo" or "busStop" not in node.attrib and "trainStop" not in node.attrib:
                continue
            stop = node.get("busStop") or node.get("trainStop")
            vehicle = node.attrib["id"]
            service = self.services_by_id.get(vehicle) or self.services_by_id.get(vehicle.rpartition(".")[0])
            if service is None:
                continue
            try:
                stop_index = service.stops.index(stop, next_stop_index[vehicle])
            except ValueError:
                continue
            next_stop_index[vehicle] = stop_index + 1
            ended = float(node.get("ended", "-1"))
            capacity = self.capacities.get(node.get("type"))
            passengers_left = int(node.get("initialPersons", "0")) - int(node.get("unloadedPersons", "0"))
            passengers_left += int(node.get("loadedPersons", "0"))
            if 0 <= ended <= self.horizon and capacity is not None and passengers_left >= capacity:
                for destination in set(service.stops[stop_index + 1:]):
                    key = service.line, stop, destination
                    if key in waiting_intervals:
                        full_departures[key].append(ended)

        stranded = defaultdict(set)
        for key, departures in full_departures.items():
            line, _, _ = key
            departures.sort()
            for passenger, ready, boarded in waiting_intervals[key]:
                first = bisect.bisect_left(departures, ready)
                if first < len(departures) and departures[first] < boarded:
                    stranded[line].add(passenger)
        return dict(stranded)
