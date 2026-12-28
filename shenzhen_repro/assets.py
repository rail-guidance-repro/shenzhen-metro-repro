"""Prepare SUMO inputs for the Shenzhen experiment and an offline smoke test."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


SHENZHEN_NETWORK_DIR = Path(__file__).resolve().parent / "network"
SHENZHEN_LINES = (1, 2, 3, 4, 5, 7, 9, 11)
PAPER_DEPARTURES = (52876, 114632, 108346, 77718, 16462)
# Physical transfer groups in the local Shenzhen network. Keys identify stations
# independently of direction, which is encoded by the sign in SUMO stop IDs.
SHENZHEN_TRANSFERS = (
    ((7, 1), (5, 3)), ((2, 2), (5, 1)), ((3, 16), (5, 6)),
    ((3, 13), (7, 2)), ((3, 10), (1, 3)), ((1, 4), (2, 4)),
    ((9, 8), (7, 5)), ((3, 9), (9, 6)), ((7, 8), (3, 7)),
    ((7, 9), (2, 6)), ((4, 10), (5, 14)), ((4, 7), (9, 12)),
    ((3, 5), (4, 5)), ((4, 4), (2, 8)), ((4, 3), (1, 8)),
    ((4, 2), (7, 14)), ((11, 1), (3, 4), (2, 9)), ((1, 9), (3, 3)),
    ((3, 2), (7, 16)), ((9, 16), (2, 11)), ((9, 18), (11, 2), (7, 19), (1, 10)),
    ((7, 27), (5, 18)), ((7, 21), (2, 15)), ((1, 14), (2, 18)),
    ((9, 22), (11, 3)), ((2, 21), (11, 4)), ((1, 23), (5, 24)),
    ((1, 21), (5, 27), (11, 6)),
)
STATION_ID = re.compile(r"bs_(-?\d+)_(\d+)")
SERVICE_TAGS = {"flow", "vehicle", "trip"}
DEFINITIONS = {"route", "vType", "routeDistribution", "vTypeDistribution"}


@dataclass(frozen=True)
class PreparedInputs:
    network: Path
    additional: Path
    routes: Path
    profile: str
    population: int
    service_count: int
    horizon: int
    walking_seconds: int
    demand_seed: int | None


@dataclass(frozen=True)
class ServicePattern:
    line: str
    stops: tuple[str, ...]
    first_departure_s: int = 0
    headway_s: int = 300
    capacity: int = 50
    dwell_s: int = 35


def _require_file(value: Path | str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _write_xml(root: ET.Element, path: Path) -> None:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _route_input(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    if root.tag != "routes":
        raise ValueError(f"Expected a SUMO <routes> file: {path}")
    return root


def _station_patterns(stops: dict[str, ET.Element], demo: bool) -> dict[str, ServicePattern]:
    by_line = defaultdict(list)
    for stop_id in stops:
        match = STATION_ID.fullmatch(stop_id)
        if match:
            signed_line, station_index = map(int, match.groups())
            by_line[signed_line].append((station_index, stop_id))

    expected = {1, 3} if demo else set(SHENZHEN_LINES) | {-line for line in SHENZHEN_LINES}
    missing = expected - set(by_line)
    if missing:
        raise ValueError(f"Missing direction-specific stop IDs for lines: {sorted(missing)}")
    patterns = {}
    for signed_number in sorted(expected):
        ordered = tuple(stop_id for _, stop_id in sorted(by_line[signed_number], reverse=signed_number < 0))
        if len(ordered) < 2:
            raise ValueError(f"Line {signed_number} needs at least two stops")
        name = f"line_{signed_number}"
        demo_service = {"headway_s": 240, "capacity": 8, "dwell_s": 20} if demo else {}
        patterns[name] = ServicePattern(name, ordered, **demo_service)
    return patterns


def _apply_schedule(path: Path, patterns: dict[str, ServicePattern], horizon: int) -> dict[str, ServicePattern]:
    schedule = {}
    required = {"line", "first_departure_s", "headway_s", "capacity", "dwell_s"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Timetable CSV must include {', '.join(sorted(required))}")
        for row in reader:
            line = row["line"].strip()
            if line in schedule or line not in patterns:
                raise ValueError(f"Duplicate or unknown timetable line: {line}")
            try:
                first, headway, capacity, dwell = (
                    int(row[key]) for key in ("first_departure_s", "headway_s", "capacity", "dwell_s")
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Timetable requires whole seconds and vehicle capacity for {line}") from error
            if not 0 <= first < horizon or min(headway, capacity) < 1 or dwell < 0:
                raise ValueError(f"Invalid timetable values for {line}")
            schedule[line] = ServicePattern(line, patterns[line].stops, first, headway, capacity, dwell)
    missing = patterns.keys() - schedule.keys()
    if missing:
        raise ValueError(f"Provide an explicit timetable row for each direction. Missing: {', '.join(sorted(missing))}")
    return schedule


def _generated_service(patterns: dict[str, ServicePattern], horizon: int) -> tuple[list[ET.Element], list[ET.Element]]:
    definitions = []
    flows = []
    for pattern in patterns.values():
        vehicle_type = f"vehicle_{pattern.line}"
        definitions.append(ET.Element("vType", id=vehicle_type, vClass="bus", personCapacity=str(pattern.capacity),
                                      maxSpeed="17", accel="3", decel="4.5"))
        flow = ET.Element("flow", id=f"flow_{pattern.line}", type=vehicle_type, line=pattern.line,
                          begin=str(pattern.first_departure_s), end=str(horizon), period=str(pattern.headway_s),
                          departLane="best")
        for stop in pattern.stops:
            ET.SubElement(flow, "stop", busStop=stop, duration=str(pattern.dwell_s))
        flows.append(flow)
    return definitions, flows


def _departure_times(count: int, horizon: int, rng: random.Random) -> list[int]:
    intervals = [horizon * index // len(PAPER_DEPARTURES) for index in range(len(PAPER_DEPARTURES) + 1)]
    weights = [weight if end > begin else 0 for weight, begin, end in
               zip(PAPER_DEPARTURES, intervals, intervals[1:])]
    total = sum(weights)
    quotas = [divmod(weight * count, total) for weight in weights]
    remaining = count - sum(amount for amount, _ in quotas)
    rounded_up = set(sorted(range(len(quotas)), key=lambda index: -quotas[index][1])[:remaining])
    return [rng.randrange(begin, end)
            for index, ((amount, _), begin, end) in enumerate(zip(quotas, intervals, intervals[1:]))
            for _ in range(amount + (index in rounded_up))]


def _valid_transfers(patterns: dict[str, ServicePattern], demo: bool) -> list[tuple[str, str, str, str]]:
    groups = (((1, 2), (3, 1)),) if demo else SHENZHEN_TRANSFERS
    transfers = []
    for group in groups:
        for (source_line, source_index), (target_line, target_index) in itertools.permutations(group, 2):
            for source, target in itertools.product((source_line, -source_line), (target_line, -target_line)):
                source_pattern = patterns.get(f"line_{source}")
                target_pattern = patterns.get(f"line_{target}")
                if source_pattern is None or target_pattern is None:
                    continue
                out_stop = f"bs_{source}_{source_index}"
                in_stop = f"bs_{target}_{target_index}"
                if out_stop in source_pattern.stops[1:] and in_stop in target_pattern.stops[:-1]:
                    transfers.append((source_pattern.line, out_stop, target_pattern.line, in_stop))
    return transfers


def _sample_itinerary(rng: random.Random, patterns: dict[str, ServicePattern],
                      transfers: list[tuple[str, str, str, str]]) -> tuple[tuple[str, str, str], ...]:
    if transfers and rng.random() < 0.5:
        first_line, out_stop, second_line, in_stop = rng.choice(transfers)
        first, second = patterns[first_line].stops, patterns[second_line].stops
        out_index, in_index = first.index(out_stop), second.index(in_stop)
        origin = first[rng.randrange(max(0, out_index - 14), out_index)]
        destination = second[rng.randrange(in_index + 1, min(in_index + 15, len(second)))]
        return (first_line, origin, out_stop), (second_line, in_stop, destination)

    line = rng.choice(tuple(patterns))
    stops = patterns[line].stops
    origin_index = rng.randrange(len(stops) - 1)
    destination_index = rng.randrange(origin_index + 1, min(origin_index + 15, len(stops)))
    return ((line, stops[origin_index], stops[destination_index]),)


def _trip_templates(root: ET.Element, patterns: dict[str, ServicePattern]) -> tuple[tuple[tuple[str, str, str], ...], ...]:
    positions = {name: {stop: index for index, stop in enumerate(pattern.stops)}
                 for name, pattern in patterns.items()}
    templates = []
    for person in root.findall("person"):
        stages = list(person)
        if not stages or [stage.tag for stage in stages] != ["walk", "ride"] * (len(stages) // 2):
            raise ValueError(f"Template requires alternating walk and ride stages: {person.get('id')}")
        legs = []
        for walk, ride in zip(stages[::2], stages[1::2]):
            line = ride.get("lines") or ride.get("line") or ""
            origin, destination = walk.get("busStop", ""), ride.get("busStop", "")
            order = positions.get(line, {})
            if origin not in order or destination not in order or order[origin] >= order[destination]:
                raise ValueError(f"Template contains an invalid boarding/alighting pair: {person.get('id')}")
            legs.append((line, origin, destination))
        templates.append(tuple(legs))
    if not templates:
        raise ValueError("Template contains no passenger itineraries")
    return tuple(templates)


def _generated_people(stops: dict[str, ET.Element], patterns: dict[str, ServicePattern],
                      count: int, seed: int, horizon: int, walking_seconds: int, demo: bool,
                      template: ET.Element | None) -> list[ET.Element]:
    rng = random.Random(seed)
    templates = _trip_templates(template, patterns) if template is not None else ()
    transfers = _valid_transfers(patterns, demo)
    people = []
    for index, departure in enumerate(_departure_times(count, horizon, rng)):
        itinerary = rng.choice(templates) if templates else _sample_itinerary(rng, patterns, transfers)
        origin_stop = stops[itinerary[0][1]]
        person = ET.Element("person", id=f"p_{index:06}", depart=str(departure),
                            departPos=origin_stop.get("startPos", "0"))
        for leg_index, (line, origin, destination) in enumerate(itinerary):
            attributes = {"busStop": origin}
            if leg_index == 0:
                attributes["from"] = origin_stop.attrib["lane"].rsplit("_", 1)[0]
                if walking_seconds:
                    attributes["duration"] = str(walking_seconds)
            ET.SubElement(person, "walk", attributes)
            ET.SubElement(person, "ride", busStop=destination, lines=line)
        people.append(person)
    return people


def _demo_inputs(directory: Path, sumo_executable: Path | str | None) -> tuple[Path, Path]:
    executable_name = "netconvert.exe" if os.name == "nt" else "netconvert"
    netconvert = shutil.which(executable_name)
    if sumo_executable:
        executable = Path(shutil.which(str(sumo_executable)) or sumo_executable)
        sibling = executable.with_name(executable_name)
        if sibling.is_file():
            netconvert = str(sibling)
    if not netconvert and (sumo_home := os.environ.get("SUMO_HOME")):
        candidate = Path(sumo_home) / "bin" / executable_name
        if candidate.is_file():
            netconvert = str(candidate)
    if not netconvert:
        raise FileNotFoundError("The miniature demo needs netconvert. Add the SUMO bin to PATH or set SUMO_HOME.")

    network, additional = directory / "miniature.net.xml", directory / "miniature.add.xml"
    nodes = ET.Element("nodes")
    edges = ET.Element("edges")
    for index in range(4):
        ET.SubElement(nodes, "node", id=f"n{index}", x=str(index * 300), y="0", type="priority")
    for index in range(3):
        ET.SubElement(edges, "edge", id=f"e{index}", attrib={"from": f"n{index}"}, to=f"n{index + 1}",
                      numLanes="1", speed="17", sidewalkWidth="2")
    with tempfile.TemporaryDirectory() as scratch:
        nodes_path, edges_path = Path(scratch) / "nodes.xml", Path(scratch) / "edges.xml"
        _write_xml(nodes, nodes_path)
        _write_xml(edges, edges_path)
        result = subprocess.run([netconvert, "-n", str(nodes_path), "-e", str(edges_path), "-o", str(network)],
                                capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"netconvert failed: {result.stderr.strip()}")
    # netconvert adds a comment with the creation time and temporary file paths.
    _write_xml(ET.parse(network).getroot(), network)
    additional_root = ET.Element("additional")
    for stop_id, lane, position in (("bs_1_1", "e0_1", 100), ("bs_1_2", "e1_1", 60),
                                    ("bs_3_1", "e1_1", 120), ("bs_3_2", "e2_1", 100)):
        ET.SubElement(additional_root, "busStop", id=stop_id, lane=lane,
                      startPos=str(position), endPos=str(position + 20))
    _write_xml(additional_root, additional)
    return network, additional


def _departure(element: ET.Element) -> float:
    raw = element.get("begin", element.get("depart", "0"))
    try:
        return float(raw)
    except ValueError:
        if element.tag != "person" and raw in {"triggered", "containerTriggered"}:
            return 0
        raise ValueError(f"Expected numeric SUMO departure time for {element.get('id')}: {raw}") from None


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_inputs(out_dir: Path, *, profile: str, network: Path | None = None, additional: Path | None = None,
                   routes: Path | None = None, timetable: Path | None = None, population: int = 7400,
                   seed: int = 42, horizon: int = 9000, walking_seconds: int = 240,
                   sumo_executable: Path | str | None = None) -> PreparedInputs:
    """Write a route file and provenance for an independent, reproducible run.

    ``fixed`` imports every supplied person and keeps their stages and original
    departure times. Its service XML must contain a fixed stop timetable. In ``synthetic``,
    supplied routes contribute only itinerary templates. With no template, paths
    come from the local network's directional stops and transfer stations.
    """
    if profile not in {"demo", "synthetic", "fixed"}:
        raise ValueError(f"Unknown input profile: {profile}")
    if population < 1 or horizon < 1 or walking_seconds < 0:
        raise ValueError("Population and horizon must be positive and access time must be nonnegative")
    if profile == "fixed" and routes is None:
        raise ValueError("The fixed profile requires a SUMO passenger route file")
    if profile == "fixed" and timetable is not None and timetable.suffix.lower() == ".csv":
        raise ValueError("The fixed profile requires a SUMO XML timetable with per-stop times.")
    if profile == "demo" and any(value is not None for value in (network, additional, routes, timetable)):
        raise ValueError("The miniature demo generates its own network, timetable, and demand")
    directory = Path(out_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if profile == "demo":
        network_path, additional_path = _demo_inputs(directory, sumo_executable)
        network_scope = "miniature smoke-test network"
    else:
        network_path = _require_file(network or SHENZHEN_NETWORK_DIR / "true_line.net.xml")
        additional_path = _require_file(additional or SHENZHEN_NETWORK_DIR / "true_line.add.xml")
        network_scope = "provided network" if network is not None else "Shenzhen network"

    route_path = _require_file(routes) if routes is not None else None
    timetable_path = _require_file(timetable) if timetable is not None else None
    input_routes = _route_input(route_path) if route_path is not None else None
    generated_routes = directory / "prepared.rou.xml"
    if generated_routes in (network_path, additional_path, route_path, timetable_path):
        raise ValueError(f"An input conflicts with the prepared route output: {generated_routes}")
    stops = {element.attrib["id"]: element for element in ET.parse(additional_path).findall("busStop")}
    vehicle_patterns = {}
    if profile != "fixed" or (timetable_path and timetable_path.suffix.lower() == ".csv"):
        vehicle_patterns = _station_patterns(stops, profile == "demo")

    if timetable_path and timetable_path.suffix.lower() != ".csv":
        service_input = _route_input(timetable_path)
        definitions = [element for element in service_input if element.tag in DEFINITIONS]
        service = [element for element in service_input if element.tag in SERVICE_TAGS]
        service_source = "provided SUMO timetable"
    elif profile == "fixed" and timetable_path is None:
        assert input_routes is not None
        definitions = [element for element in input_routes if element.tag in DEFINITIONS]
        service = [element for element in input_routes if element.tag in SERVICE_TAGS]
        service_source = "service embedded in supplied passenger route file"
    else:
        if timetable_path:
            vehicle_patterns = _apply_schedule(timetable_path, vehicle_patterns, horizon)
            service_source = "provided timetable CSV"
        elif profile == "demo":
            service_source = "miniature demo service"
        else:
            service_source = "local surrogate timetable"
        definitions, service = _generated_service(vehicle_patterns, horizon)

    if not service:
        raise ValueError("No service vehicles or flows found. Supply a timetable with transit service.")
    if profile == "fixed":
        assert input_routes is not None
        if input_routes.find("personFlow") is not None:
            raise ValueError("Supply explicit <person> itineraries for fixed OD demand.")
        people = input_routes.findall("person")
        previous = {(element.tag, element.get("id")) for element in definitions}
        definitions.extend(element for element in input_routes if element.tag in DEFINITIONS
                           and (element.tag, element.get("id")) not in previous)
        demand_source = "provided fixed SUMO person routes"
    else:
        people = _generated_people(stops, vehicle_patterns, population, seed, horizon, walking_seconds,
                                   profile == "demo", input_routes)
        demand_source = "synthetic trips sampled from supplied itinerary templates" if input_routes is not None else (
            "synthetic trips on miniature smoke-test network" if profile == "demo" else
            "synthetic trips sampled from Shenzhen stops and transfer groups")

    if not people:
        raise ValueError("No passengers found in the supplied demand")
    ids = {person.get("id") for person in people}
    if None in ids or len(ids) != len(people):
        raise ValueError("Passenger IDs must be present and unique")
    if any(not 0 <= _departure(person) < horizon for person in people):
        raise ValueError("Passenger departure times must fall within the simulation horizon")
    root = ET.Element("routes")
    root.extend(definitions)
    root.extend(sorted(service + people, key=_departure))
    _write_xml(root, generated_routes)

    demand_seed = None if profile == "fixed" else seed
    result = PreparedInputs(network_path, additional_path, generated_routes, profile, len(people), len(service),
                            horizon, walking_seconds, demand_seed)
    metadata = {
        **asdict(result),
        "demand_source": demand_source,
        "fixed_od": profile == "fixed",
        "service_source": service_source,
        "network_scope": network_scope,
        "generated_service_patterns": {line: asdict(pattern) for line, pattern in vehicle_patterns.items()}
        if timetable_path is None or timetable_path.suffix.lower() == ".csv" else {},
        "fixed_access_seconds_applied_by_simulation": walking_seconds,
        "passengers_by_ride_count": dict(sorted(Counter(len(person.findall("ride")) for person in people).items())),
        "sha256": {str(path): _sha256(path) for path in (network_path, additional_path, route_path, timetable_path,
                                                        generated_routes) if path is not None},
    }
    (directory / "inputs.json").write_text(json.dumps(metadata, default=str, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    return result
