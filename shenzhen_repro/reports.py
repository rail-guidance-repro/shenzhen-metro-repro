"""Export Shenzhen evaluation metrics, figures, and published reference data."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np


PAPER_PCPR = (0, 20, 40, 60, 80, 100)
PAPER_MISSES = (
    (1, 54344, 44882, 34712, 22517, 10879, 2732),
    (2, 42302, 36483, 26312, 18621, 10677, 1822),
    (3, 87892, 70536, 55407, 35622, 18418, 3036),
    (4, 3795, 1569, 506, 810, 202, 51),
    (5, 47969, 38557, 27476, 18368, 8400, 103),
    (7, 65881, 54142, 41188, 27628, 15838, 3846),
    (9, 36938, 30461, 24389, 17204, 10727, 810),
    (11, 15231, 12701, 9816, 6477, 3441, 708),
)
PAPER_DEPARTURES = (
    (52876, 59207, 66178, 73898, 82516, 92205),
    (114632, 111331, 107705, 103690, 99208, 94158),
    (108346, 105714, 102826, 99628, 96057, 92031),
    (77718, 79129, 80669, 82372, 84275, 86431),
    (16462, 14653, 12656, 10446, 7978, 5209),
)
PAPER_BASELINES = (
    ("A-SO", 2680.96, 263.15, 947, 115.05, 610),
    ("A2", 1101.68, 204.41, 131, 66.58, 585),
    ("MSA", 510.23, 186.20, 142, 90.31, 321),
    ("CE", 304.11, 223.85, 1573, 46.11, 291),
    ("Exact SO", 315.44, 163.39, 8432, 49.79, 379),
    ("DHGNN-MARL", 64.03, 172.30, 126, 40.43, 212),
)
PAPER_RAIL_TIME = (2945, 2584, 2211, 1870, 1500, 1151)

INTERVAL_SECONDS = 30 * 60
METRIC_COLUMNS = (
    "pcpr", "population", "departed", "completed", "mean_wait_s", "mean_wait_with_penalty_s",
    "mean_ride_s", "mean_rail_travel_s", "mean_travel_s", "policy_seconds",
)


def _write_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def _pcpr_columns(rates) -> list[str]:
    return [f"pcpr_{rate}" for rate in rates]


def _clock_time(seconds: int) -> str:
    hours, remainder = divmod(7 * 3600 + seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    text = f"{hours:02d}:{minutes:02d}"
    return f"{text}:{seconds:02d}" if seconds else text


def _interval_name(start: int, end: int) -> str:
    return f"{_clock_time(start)}–{_clock_time(end)}"


def write_paper_reference(output: Path) -> None:
    """Export published Table 3–5 values and Fig. 14 bar labels as CSV."""
    output.mkdir(parents=True, exist_ok=True)
    columns = _pcpr_columns(PAPER_PCPR)
    _write_csv(output / "table_3_stranded_by_line.csv", ("line", *columns), PAPER_MISSES)
    _write_csv(
        output / "table_4_departures_by_interval.csv",
        ("interval_start_s", "interval_end_s", "interval", *columns),
        ((i * INTERVAL_SECONDS, (i + 1) * INTERVAL_SECONDS,
          _interval_name(i * INTERVAL_SECONDS, (i + 1) * INTERVAL_SECONDS), *counts)
         for i, counts in enumerate(PAPER_DEPARTURES)),
    )
    _write_csv(
        output / "table_5_baseline_comparison.csv",
        ("method", "computation_seconds", "mean_wait_s", "affected_passengers",
         "mean_wait_increase_s", "max_wait_increase_s"),
        PAPER_BASELINES,
    )
    _write_csv(output / "figure_14_rail_travel_time.csv", ("pcpr", "mean_rail_travel_s"),
               zip(PAPER_PCPR, PAPER_RAIL_TIME))


def _line_id(name: str) -> str:
    match = re.fullmatch(r"(?:line[ _])?(-?\d+)", str(name), flags=re.IGNORECASE)
    return str(abs(int(match[1]))) if match else str(name)


def _line_platforms(stations: list[str]) -> dict[str, list[int]]:
    platforms = {}
    for index, station in enumerate(stations):
        match = re.fullmatch(r"bs_(-?\d+)_\d+", station)
        if match:
            platforms.setdefault(_line_id(match[1]), []).append(index)
    return platforms


def _line_sort_key(name: str) -> tuple[float, str]:
    return (int(name), "") if name.isdecimal() else (math.inf, name)


def _mean_station_queues(states, station_count: int, interval_count: int) -> np.ndarray:
    sums = np.zeros((interval_count, station_count), dtype=float)
    samples = np.zeros(interval_count, dtype=int)
    for seconds, queues in states:
        interval = seconds // INTERVAL_SECONDS
        sums[interval] += queues
        samples[interval] += 1
    means = np.full_like(sums, np.nan)
    return np.divide(sums, samples[:, None], out=means, where=samples[:, None] != 0)


def _get_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            return None
        raise
    matplotlib.use("Agg")
    from matplotlib import pyplot

    return pyplot


def _plot_grid(plt, count: int):
    columns = min(3, count)
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.5 * rows),
                                squeeze=False, sharey=True, layout="constrained")
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, axes.flat[:count]


def _plot_departures(plt, output: Path, rates: list[int], labels: list[str], departing: dict) -> None:
    figure, axes = _plot_grid(plt, len(rates))
    for axis, rate in zip(axes, rates):
        axis.bar(labels, departing[rate], color="#4695a9")
        axis.set_title(f"PCPR {rate}%")
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.supylabel("Passenger departures")
    figure.savefig(output / "figure_15_departures.png", dpi=160)
    plt.close(figure)


def _plot_travel(plt, output: Path, metrics: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    labels = [f"{row['pcpr']}%" for row in metrics]
    waiting = np.array([row["mean_wait_s"] for row in metrics], dtype=float)
    riding = np.array([row["mean_ride_s"] for row in metrics], dtype=float)
    axis.bar(labels, waiting, label="Platform waiting", color="#4280a2")
    axis.bar(labels, riding, bottom=waiting, label="In-vehicle", color="#bdced7")
    axis.set(xlabel="PCPR", ylabel="Mean time per completed passenger (s)")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend()
    figure.savefig(output / "figure_14_rail_travel_time.png", dpi=160)
    plt.close(figure)


def _plot_queues(plt, output: Path, rates: list[int], labels: list[str], lines: list[str],
                 by_line: dict[int, np.ndarray], unique: bool) -> None:
    figure, axes = _plot_grid(plt, len(rates))
    maximum = max((values[np.isfinite(values)].max(initial=0) for values in by_line.values()), default=0)
    for axis, rate in zip(axes, rates):
        plot = axis.imshow(by_line[rate].T, aspect="auto", cmap="Reds", vmin=0, vmax=max(1, maximum))
        axis.set_title(f"PCPR {rate}%")
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axis.set_yticks(range(len(lines)), [f"Line {line}" for line in lines])
    figure.colorbar(
        plot, ax=list(axes),
        label="Sum of unique waiting passengers by platform" if unique else "Mean number waiting",
    )
    suffix = "line_waiters" if unique else "queue_occupancy"
    figure.savefig(output / f"figure_12_{suffix}.png", dpi=160)
    plt.close(figure)


def _plot_spatial_queues(plt, output: Path, labels: list[str], stations: list[str],
                         station_xy: dict[str, tuple[float, float]], queues: dict[int, np.ndarray]) -> None:
    rates = (0, 100)
    if not all(rate in queues for rate in rates):
        return
    coordinates = np.asarray([station_xy.get(station, (np.nan, np.nan)) for station in stations])
    known = np.isfinite(coordinates).all(axis=1)
    if not known.any():
        return

    # Figure 13 in the paper shows the four 07:00–09:00 intervals.
    labels = labels[:4]
    x, y = coordinates[known].T
    values = {rate: queues[rate][:len(labels), known] for rate in rates}
    maximum = max(1, *(v[np.isfinite(v)].max(initial=0) for v in values.values()))
    figure, axes = plt.subplots(len(labels), len(rates), squeeze=False, sharex=True, sharey=True,
                                figsize=(9, 2.8 * len(labels)), layout="constrained")
    for i, label in enumerate(labels):
        for j, rate in enumerate(rates):
            axis = axes[i, j]
            waiting = values[rate][i]
            order = np.argsort(np.nan_to_num(waiting, nan=-1.0))
            axis.scatter(x, y, s=16, color="#d8dce1", linewidths=0)
            plot = axis.scatter(x[order], y[order], c=waiting[order], s=20, cmap="YlOrRd",
                                vmin=0, vmax=maximum, linewidths=0)
            axis.set_title(f"{label} · PCPR {rate}%")
            axis.set_aspect("equal", adjustable="box")
    figure.colorbar(plot, ax=list(axes.flat), label="Mean platform queue size")
    figure.supxlabel("SUMO network x (m)")
    figure.supylabel("SUMO network y (m)")
    figure.suptitle("Station locations colored by mean platform occupancy")
    figure.savefig(output / "figure_13_spatial_platform_occupancy.png", dpi=160)
    plt.close(figure)


def write_training_report(output: Path, rows: list[dict], sync_interval: int) -> None:
    """Measure Eq. 18 improvement using the frozen reference team's block mean."""
    if not rows or sync_interval < 1:
        raise ValueError("Training reports require history and a positive synchronization interval.")
    output.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: row["episode"])

    blocks = {}
    for row in rows:
        index = (row["episode"] - 1) // sync_interval
        blocks.setdefault(index, []).append(row)
    checkpoints = []
    for block in blocks.values():
        waits = [row["reference_mean_wait_s"] for row in block
                 if row.get("reference_mean_wait_s") is not None and math.isfinite(row["reference_mean_wait_s"])]
        checkpoints.append((block[0]["episode"], block[-1]["episode"], len(waits), fmean(waits) if waits else None))
    baseline = next((checkpoint for checkpoint in checkpoints if checkpoint[3] is not None and checkpoint[3] > 0), None)
    points = [(*checkpoint, 100 * (baseline[3] - checkpoint[3]) / baseline[3]
               if baseline is not None and checkpoint[0] >= baseline[0] and checkpoint[3] is not None else None)
              for checkpoint in checkpoints]
    _write_csv(output / "figure_11_training_convergence.csv",
               ("block_start_episode", "block_end_episode", "measured_episodes", "reference_mean_wait_s", "improvement_pct"),
               points)

    plt = _get_pyplot()
    if plt is None or baseline is None:
        return
    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    episodes = [point[1] for point in points]
    improvements = [point[-1] if point[-1] is not None else np.nan for point in points]
    axis.plot(episodes, improvements, color="#307397", marker="o", markersize=2.5)
    axis.set(xlabel="Training episode at the end of each block", ylabel="Mean waiting time improvement (%)")
    axis.set_title(f"Frozen reference team on the training scenario\nCompared with the block ending at episode {baseline[1]}")
    axis.grid(alpha=0.2)
    figure.savefig(output / "figure_11_training_convergence.png", dpi=160)
    plt.close(figure)


def write_report(
    output: Path,
    metrics: list[dict],
    departures: dict[int, list[int]],
    states: dict[int, list[tuple[int, np.ndarray]]],
    stations: list[str],
    misses: dict[int, dict[str, int]],
    horizon: int,
    *,
    station_interval_counts: dict[int, np.ndarray] | None = None,
    station_xy: dict[str, tuple[float, float]] | None = None,
) -> None:
    """Write aggregate outputs for an evaluation run without exporting rider data.

    Departure and snapshot times are seconds after 07:00. Negative departures
    mark unassigned passengers. Station vectors follow the supplied platform
    order. Optional interval counts contain distinct waiters per 30-minute
    interval and platform. Snapshot counts yield instantaneous queue averages.
    Local SUMO platform coordinates enable the spatial occupancy comparison.
    """
    if not metrics or horizon <= 0:
        raise ValueError("Reports require a positive horizon and evaluated PCPR scenarios.")
    output.mkdir(parents=True, exist_ok=True)
    write_paper_reference(output / "paper_reference")
    metrics = [dict(row) for row in sorted(metrics, key=lambda row: row["pcpr"])]
    for row in metrics:
        if row["mean_wait_s"] is not None and row["mean_ride_s"] is not None:
            row.setdefault("mean_rail_travel_s", row["mean_wait_s"] + row["mean_ride_s"])
    rates = [row["pcpr"] for row in metrics]
    columns = (*METRIC_COLUMNS, *sorted({key for row in metrics for key in row} - set(METRIC_COLUMNS)))
    _write_csv(output / "metrics.csv", columns, ((row.get(key) for key in columns) for row in metrics))

    intervals = [(start, min(start + INTERVAL_SECONDS, horizon))
                 for start in range(0, horizon, INTERVAL_SECONDS)]
    labels = [_interval_name(start, end) for start, end in intervals]
    departing = {}
    for rate in rates:
        times = np.asarray(departures[rate], dtype=np.int64)
        eligible = times[(0 <= times) & (times < horizon)]
        departing[rate] = np.bincount(eligible // INTERVAL_SECONDS, minlength=len(intervals))
    _write_csv(
        output / "table_4_departures_by_interval.csv",
        ("interval_start_s", "interval_end_s", "interval", *_pcpr_columns(rates)),
        ((start, end, labels[i], *(departing[rate][i] for rate in rates))
         for i, (start, end) in enumerate(intervals)),
    )

    platforms = _line_platforms(stations)
    by_line = {}
    for rate in rates:
        by_line[rate] = Counter()
        for line, count in misses.get(rate, {}).items():
            by_line[rate][_line_id(line)] += count
    service_lines = set(platforms).union(*(counts.keys() for counts in by_line.values()))
    _write_csv(
        output / "table_3_missed_boardings_by_line.csv", ("line", *_pcpr_columns(rates)),
        ((line, *(by_line[rate][line] for rate in rates)) for line in sorted(service_lines, key=_line_sort_key)),
    )

    mean_queues = {
        rate: _mean_station_queues(
            ((seconds, counts) for seconds, counts in states.get(rate, ()) if 0 <= seconds < horizon),
            len(stations), len(intervals),
        ) for rate in rates
    }
    unique = station_interval_counts is not None
    station_values = station_interval_counts if unique else mean_queues
    metric = "unique_waiting_passengers" if unique else "mean_queue_size"
    _write_csv(
        output / f"station_{metric}.csv", ("pcpr", "station", "interval", metric),
        ((rate, station, label, station_values[rate][i, j])
         for rate in rates for i, label in enumerate(labels) for j, station in enumerate(stations)),
    )
    plot_lines = sorted(platforms, key=_line_sort_key)
    if plot_lines:
        line_values = {
            rate: np.stack([station_values[rate][:, platforms[line]].sum(axis=1) for line in plot_lines], axis=1)
            for rate in rates
        }
        _write_csv(
            output / f"line_{metric}.csv", ("pcpr", "line", "interval", metric),
            ((rate, line, label, line_values[rate][i, j])
             for rate in rates for i, label in enumerate(labels) for j, line in enumerate(plot_lines)),
        )

    plt = _get_pyplot()
    if plt is None:
        return
    _plot_departures(plt, output, rates, labels, departing)
    _plot_travel(plt, output, metrics)
    if plot_lines:
        _plot_queues(plt, output, rates, labels, plot_lines, line_values, unique)
    if station_xy and stations:
        _plot_spatial_queues(plt, output, labels, stations, station_xy, mean_queues)
