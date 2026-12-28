"""Training and evaluation for the Shenzhen SUMO scenario."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from math import fsum
from pathlib import Path
from shutil import copy2
from time import perf_counter

import numpy as np
import torch

from .baselines import BaselineFeedback, optimize_departures
from .policy import DHGNNPolicy, normalized_returns, reinforce_loss
from .settings import PolicySettings, SelfPlaySettings
from .simulation import Run, ShenzhenSimulation, Snapshot

SELF_PLAY_VERSION = 5


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def waiting_costs(run: Run, unfinished_wait: float) -> np.ndarray:
    return np.where(run.completed, run.waits, unfinished_wait)


def metrics(run: Run, unfinished_wait: float) -> dict:
    return {
        "population": len(run.departures), "departed": int((run.departures >= 0).sum()),
        "completed": int(run.completed.sum()), "mean_wait_s": mean(run.waits),
        "stranded_passengers": len(set().union(*run.stranded_by_line.values())),
        "mean_wait_with_penalty_s": float(waiting_costs(run, unfinished_wait).mean()),
        "mean_ride_s": mean(run.rides), "mean_travel_s": mean(run.travel),
        "policy_seconds": run.policy_seconds,
    }


def paired_waits(baseline: Run, guided: Run) -> dict:
    comparable = np.isfinite(baseline.waits) & np.isfinite(guided.waits)
    difference = guided.waits[comparable] - baseline.waits[comparable]
    increases = difference[difference > 0]
    return {
        "paired_completed": int(comparable.sum()),
        "affected_count": len(increases),
        "mean_increase_s": float(increases.mean()) if increases.size else None,
        "max_increase_s": float(increases.max()) if increases.size else None,
    }


def write_passengers(sim: ShenzhenSimulation, run: Run, path: Path, guided: np.ndarray,
                     unfinished_wait: float) -> None:
    guided_mask = np.zeros(len(sim.passengers), dtype=bool)
    guided_mask[guided] = True
    costs = waiting_costs(run, unfinished_wait)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "original_departure_s", "departure_s", "guided", "completed",
                         "wait_s", "in_vehicle_s", "total_s", "wait_with_penalty_s"])
        for i, p in enumerate(sim.passengers):
            writer.writerow([p.id, p.original_departure, run.departures[i], int(guided_mask[i]),
                             int(run.completed[i]), run.waits[i], run.rides[i], run.travel[i], costs[i]])


class PolicyObservations:
    def __init__(self, sim: ShenzhenSimulation, device: torch.device, batch_size: int):
        self.device = device
        self.batch_size = batch_size
        self.edges = self.tensor(sim.edge_index)
        self.origins = self.tensor(sim.origin)
        self.destinations = self.tensor(sim.destination)
        self.trip_times = self.tensor(sim.estimated_trip)
        self.origin_services = self.tensor(sim.origin_services)

    def tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(values, device=self.device)

    def encode(self, model: DHGNNPolicy, state: Snapshot) -> torch.Tensor:
        return model.encode_stations(self.tensor(state.station_features), self.edges,
                                     self.tensor(state.edge_load))

    def logits(self, model: DHGNNPolicy, station_embeddings: torch.Tensor, state: Snapshot,
               now: int, indices: np.ndarray) -> torch.Tensor:
        ids = self.tensor(indices)
        return model.departure_logits(
            station_embeddings, self.origins[ids], self.destinations[ids], self.trip_times[ids],
            now, self.tensor(state.next_train)[self.origin_services[ids]],
        )

    @torch.no_grad()
    def actions(self, model: DHGNNPolicy, state: Snapshot, now: int, indices: np.ndarray,
                generator: torch.Generator, greedy: bool = False) -> np.ndarray:
        results = np.empty(len(indices), dtype=np.uint8)
        if not len(indices):
            return results
        stations = self.encode(model, state)
        for start in range(0, len(indices), self.batch_size):
            stop = start + self.batch_size
            logits = self.logits(model, stations, state, now, indices[start:stop])
            action = logits.argmax(dim=1) if greedy else torch.multinomial(
                logits.softmax(dim=1), 1, generator=generator).flatten()
            results[start:stop] = action.cpu().numpy()
        return results


def _fingerprint(sim: ShenzhenSimulation) -> dict:
    hashes = {}
    for name, path in (("network", sim.network), ("additional", sim.additional),
                       ("services", sim.service_file)):
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    digest = hashlib.sha256()
    for p in sim.passengers:
        digest.update(repr(p).encode())
        digest.update(b"\n")
    hashes["passengers"] = digest.hexdigest()
    return {"sha256": hashes, "horizon": sim.horizon, "access_seconds": sim.access_seconds,
            "step_seconds": sim.step_seconds, "decision_interval": sim.decision_interval,
            "transfer_estimate_seconds": sim.transfer_estimate_seconds}


def _remove_run_xml(sim: ShenzhenSimulation, label: str) -> None:
    for filename in ("tripinfo.xml", "stops.xml"):
        (sim.work_dir / label / filename).unlink(missing_ok=True)


def train(sim: ShenzhenSimulation, output: Path, seed: int, policy: PolicySettings,
          parameters: SelfPlaySettings, device: torch.device,
          *, resume: bool = False, keep_simulation: bool = False) -> Path:
    population = len(sim.passengers)
    if population < 2:
        raise ValueError("Self-play requires at least two passengers.")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    if checkpoint.exists() and not resume:
        raise ValueError(f"{checkpoint} already exists. Use --resume or another output directory.")
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    torch.manual_seed(seed)
    policy_config = asdict(policy)
    model = DHGNNPolicy(**policy_config, horizon_seconds=sim.horizon).to(device)
    reference = DHGNNPolicy(**policy_config, horizon_seconds=sim.horizon).to(device)
    reference.eval().requires_grad_(False)
    reference.load_state_dict(model.state_dict())
    observations = PolicyObservations(sim, device, parameters.decision_batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=parameters.lr_step_episodes, gamma=parameters.lr_decay_factor)
    fingerprint = _fingerprint(sim)
    # Resuming to a higher episode limit does not change the algorithm.
    self_play_config = asdict(parameters)
    del self_play_config["episodes"]
    algorithm = {"version": SELF_PLAY_VERSION, "policy": policy_config, "self_play": self_play_config}
    rows = []
    if resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state.get("algorithm") != algorithm:
            raise ValueError("Resume requires a checkpoint with the same policy and self-play settings.")
        if state["dataset"] != fingerprint or state["seed"] != seed:
            raise ValueError("Resume requires identical SUMO inputs, timing parameters and seed.")
        model.load_state_dict(state["model"])
        reference.load_state_dict(state["reference"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rows = state["history"]

    for episode in range(len(rows) + 1, parameters.episodes + 1):
        episode_seed = (seed + episode) % (2**31)
        rng = np.random.default_rng(episode_seed)
        active_random = torch.Generator(device=device).manual_seed(2 * episode_seed)
        reference_random = torch.Generator(device=device).manual_seed(2 * episode_seed + 1)
        permutation = rng.permutation(population)
        half = population // 2
        a, b = permutation[:half], permutation[half:2 * half]
        a_rank = np.full(population, -1, dtype=np.int64)
        a_rank[a] = np.arange(half)
        deferrals = np.zeros(half, dtype=np.int64)
        trajectory = []

        def decide(now: int, state: Snapshot, ids: np.ndarray) -> np.ndarray:
            active = a_rank[ids] >= 0
            actions = np.empty(len(ids), dtype=np.uint8)
            actions[active] = observations.actions(model, state, now, ids[active], active_random)
            actions[~active] = observations.actions(reference, state, now, ids[~active], reference_random)
            deferrals[a_rank[ids[active]]] += 1 - actions[active]
            if active.any():
                trajectory.append((now, state, ids[active].astype(np.int32), actions[active]))
            return actions

        label = f"episode_{episode:04d}" if keep_simulation else "training_episode"
        run = sim.run(label, episode_seed, guided=permutation[:2 * half], decide=decide)
        advantage, score = normalized_returns(
            observations.tensor(run.waits[a]), observations.tensor(run.waits[b]),
            observations.tensor(deferrals), deferral_penalty=parameters.deferral_penalty,
            individual_weight=parameters.individual_reward_weight, epsilon=parameters.epsilon,
            unfinished_wait=parameters.unfinished_wait_seconds,
        )
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        # Recompute each step so a full episode need not retain a gradient graph.
        for now, state, ids, actions in trajectory:
            for start in range(0, len(ids), parameters.decision_batch_size):
                stop = start + parameters.decision_batch_size
                stations = observations.encode(model, state)
                logits = observations.logits(model, stations, state, now, ids[start:stop])
                loss = reinforce_loss(logits, observations.tensor(actions[start:stop]).long(),
                                      advantage[observations.tensor(a_rank[ids[start:stop]])])
                loss.backward()
                loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.encoder_parameters(), parameters.encoder_grad_clip)
        torch.nn.utils.clip_grad_norm_(model.decision_parameters(), parameters.policy_grad_clip)
        optimizer.step()
        scheduler.step()
        synchronized = episode % parameters.sync_interval == 0
        if synchronized:
            reference.load_state_dict(model.state_dict())
        row = {
            "episode": episode, "loss": float(loss_sum), "team_score": float(score),
            "active_mean_wait_s": mean(run.waits[a]), "reference_mean_wait_s": mean(run.waits[b]),
            "completed": int(run.completed.sum()), "learning_rate": scheduler.get_last_lr()[0],
            "reference_synchronized": synchronized,
        }
        rows.append(row)
        state = {"model": model.state_dict(), "reference": reference.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "history": rows, "seed": seed, "dataset": fingerprint, "algorithm": algorithm}
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint)
        write_csv(output / "training.csv", rows)
        if not keep_simulation:
            _remove_run_xml(sim, label)
        print(f"Episode {episode}/{parameters.episodes}: {json.dumps(row)}", flush=True)
    from .reports import write_training_report

    write_training_report(output, rows, parameters.sync_interval)
    return checkpoint


def evaluate(sim: ShenzhenSimulation, output: Path, seed: int, device: torch.device,
             ratios: tuple[int, ...], checkpoint: Path | None, policy: PolicySettings, batch_size: int,
             unfinished_wait: float, *, greedy: bool = False,
             write_individual: bool = False) -> list[dict]:
    from .reports import write_report

    observations = PolicyObservations(sim, device, batch_size)
    model = None
    if any(ratios):
        if checkpoint is None:
            raise ValueError("A trained --checkpoint is required for PCPR greater than zero.")
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        algorithm = state.get("algorithm", {})
        if algorithm.get("version") != SELF_PLAY_VERSION:
            raise ValueError("Evaluation requires a checkpoint trained with the current policy architecture.")
        if state["dataset"]["horizon"] != sim.horizon:
            raise ValueError("Evaluation and training horizons must match.")
        if algorithm["policy"] != asdict(policy):
            raise ValueError("Use the policy configuration that was used to train the checkpoint.")
        model = DHGNNPolicy(**asdict(policy), horizon_seconds=sim.horizon).to(device).eval()
        model.load_state_dict(state["model"])
    permutation = np.random.default_rng(seed).permutation(len(sim.passengers))
    rows, departures, states, stranded, interval_counts = [], {}, {}, {}, {}
    unguided = None
    for ratio in sorted(set(ratios)):
        generator = torch.Generator(device=device).manual_seed(seed)

        def decide(now: int, state: Snapshot, ids: np.ndarray) -> np.ndarray:
            return observations.actions(model, state, now, ids, generator, greedy)

        guided = permutation[:round(len(permutation) * ratio / 100)]
        label = f"pcpr_{ratio:03d}"
        run = sim.run(label, seed, guided=guided, decide=decide)
        if ratio == 0:
            unguided = run
        row = {"pcpr": ratio, **metrics(run, unfinished_wait)}
        if unguided is not None:
            row.update(paired_waits(unguided, run))
        rows.append(row)
        departures[ratio] = run.departures.tolist()
        states[ratio] = run.station_waiting
        stranded[ratio] = run.stranded_by_line
        interval_counts[ratio] = run.station_interval_counts
        if write_individual:
            write_passengers(sim, run, output / f"{label}_passengers.csv", guided, unfinished_wait)
        print(json.dumps(row), flush=True)
    write_report(output, rows, departures, states, sim.stations, stranded, sim.horizon,
                 station_interval_counts=interval_counts, station_xy=sim.station_xy)
    return rows


def evaluate_baseline(sim: ShenzhenSimulation, output: Path, seed: int, method: str,
                      iterations: int | None, candidate_window: int | None, unfinished_wait: float) -> dict:
    from .baseline_feedback import build_forecaster

    # Match the policy's decision grid, with an optional per-passenger limit.
    interval = sim.decision_interval
    if candidate_window is None:
        candidates = [range(0, sim.horizon, interval)] * len(sim.original)
    else:
        candidates = [
            range(max(0, ((t - candidate_window + interval - 1) // interval) * interval),
                  min(sim.horizon, t + candidate_window + 1), interval)
            for t in sim.original
        ]

    initial = best_run = None
    best_cost = float("inf")
    sumo_seconds = feedback_seconds = 0.0
    selected_work = sim.work_dir / f"baseline_{method}"

    def keep_replay(source: Path) -> None:
        selected_work.mkdir(parents=True, exist_ok=True)
        for name in ("tripinfo.xml", "stops.xml", "sumo.log", "sumo-errors.log"):
            artifact = source / name
            if artifact.is_file():
                copy2(artifact, selected_work / name)

    def evaluate_plan(times: list[int]) -> BaselineFeedback:
        nonlocal initial, best_run, best_cost, sumo_seconds, feedback_seconds
        label = "baseline_unguided" if initial is None else "baseline_candidate"
        work = sim.work_dir / label
        started = perf_counter()
        run = sim.run(label, seed, departure_plan=times, sample_state=False)
        sumo_seconds += perf_counter() - started

        started = perf_counter()
        costs = waiting_costs(run, unfinished_wait)
        forecaster = build_forecaster(sim, work, unfinished_wait)
        if initial is None:
            initial = run
        total = fsum(costs)
        if total < best_cost:
            best_cost, best_run = total, run
            if run is not initial:
                keep_replay(work)
        feedback_seconds += perf_counter() - started
        return BaselineFeedback(costs, forecaster.estimate)

    start = perf_counter()
    result = optimize_departures(method, sim.original.tolist(), candidates, evaluate_plan,
                                 seed=seed, max_iterations=iterations)
    assert initial is not None and best_run is not None
    if best_run is initial:
        keep_replay(sim.work_dir / "baseline_unguided")
    elapsed = perf_counter() - start
    row = {"method": method, "compute_seconds": elapsed, "evaluations": result.evaluations,
           "sumo_seconds": sumo_seconds, "feedback_seconds": feedback_seconds,
           "objective": result.objective, **metrics(best_run, unfinished_wait), **paired_waits(initial, best_run)}
    write_csv(output / "baseline_metrics.csv", [row])
    write_csv(output / "baseline_iterations.csv",
              [{"iteration": i, "best_cost": cost} for i, cost in enumerate(result.history)])
    print(json.dumps(row), flush=True)
    return row
