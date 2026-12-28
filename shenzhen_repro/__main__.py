"""Command-line entry point for input preparation and experiment runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .assets import prepare_inputs
from .settings import load_settings


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def percent(raw: str) -> int:
    value = nonnegative_int(raw)
    if value > 100:
        raise argparse.ArgumentTypeError("expected a percentage between 0 and 100")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", choices=("demo", "synthetic", "fixed"), default="fixed")
    common.add_argument("--config", type=Path, help="TOML overrides for the bundled Shenzhen paper settings")
    common.add_argument("--network", type=Path)
    common.add_argument("--additional", type=Path)
    common.add_argument("--routes", type=Path, help="Fixed SUMO passenger routes or synthetic itinerary templates")
    common.add_argument("--timetable", type=Path, help="SUMO XML with fixed stop arrivals and departures")
    common.add_argument("--population", type=positive_int, default=7400, help="Synthetic or demo population")
    common.add_argument("--seed", type=nonnegative_int, default=42,
                        help="Seed for policy sampling, SUMO and synthetic demand generation")
    common.add_argument("--horizon", type=positive_int, help="Override the configured simulation horizon in seconds")
    common.add_argument("--access-seconds", type=positive_int, help="Override the configured access walk in seconds")
    common.add_argument("--output", type=Path, required=True)
    commands.add_parser("prepare", parents=[common], help="Prepare and hash SUMO inputs")
    training = commands.add_parser("train", parents=[common], help="Train the DHGNN with self-play")
    training.add_argument("--episodes", type=positive_int, help="Override the configured total training episodes")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--keep-simulation", action="store_true", help="Keep raw SUMO output for every episode")
    evaluation = commands.add_parser("evaluate", parents=[common], help="Evaluate one or more PCPR scenarios")
    evaluation.add_argument("--checkpoint", type=Path)
    evaluation.add_argument("--pcpr", type=percent, nargs="+", help="Override the configured PCPR percentages")
    evaluation.add_argument("--greedy", action="store_true", help="Choose the most probable action")
    evaluation.add_argument("--write-individual", action="store_true", help="Write per-passenger metrics as CSV")
    baseline = commands.add_parser("baseline", parents=[common], help="Run a fixed-route schedule comparator")
    baseline.add_argument("--method", choices=("a-so", "msa", "ce", "a2"), required=True)
    baseline.add_argument("--max-iterations", type=positive_int)
    baseline.add_argument("--candidate-window", type=nonnegative_int,
                          help="Optionally limit the search to this many seconds on either side of "
                               "each original departure (default: entire simulation horizon)")
    for command in (training, evaluation, baseline):
        command.add_argument("--device", default="auto", help="auto, cpu, cuda, or a PyTorch device")
        command.add_argument("--threads", type=positive_int, default=1, help="PyTorch CPU threads")
    args = parser.parse_args()
    try:
        execute(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


def execute(args: argparse.Namespace) -> None:
    if args.seed >= 2**31:
        raise ValueError("Seed must be less than 2147483648 for SUMO.")
    settings = load_settings(args.config)
    simulation = replace(settings.simulation,
                         horizon_seconds=args.horizon or settings.simulation.horizon_seconds,
                         access_seconds=args.access_seconds or settings.simulation.access_seconds)
    settings = replace(settings, simulation=simulation)
    if args.command == "train" and args.episodes is not None:
        settings = replace(settings, self_play=replace(settings.self_play, episodes=args.episodes))
    if args.command == "evaluate" and args.pcpr is not None:
        settings = replace(settings, evaluation=replace(settings.evaluation, pcpr_percent=tuple(args.pcpr)))
    ratios = settings.evaluation.pcpr_percent
    output = args.output.resolve()
    if args.command == "evaluate" and any(ratios) and args.checkpoint is None:
        raise ValueError("Pass --checkpoint for PCPR greater than zero, or use --pcpr 0.")
    inputs = prepare_inputs(output / "inputs", profile=args.profile, network=args.network,
                            additional=args.additional, routes=args.routes, timetable=args.timetable,
                            population=args.population, seed=args.seed, horizon=simulation.horizon_seconds,
                            walking_seconds=simulation.access_seconds)
    resolved = {"command": args.command, "profile": args.profile, "seed": args.seed, **asdict(settings)}
    if args.command == "baseline":
        resolved["candidate_window_seconds"] = args.candidate_window
    manifest = output / "experiment_settings.json"
    print(f"{inputs.profile}: {inputs.population:,} passengers, {inputs.service_count} service definitions", flush=True)
    if args.command == "prepare":
        manifest.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
        print(output / "inputs" / "inputs.json")
        return

    import torch

    from .experiment import evaluate, evaluate_baseline, train
    from .simulation import ShenzhenSimulation

    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    sim = ShenzhenSimulation(inputs.network, inputs.additional, inputs.routes, output / "sumo",
                             inputs.horizon, inputs.walking_seconds, simulation.decision_interval_seconds,
                             step_seconds=simulation.step_seconds,
                             transfer_estimate_seconds=simulation.transfer_estimate_seconds,
                             strict_timetable=inputs.profile == "fixed")
    if args.command == "train":
        print(train(sim, output, args.seed, settings.policy, settings.self_play, device,
                    resume=args.resume, keep_simulation=args.keep_simulation))
    elif args.command == "evaluate":
        evaluate(sim, output, args.seed, device, ratios, args.checkpoint, settings.policy,
                 settings.self_play.decision_batch_size, settings.self_play.unfinished_wait_seconds,
                 greedy=args.greedy, write_individual=args.write_individual)
    else:
        evaluate_baseline(sim, output, args.seed, args.method, args.max_iterations, args.candidate_window,
                          settings.self_play.unfinished_wait_seconds)
    manifest.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
