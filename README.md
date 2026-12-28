# Shenzhen Metro departure-time guidance

Companion code for the Shenzhen Metro case study (Section 5.3) in *Cooperative Travel Guidance for Passenger Departure Times in Urban Rail Transit Based on Heterogeneous Graph and Multi-Agent Reinforcement Learning* by Xi et al. The package provides a SUMO simulation, a dynamic heterogeneous graph policy, self-play REINFORCE training, evaluation at different passenger control penetration rates (PCPR), and fixed-route comparison tools.

The public quick start uses a fictional network, passengers, and timetable to demonstrate the workflow. Running the paper's synthetic three-line experiment (Section 5.2) through the `fixed` profile requires its own network, stops, passenger routes, and timetable. The full Shenzhen case uses restricted AFC origin–destination (OD) records and the operating timetable for 4 December 2017. See [Data availability](DATA_AVAILABILITY.md) for the available files, access status, and input format.

See [CITATION.cff](CITATION.cff) for author and citation information and [LICENSE](LICENSE) for the MIT license.

## Installation

Install Python 3.11 or later and [Eclipse SUMO 1.23.1](https://eclipse.dev/sumo/). Put `sumo` on `PATH` or set `SUMO_HOME` to the SUMO installation directory. If another SUMO 1.2x release is installed, align the `sumolib` and `traci` versions in `pyproject.toml` with the local SUMO version. The `demo` profile also needs `netconvert` from the same installation. The quick start runs on CPU. For GPU training, install a CUDA-enabled PyTorch build. The default `--device auto` selects CUDA when available.

The quick start was tested on Windows with Python 3.14.5, SUMO 1.23.1, and PyTorch 2.9.1 on CPU. Runtime for the full Shenzhen case depends on passenger volume, the number of training episodes, and the number of simulation replays.

Run from the repository root. Activate the virtual environment using the command for your shell.

```shell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```sh
source .venv/bin/activate
```

```shell
python -m pip install -e .
```

## Quick start with synthetic fixed inputs

The files under [`examples/fixed/`](examples/fixed/) exercise the same `fixed` input path as the Shenzhen case. They specify each passenger's original departure and itinerary and each train's scheduled stop times. The [example configuration](examples/fixed/config.toml) sets a short simulation horizon, one training episode, and evaluation at 0% and 100% PCPR.

Run these commands from the repository root. Use a fresh training output directory for each new run.

```shell
python -m shenzhen_repro prepare --profile fixed --config examples/fixed/config.toml --network examples/fixed/network.net.xml --additional examples/fixed/stops.add.xml --routes examples/fixed/passengers.rou.xml --timetable examples/fixed/timetable.rou.xml --output runs/fixed-example/prepare
python -m shenzhen_repro train --profile fixed --config examples/fixed/config.toml --network examples/fixed/network.net.xml --additional examples/fixed/stops.add.xml --routes examples/fixed/passengers.rou.xml --timetable examples/fixed/timetable.rou.xml --device cpu --output runs/fixed-example/train
python -m shenzhen_repro evaluate --profile fixed --config examples/fixed/config.toml --network examples/fixed/network.net.xml --additional examples/fixed/stops.add.xml --routes examples/fixed/passengers.rou.xml --timetable examples/fixed/timetable.rou.xml --device cpu --checkpoint runs/fixed-example/train/checkpoint.pt --output runs/fixed-example/evaluate
```

Preparation produces `runs/fixed-example/prepare/inputs/inputs.json` and reports six passengers and twelve scheduled trains. Training writes `runs/fixed-example/train/checkpoint.pt` and `training.csv`. Evaluation writes `runs/fixed-example/evaluate/metrics.csv` with one row per PCPR setting, plus departure counts, stranded-passenger counts, and plots. In the CPU verification run with the default seed of `42`, both rows reported six completed trips.

## Shenzhen case with authorized inputs

The `fixed` profile is the default. It uses the bundled [Shenzhen network](shenzhen_repro/network/true_line.net.xml) and [stop definitions](shenzhen_repro/network/true_line.add.xml) when `--network` and `--additional` are omitted. Use compatible stop, line, and route IDs in both input XML files.

Place your authorized input files under `data/` or provide their paths explicitly.

```shell
python -m shenzhen_repro prepare --profile fixed --routes data/shenzhen_od.rou.xml --timetable data/shenzhen_timetable.rou.xml --output runs/shenzhen/prepare
python -m shenzhen_repro train --profile fixed --routes data/shenzhen_od.rou.xml --timetable data/shenzhen_timetable.rou.xml --output runs/shenzhen/train
python -m shenzhen_repro evaluate --profile fixed --routes data/shenzhen_od.rou.xml --timetable data/shenzhen_timetable.rou.xml --checkpoint runs/shenzhen/train/checkpoint.pt --output runs/shenzhen/evaluate
```

The [Shenzhen preset](shenzhen_repro/shenzhen-paper.toml) describes the case-study settings. Use `--config` to override selected TOML values. `--episodes`, `--pcpr`, `--horizon`, and `--access-seconds` take precedence when supplied for the relevant command. `--seed` controls the self-play split, policy sampling, and SUMO randomness. The `fixed` profile uses the provided passenger list without resampling.

| Setting | Shenzhen preset |
| --- | --- |
| Lines | 1, 2, 3, 4, 5, 7, 9, and 11 |
| Time window | 07:00–09:30, or 9,000 seconds |
| Simulation step and decision interval | 1 second and 60 seconds |
| Access and transfers | 240 seconds to the station, with transfer walks simulated by SUMO |
| PCPR | 0%, 20%, 40%, 60%, 80%, and 100% |
| Self-play | 1,500 episodes with two equal-sized teams and reference synchronization every 20 episodes |
| Optimization | Adam at `3e-4`, multiplied by `0.9` every 200 episodes, with encoder and policy gradient clips of `1.0` and `0.5` |
| Reward | `0.01` per deferral, individual weight `0.5`, and stability constant `1e-8` |

`demo` creates a miniature network and generates demand. `synthetic` generates itineraries on the bundled Shenzhen topology. Both profiles sample departure times uniformly across the scenario window. The default surrogate timetable for `synthetic` uses a 300-second headway, a capacity of 50 passengers per train, and a dwell time of 35 seconds. The public quick start above selects `fixed` with explicit synthetic XML inputs.

## Outputs and metric definitions

- `experiment_settings.json` records the resolved settings. `inputs/inputs.json` records input paths, source types, passenger and service counts, and SHA-256 hashes.
- `mean_wait_s` measures station waiting time among completed trips. `mean_wait_with_penalty_s` averages over all passengers and applies the configured unfinished-trip cost, 9,000 seconds in the Shenzhen preset. `--write-individual` exports individual metrics. Paired waiting-time increases use passengers who completed both the unguided and guided trips.
- `mean_rail_travel_s` adds station waiting and in-vehicle time for completed trips. `mean_travel_s` measures elapsed time from departure to arrival, including access and transfer walks.
- A stranded passenger is someone who is left waiting at least once when a full train serving their downstream stop departs. `table_3_stranded_passengers_by_line.csv` counts each affected passenger once per line across both directions. The `stranded_passengers` column in `metrics.csv` counts each affected passenger once across the whole network. A passenger affected on multiple lines contributes to each of those line counts and once to the network total.
- Evaluation tables and figures are generated from the current run.

During self-play, guided passengers enter the candidate pool at the start of the simulation. The policy uses station queues, segment load rates, OD information, and the next scheduled train arrival. The encoder uses 32 channels for graph messages and 4 channels for each embedding. The Shenzhen preset uses 116 seconds per transfer in the estimated trip-time feature. SUMO computes the transfer walks during simulation.

The teams share a SUMO run and compare passengers by waiting-time rank at the end of each episode. The trainer first standardizes the per-passenger returns, which combine the weighted individual reward and deferral penalties. It then adds the shared team score to each standardized return and uses the resulting values in the REINFORCE update of the active policy. The team score is also recorded separately. The training report summarizes the frozen reference team's mean wait over each synchronization block.

## Fixed-route comparators

`baseline` runs the A-SO, MSA, CE, or A2 comparison on the policy's decision grid across the full simulation horizon by default. With the Shenzhen preset, the study window is 07:00–09:30 and one-minute candidate slots run from 07:00 through 09:29. Each passenger's original departure also remains feasible. Set `--candidate-window` to limit alternatives to a specified number of seconds on either side of the original departure. The run records that limit in `experiment_settings.json` as `candidate_window_seconds`, with `null` indicating the full horizon.

The first SUMO replay uses the original departures. Each optimization round uses the latest replay's train arrival and departure times, remaining seats, and observed transfer walks to score each passenger's candidate departures offline. A rider can reuse their seat on a train they boarded in that replay if the new departure still reaches it in time. The optimizer submits one combined departure plan to SUMO when the round changes the plan. The resulting trace supplies the next round's inputs, and the lowest-cost observed replay supplies the final metrics.

A-SO adjusts the share of ranked recommendations among 25%, 50%, and 100% across rounds using the observed cost. MSA applies a shrinking fraction of recommendations, CE scores sampled plans offline, and A2 applies the improving individual recommendations. `evaluations` counts full SUMO replays, including the original plan. `compute_seconds` measures total elapsed time, with `sumo_seconds` and `feedback_seconds` reported separately.

This short A2 example uses the same fictional inputs as the quick start and sets a narrower search window.

```shell
python -m shenzhen_repro baseline --profile fixed --config examples/fixed/config.toml --network examples/fixed/network.net.xml --additional examples/fixed/stops.add.xml --routes examples/fixed/passengers.rou.xml --timetable examples/fixed/timetable.rou.xml --method a2 --max-iterations 1 --candidate-window 60 --output runs/fixed-example/a2
```

Exact SO solves a separately supplied JSON problem with enumerated passenger itineraries, costs, and train-segment capacities. Its command line checks that every supplied departure is within the Shenzhen study window by default, in seconds from 07:00 and strictly below 9,000. Use `--horizon` to match a different simulation horizon. To compare over the full study window, enumerate feasible itineraries across that window using the authorized OD and timetable inputs.

```shell
python -m pip install -e ".[exact]"
python -m shenzhen_repro.exact_so problem.json --output solution.json
```

A minimal `problem.json` contains one passenger and one segment.

```json
{
  "segment_capacities": {"train_A:0": 1},
  "passengers": [
    {"id": "p1", "itineraries": [
      {"departure": 60, "segments": ["train_A:0"], "cost": 12.5}
    ]}
  ]
}
```
