"""Dynamic heterogeneous graph policy and self-play REINFORCE objective."""

from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F


class DHGNNPolicy(nn.Module):
    """Map station, passenger and schedule state to defer/depart logits.

    Station indices refer to a fixed ordering of the experiment network. The
    two station features are the current and historical maximum queue sizes.
    Each directed edge's attribute is its train load ratio, with 1 indicating
    unavailable service. Input indices, counts and times use their raw values.
    """

    def __init__(self, hidden_dim: int = 32, *, embedding_dim: int = 4, horizon_seconds: int = 9000) -> None:
        super().__init__()
        if min(hidden_dim, embedding_dim, horizon_seconds) <= 0:
            raise ValueError("Hidden dimension, embedding dimension and simulation horizon must be positive.")
        self.horizon_seconds = horizon_seconds
        self.edge_projection = nn.Linear(3, hidden_dim)
        self.station_projection = nn.Linear(2 + hidden_dim, embedding_dim)
        self.passenger_projection = nn.Linear(3 + 2 * embedding_dim, embedding_dim)
        self.schedule_projection = nn.Linear(2, embedding_dim)
        self.action_projection = nn.Linear(2 * embedding_dim, 2)

    def encode_stations(
        self, station_features: torch.Tensor, edge_index: torch.Tensor, edge_load: torch.Tensor
    ) -> torch.Tensor:
        """Apply the directed, edge-conditioned graph convolution in Eqs. (7)–(9)."""
        source, destination = edge_index
        edge_features = torch.cat((station_features[source], edge_load.reshape(-1, 1)), dim=1)
        messages = self.edge_projection(edge_features).relu()
        incoming = messages.new_zeros((station_features.shape[0], messages.shape[1]))
        # Eq. (8) sums messages over the upstream neighbors of each station.
        incoming.index_add_(0, destination, messages)
        return self.station_projection(torch.cat((station_features, incoming), dim=1)).relu()

    def encode_observation(
        self,
        station_embeddings: torch.Tensor,
        origins: torch.Tensor,
        destinations: torch.Tensor,
        estimated_trip_seconds: torch.Tensor,
        decision_seconds: torch.Tensor | float,
        next_train_seconds: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse the passenger graph and schedule embeddings in Eqs. (1), (10)–(12).

        Decision and train arrival times are absolute seconds from the scenario
        start. A non-finite train arrival represents unavailable service and
        is encoded at the end of the study horizon by default.
        """
        passenger_features = torch.stack(
            (
                origins.to(station_embeddings),
                destinations.to(station_embeddings),
                estimated_trip_seconds.to(station_embeddings),
            ),
            dim=1,
        )
        # The OD indices encode each passenger's two station links in the DHG.
        passenger_inputs = torch.cat(
            (passenger_features, station_embeddings[origins], station_embeddings[destinations]), dim=1
        )
        passenger_embedding = self.passenger_projection(passenger_inputs).relu()

        arrivals = next_train_seconds.to(station_embeddings)
        arrivals = torch.where(torch.isfinite(arrivals), arrivals, self.horizon_seconds)
        decisions = torch.as_tensor(
            decision_seconds, dtype=arrivals.dtype, device=arrivals.device
        ).expand_as(arrivals)
        schedule_features = torch.stack((decisions, arrivals), dim=1)
        schedule_embedding = self.schedule_projection(schedule_features).relu()
        return torch.cat((passenger_embedding, schedule_embedding), dim=1)

    def departure_logits(
        self,
        station_embeddings: torch.Tensor,
        origins: torch.Tensor,
        destinations: torch.Tensor,
        estimated_trip_seconds: torch.Tensor,
        decision_seconds: torch.Tensor | float,
        next_train_seconds: torch.Tensor,
    ) -> torch.Tensor:
        """Return one logit row per passenger with actions 0 (defer) and 1 (depart)."""
        observation = self.encode_observation(
            station_embeddings,
            origins,
            destinations,
            estimated_trip_seconds,
            decision_seconds,
            next_train_seconds,
        )
        return self.action_projection(observation)

    def forward(
        self,
        station_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_load: torch.Tensor,
        origins: torch.Tensor,
        destinations: torch.Tensor,
        estimated_trip_seconds: torch.Tensor,
        decision_seconds: torch.Tensor | float,
        next_train_seconds: torch.Tensor,
    ) -> torch.Tensor:
        station_embeddings = self.encode_stations(station_features, edge_index, edge_load)
        return self.departure_logits(
            station_embeddings,
            origins,
            destinations,
            estimated_trip_seconds,
            decision_seconds,
            next_train_seconds,
        )

    def encoder_parameters(self):
        return chain(
            self.edge_projection.parameters(),
            self.station_projection.parameters(),
            self.passenger_projection.parameters(),
        )

    def decision_parameters(self):
        return chain(self.schedule_projection.parameters(), self.action_projection.parameters())


@torch.no_grad()
def normalized_returns(
    active_waits: torch.Tensor,
    reference_waits: torch.Tensor,
    deferral_counts: torch.Tensor,
    *,
    unfinished_wait: float,
    deferral_penalty: float = 0.01,
    individual_weight: float = 0.5,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized Eq. 16 returns and the active team's Eq. 4 score.

    Pass each team's ride waiting times in seconds and flag passengers who did
    not finish with NaN. Assign those passengers the configured waiting cost.
    Each team orders its passengers from shortest to longest wait before pairing
    equal ranks. A tie is included in the pair count and awards neither team a win.
    Normalize individual returns within the active team before adding its shared
    team score as in Eq. 16.
    """
    if active_waits.ndim != 1 or reference_waits.shape != active_waits.shape:
        raise ValueError("The two self-play teams must contain equal-length waiting-time vectors.")
    if not active_waits.numel() or deferral_counts.shape != active_waits.shape:
        raise ValueError("Self-play requires two nonempty teams and one deferral count per active passenger.")

    active = active_waits.to(dtype=torch.float32)
    reference = reference_waits.to(active)
    active = torch.where(torch.isfinite(active), active, unfinished_wait)
    reference = torch.where(torch.isfinite(reference), reference, unfinished_wait)
    active_by_rank = active.sort().values
    reference_by_rank = reference.sort().values
    active_wins = (active_by_rank < reference_by_rank).count_nonzero()
    reference_wins = (reference_by_rank < active_by_rank).count_nonzero()
    team_score = (active_wins - reference_wins).to(active.dtype) / active_by_rank.numel()

    mean_wait = (active.mean() + reference.mean()) / 2
    individual_reward = ((mean_wait - active) / mean_wait.clamp_min(epsilon)).clamp(-1.0, 1.0)
    individual_returns = individual_weight * individual_reward - deferral_penalty * deferral_counts.to(active)
    return_variance, return_mean = torch.var_mean(individual_returns, unbiased=False)
    normalized_individual = (individual_returns - return_mean) / (return_variance.sqrt() + epsilon)
    return normalized_individual + team_score, team_score


def reinforce_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    *,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute Eq. 17 for the decision rows of the active policy."""
    weighted_loss = F.cross_entropy(logits, actions, reduction="none") * advantages.detach()
    if reduction == "sum":
        return weighted_loss.sum()
    if reduction == "mean":
        return weighted_loss.mean()
    if reduction == "none":
        return weighted_loss
    raise ValueError(f"Unknown loss reduction: {reduction}")
