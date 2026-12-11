"""Per-query comparison of two systems: who wins on how many queries, and whether
the difference in the mean is larger than the query sample can explain."""

import random
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass
class Comparison:
    wins: int  # queries where the candidate beats the baseline
    ties: int
    losses: int
    mean_delta: float  # candidate mean minus baseline mean
    ci_low: float  # 95% bootstrap interval for mean_delta
    ci_high: float

    @property
    def significant(self) -> bool:
        """True when the 95% interval excludes zero."""
        return self.ci_low > 0 or self.ci_high < 0


def paired_deltas(candidate: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    if candidate.keys() != baseline.keys():
        raise ValueError("both systems must be scored on the same queries")
    return {qid: candidate[qid] - baseline[qid] for qid in candidate}


def compare(
    candidate: Mapping[str, float],
    baseline: Mapping[str, float],
    resamples: int = 10_000,
    tolerance: float = 1e-9,
    seed: int = 0,
) -> Comparison:
    """Paired bootstrap over queries: resample the per-query differences with
    replacement and take the 2.5th and 97.5th percentiles of the resampled means."""
    deltas = list(paired_deltas(candidate, baseline).values())
    if not deltas:
        raise ValueError("no queries to compare")
    n = len(deltas)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    return Comparison(
        wins=sum(d > tolerance for d in deltas),
        ties=sum(abs(d) <= tolerance for d in deltas),
        losses=sum(d < -tolerance for d in deltas),
        mean_delta=sum(deltas) / n,
        ci_low=means[int(0.025 * resamples)],
        ci_high=means[min(resamples - 1, int(0.975 * resamples))],
    )
