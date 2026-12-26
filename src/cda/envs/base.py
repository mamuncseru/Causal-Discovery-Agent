"""What a system under study is, and what an experimenter is allowed to do to it.

The interface is small on purpose. An experimenter may do exactly two things —
watch, or intervene and watch — and it pays for both out of one sample budget.
Everything else about the system (its graph, its coefficients, its noise scales)
is behind `Environment.world`, which agents may not read; see the isolation
contract in ROADMAP.md.

Two design choices carry weight here.

*Interventions are stochastic, not constant.* `do(X_j := v)` with a fixed `v`
leaves `X_j` with zero variance, so nothing downstream can be regressed on it
and a whole class of edges becomes invisible for a reason that has nothing to do
with the causal structure. Replacing the mechanism with `X_j ~ N(v, s^2)`
severs the parents just as cleanly while keeping `X_j` informative about its
children. This is the standard stochastic-intervention regime, and skipping it
is the most common way to accidentally build an unidentifiable benchmark.

*Data is returned raw, and summarised elsewhere.* The environment hands back a
float matrix. Turning that into something an LLM can read is a modelling choice
that must be identical across every arm of the comparison, so it lives in one
shared module rather than inside each agent — otherwise "the LLM arm won" could
mean "the LLM arm got a better summary".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Intervention:
    """A regime to sample under.

    The empty target set is observation, which is why `OBSERVE` is just an
    instance rather than a separate action type — "do nothing" has to compete
    for budget on the same terms as everything else, and an experimenter that
    can watch for free would be measuring a different problem.
    """

    targets: tuple[int, ...] = ()
    values: tuple[float, ...] = ()
    scale: float = 1.0

    def __post_init__(self) -> None:
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"repeated intervention target: {self.targets}")
        if self.values and len(self.values) != len(self.targets):
            raise ValueError(
                f"{len(self.targets)} targets but {len(self.values)} values"
            )
        if self.scale <= 0:
            raise ValueError(f"intervention scale must be positive, got {self.scale}")

    @property
    def is_observational(self) -> bool:
        return not self.targets

    def value_for(self, j: int) -> float:
        """The shift applied to variable `j`. Defaults to 0 when unspecified."""
        if not self.values:
            return 0.0
        return self.values[self.targets.index(j)]

    def key(self) -> tuple:
        """Hashable identity of the regime, for grouping batches."""
        return (self.targets, self.values, self.scale)

    def __str__(self) -> str:
        if self.is_observational:
            return "observe"
        parts = [f"X{j}:={self.value_for(j):+.1f}" for j in self.targets]
        return "do(" + ", ".join(parts) + ")"


OBSERVE = Intervention()


@dataclass(frozen=True)
class Batch:
    """One block of samples, and the regime that produced it."""

    intervention: Intervention
    data: np.ndarray  # (n_samples, n_variables), float64

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])


@dataclass
class Dataset:
    """Everything the experimenter has collected so far.

    The interesting method is `free_mask`. A hard intervention replaces a
    variable's mechanism, so rows drawn under `do(X_j := v)` say nothing about
    what normally determines `X_j` — but they say a great deal about what `X_j`
    determines. Any likelihood that forgets the first half will happily conclude
    that `X_j` has no parents as soon as you intervene on it enough; any
    likelihood that forgets the second half throws away the entire point of
    intervening. The mask is how both halves are kept straight, and it is shared
    by every arm so none of them can get it subtly wrong in its own favour.
    """

    n_variables: int
    batches: list[Batch] = field(default_factory=list)

    def add(self, batch: Batch) -> None:
        if batch.data.shape[1] != self.n_variables:
            raise ValueError(
                f"batch has {batch.data.shape[1]} variables, expected {self.n_variables}"
            )
        self.batches.append(batch)

    @property
    def n_samples(self) -> int:
        return sum(b.n_samples for b in self.batches)

    @property
    def n_batches(self) -> int:
        return len(self.batches)

    def rows(self) -> np.ndarray:
        """All samples, in collection order."""
        if not self.batches:
            return np.zeros((0, self.n_variables))
        return np.vstack([b.data for b in self.batches])

    def free_mask(self) -> np.ndarray:
        """`(n_rows, n_variables)` — True where the variable's own mechanism ran."""
        if not self.batches:
            return np.zeros((0, self.n_variables), dtype=bool)
        blocks = []
        for b in self.batches:
            m = np.ones((b.n_samples, self.n_variables), dtype=bool)
            for j in b.intervention.targets:
                m[:, j] = False
            blocks.append(m)
        return np.vstack(blocks)

    def targets_used(self) -> tuple[tuple[int, ...], ...]:
        """The distinct non-empty target sets intervened on, in first-use order.

        This is the family that `graph.i_mec_size` takes: it says which ties the
        collected data could possibly have broken, independent of how many
        samples were spent breaking them.
        """
        seen: list[tuple[int, ...]] = []
        for b in self.batches:
            t = b.intervention.targets
            if t and t not in seen:
                seen.append(t)
        return tuple(seen)

    def samples_by_regime(self) -> dict[tuple, int]:
        out: dict[tuple, int] = {}
        for b in self.batches:
            out[b.intervention.key()] = out.get(b.intervention.key(), 0) + b.n_samples
        return out


class Environment(ABC):
    """A system with a fixed hidden causal structure, and a budget for probing it.

    Experimenters talk to this. They may read `n_variables`, `labels`, and
    whatever `run` returns; they may not touch `world`. That is the isolation
    contract, and it is checked structurally rather than trusted, because an
    experimenter with a line of sight to the true adjacency matrix is not an
    experimenter, it is a lookup table with extra steps.
    """

    @property
    @abstractmethod
    def n_variables(self) -> int:
        ...

    @property
    @abstractmethod
    def labels(self) -> tuple[str, ...]:
        """Human-readable variable names.

        Present because half of this project's question is what happens when a
        language model brings a prior about what these words mean. A purely
        statistical arm ignores them and, by construction, produces identical
        results whatever they say — which is exactly the control that makes any
        difference in the LLM arm attributable to the words.
        """

    @abstractmethod
    def reset(self) -> None:
        """Start a fresh episode: empty dataset, full budget."""

    @abstractmethod
    def run(self, intervention: Intervention, n_samples: int) -> Batch:
        """Sample `n_samples` rows under `intervention`, charging the budget."""

    @property
    @abstractmethod
    def samples_used(self) -> int:
        ...

    @property
    @abstractmethod
    def experiments_run(self) -> int:
        ...

    @property
    @abstractmethod
    def world(self):
        """The full ground truth. Agents must not read this."""
