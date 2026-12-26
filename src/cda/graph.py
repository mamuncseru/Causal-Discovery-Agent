"""Directed acyclic graphs, and the equivalence machinery that says what any
amount of data could ever tell you.

This module is deliberately free of anything that reads ground truth against a
recovered graph — that lives in `scoring.py`, which agents may not import. The
split matters: agents legitimately need to *manipulate* graphs (propose them,
enumerate them, check acyclicity), and must never be able to *grade* one. Two
modules, two import rules, enforced by `tests/test_contracts.py`.

Adjacency is a boolean matrix with `A[i, j] == True` meaning **i is a parent of
j**. Numpy rather than a node/edge object graph because every hot path here —
scoring 29,281 DAGs, checking acyclicity a million times — is a matrix
operation, and because a plain array is trivially hashable via `tobytes()`,
which is what makes the exact posterior cacheable.

The equivalence functions are the reason this file exists. An experimenter that
recovers "the graph" from observational data alone is claiming something
impossible: observational data identifies a DAG only up to its Markov
equivalence class, and the whole point of intervening is to break that tie.
`mec_size` measures how big the tie is, and `min_intervention_set` measures the
fewest interventions that could ever settle it. That second number is the
ceiling every efficiency claim in this project is measured against — not a
heuristic ceiling, an information-theoretic one.
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np

# Enumerating every DAG on `n` nodes costs 3^(n(n-1)/2) acyclicity checks: 59k
# at n=5, 14M at n=6, 10 billion at n=7. Five is the working size for exact
# inference in this project and six is the outer edge of patience.
MAX_ENUMERABLE = 6


# --- basic structure ---------------------------------------------------------


def is_dag(adj: np.ndarray) -> bool:
    """True if `adj` is acyclic. Self-loops count as cycles."""
    n = adj.shape[0]
    remaining = np.ones(n, dtype=bool)
    indeg = adj.sum(axis=0).astype(int)
    for _ in range(n):
        ready = np.flatnonzero(remaining & (indeg == 0))
        if ready.size == 0:
            return False
        node = ready[0]
        remaining[node] = False
        indeg -= adj[node].astype(int)
        indeg[node] = 1  # keep it out of `ready` on later passes
    return True


def topological_order(adj: np.ndarray) -> list[int]:
    """A topological order, smallest-index-first among ready nodes.

    Deterministic by construction: a run that samples in this order produces
    the same data given the same seed, which is the only reason two arms of an
    experiment can be compared on identical worlds.
    """
    n = adj.shape[0]
    indeg = adj.sum(axis=0).astype(int)
    placed = np.zeros(n, dtype=bool)
    order: list[int] = []
    for _ in range(n):
        ready = np.flatnonzero(~placed & (indeg == 0))
        if ready.size == 0:
            raise ValueError("graph has a cycle")
        node = int(ready[0])
        order.append(node)
        placed[node] = True
        indeg -= adj[node].astype(int)
        indeg[node] = 1
    return order


def parents(adj: np.ndarray, j: int) -> tuple[int, ...]:
    return tuple(int(i) for i in np.flatnonzero(adj[:, j]))


def children(adj: np.ndarray, i: int) -> tuple[int, ...]:
    return tuple(int(j) for j in np.flatnonzero(adj[i]))


def descendants(adj: np.ndarray, i: int) -> set[int]:
    """Every node reachable from `i`, excluding `i` itself.

    This is the set whose distribution a hard intervention on `i` can move, and
    so the set an experimenter can hope to learn about by intervening there.
    """
    seen: set[int] = set()
    stack = list(children(adj, i))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(children(adj, node))
    return seen


def ancestors(adj: np.ndarray, j: int) -> set[int]:
    return descendants(adj.T, j)


def skeleton(adj: np.ndarray) -> np.ndarray:
    """The undirected graph underlying `adj` (symmetric boolean matrix)."""
    return adj | adj.T


def v_structures(adj: np.ndarray) -> frozenset[tuple[int, int, int]]:
    """Unshielded colliders `i -> k <- j` with `i` and `j` non-adjacent.

    These are the orientations that survive into the equivalence class:
    everything observational data can pin down about direction, it pins down
    through these. Stored with `i < j` so the same collider never appears twice.
    """
    n = adj.shape[0]
    skel = skeleton(adj)
    out: set[tuple[int, int, int]] = set()
    for k in range(n):
        pa = parents(adj, k)
        for i, j in itertools.combinations(pa, 2):
            if not skel[i, j]:
                out.add((i, k, j) if i < j else (j, k, i))
    return frozenset(out)


def edge_list(adj: np.ndarray) -> list[tuple[int, int]]:
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(adj))]


def from_edges(n: int, edges) -> np.ndarray:
    adj = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        adj[i, j] = True
    return adj


# --- Markov equivalence ------------------------------------------------------


def markov_equivalent(a: np.ndarray, b: np.ndarray) -> bool:
    """Verma & Pearl: same skeleton and same v-structures.

    Two Markov-equivalent DAGs generate exactly the same observational
    distributions, so no amount of passive watching can tell them apart. This
    predicate is what makes "the observational baseline plateaus" a prediction
    rather than an excuse.
    """
    return bool(np.array_equal(skeleton(a), skeleton(b))) and v_structures(a) == v_structures(b)


def augmented(adj: np.ndarray, targets: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """The DAG with one extra parent node per intervention target set.

    Hauser & Bühlmann's construction: attaching a dummy "regime" node to every
    variable in an intervention set turns the interventional equivalence
    question into an ordinary Markov-equivalence question on a bigger graph.
    Implementing it this way rather than transcribing their characterisation
    directly means the I-equivalence test reuses code that the plain
    Markov-equivalence tests already exercise.
    """
    n = adj.shape[0]
    extra = len(targets)
    out = np.zeros((n + extra, n + extra), dtype=bool)
    out[:n, :n] = adj
    for k, target in enumerate(targets):
        for j in target:
            out[n + k, j] = True
    return out


def i_markov_equivalent(
    a: np.ndarray, b: np.ndarray, targets: tuple[tuple[int, ...], ...]
) -> bool:
    """Are `a` and `b` indistinguishable given interventions on `targets`?

    `targets` is the family of intervention sets actually performed; the empty
    family reduces to plain Markov equivalence. Note that this is the
    *infinite-data* question — it asks what the interventions could ever reveal,
    not what a particular sample happened to show.
    """
    if not targets:
        return markov_equivalent(a, b)
    return markov_equivalent(augmented(a, targets), augmented(b, targets))


@lru_cache(maxsize=8)
def enumerate_dags(n: int) -> tuple[np.ndarray, ...]:
    """Every DAG on `n` labelled nodes.

    Enumerated over the 3^(n choose 2) ways to leave each unordered pair absent,
    forward, or backward — a DAG can never use both orientations of a pair, so
    this is far tighter than filtering all 2^(n(n-1)) directed graphs. Cached
    because the exact posterior re-walks this list on every belief update.
    """
    if n > MAX_ENUMERABLE:
        raise ValueError(f"refusing to enumerate DAGs on {n} nodes (max {MAX_ENUMERABLE})")
    pairs = list(itertools.combinations(range(n), 2))
    out: list[np.ndarray] = []
    for choice in itertools.product((0, 1, 2), repeat=len(pairs)):
        adj = np.zeros((n, n), dtype=bool)
        for (i, j), c in zip(pairs, choice):
            if c == 1:
                adj[i, j] = True
            elif c == 2:
                adj[j, i] = True
        if is_dag(adj):
            adj.flags.writeable = False
            out.append(adj)
    return tuple(out)


def mec_size(adj: np.ndarray) -> int:
    """How many DAGs share this one's observational distribution."""
    return sum(1 for g in enumerate_dags(adj.shape[0]) if markov_equivalent(g, adj))


def i_mec_size(adj: np.ndarray, targets: tuple[tuple[int, ...], ...]) -> int:
    """How many DAGs remain indistinguishable after intervening on `targets`."""
    return sum(1 for g in enumerate_dags(adj.shape[0]) if i_markov_equivalent(g, adj, targets))


def min_intervention_set(adj: np.ndarray, max_size: int = 4) -> tuple[int, ...] | None:
    """The fewest single-node interventions that identify `adj` uniquely.

    Searched by increasing size, so the first hit is minimal. Returns `None` if
    no family up to `max_size` suffices — which for a connected DAG on five
    nodes essentially never happens, but the caller must not assume it.

    This is the ceiling on intervention efficiency, and it is a hard one: it
    assumes infinite samples per intervention and a perfect learner. An
    experimenter that matches it is not "good", it is at the information limit,
    and the interesting question is how much of the gap between random and this
    number a method closes.
    """
    n = adj.shape[0]
    if mec_size(adj) == 1:
        return ()
    for size in range(1, max_size + 1):
        for combo in itertools.combinations(range(n), size):
            targets = tuple((j,) for j in combo)
            if i_mec_size(adj, targets) == 1:
                return combo
    return None


# --- essential graph ---------------------------------------------------------


def cpdag(adj: np.ndarray) -> np.ndarray:
    """The essential graph: everything observational data pins down.

    Returned in the usual matrix encoding — `C[i, j] and C[j, i]` means the edge
    is present but undirected (the class contains DAGs going both ways), while
    `C[i, j] and not C[j, i]` means every DAG in the class orients it `i -> j`.

    Orients the v-structures, then closes under Meek's rules R1-R3. R4 is
    omitted deliberately: it is only needed when orientations come from
    background knowledge rather than from the graph itself, and for the CPDAG of
    an actual DAG the first three are complete.
    """
    n = adj.shape[0]
    out = skeleton(adj).copy()
    for i, k, j in v_structures(adj):
        out[k, i] = False
        out[k, j] = False

    def undirected(a: int, b: int) -> bool:
        return bool(out[a, b] and out[b, a])

    def directed(a: int, b: int) -> bool:
        return bool(out[a, b] and not out[b, a])

    skel = skeleton(adj)
    changed = True
    while changed:
        changed = False
        for b in range(n):
            for c in range(n):
                if not undirected(b, c):
                    continue
                # R1: a -> b - c with a, c non-adjacent forces b -> c, since the
                # alternative would create a collider that is not in the class.
                if any(directed(a, b) and not skel[a, c] for a in range(n) if a not in (b, c)):
                    out[c, b] = False
                    changed = True
                    continue
                # R2: b -> x -> c together with b - c forces b -> c, on pain of a cycle.
                if any(directed(b, x) and directed(x, c) for x in range(n) if x not in (b, c)):
                    out[c, b] = False
                    changed = True
                    continue
                # R3: two non-adjacent parents of c, each reachable from b by an
                # undirected edge, force b -> c for the same collider reason as R1.
                cands = [
                    x
                    for x in range(n)
                    if x not in (b, c) and undirected(b, x) and directed(x, c)
                ]
                if any(not skel[x, y] for x, y in itertools.combinations(cands, 2)):
                    out[c, b] = False
                    changed = True
    return out
