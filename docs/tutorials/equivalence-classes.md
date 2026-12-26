# Tutorial 02 · DAGs and equivalence classes

You will enumerate every DAG on up to five nodes, see which graphs observation
cannot tell apart, measure how interventions shrink that set, and read an
essential graph (CPDAG).

**Time:** 10 minutes · **Needs:** NumPy, `PYTHONPATH=src`

Every snippet runs top to bottom in one Python session; the outputs are real.

---

## 1. The hypothesis space

```python
from cda.graph import (enumerate_dags, from_edges, v_structures, markov_equivalent,
    mec_size, i_mec_size, min_intervention_set, cpdag, is_dag, topological_order)

for n in range(1, 6):
    print(n, len(enumerate_dags(n)))
```

```text
1 1
2 3
3 25
4 543
5 29281
```

The five-node enumeration takes under a second (0.81 s on our machine) and is
cached, which is why five variables is the working size for exact inference.
Six is allowed but slow; seven is refused:

```python
try:
    enumerate_dags(7)
except ValueError as e:
    print("ValueError:", e)
```

```text
ValueError: refusing to enumerate DAGs on 7 nodes (max 6)
```

## 2. What observation cannot separate

```python
chain = from_edges(3, [(0, 1), (1, 2)])     # 0 -> 1 -> 2
fork = from_edges(3, [(1, 0), (1, 2)])      # 0 <- 1 -> 2
collider = from_edges(3, [(0, 1), (2, 1)])  # 0 -> 1 <- 2
print(markov_equivalent(chain, fork), markov_equivalent(chain, collider))
print(v_structures(collider))
print(mec_size(chain), mec_size(collider))
```

```text
True False
frozenset({(0, 1, 2)})
3 1
```

The chain, the reversed chain and the fork share a skeleton and have no
v-structures, so they produce identical observational distributions: a class of
3. The collider has a v-structure, `(0, 1, 2)`, and is alone in its class.

## 3. What interventions can separate

```python
print(i_mec_size(chain, ()), i_mec_size(chain, ((0,),)), i_mec_size(chain, ((1,),)))
print(min_intervention_set(chain), min_intervention_set(collider))
```

```text
3 1 1
(0,) ()
```

No interventions leaves the class at 3. Intervening on either node 0 or node 1
alone identifies the chain. `min_intervention_set` returns the first minimal
family it finds, `(0,)`, and `()` for the collider, which needs none.

## 4. A five-node example

The world from Tutorial 01:

```python
g = from_edges(5, [(0, 1), (1, 2), (3, 2), (2, 4)])
print("mec", mec_size(g), "min", min_intervention_set(g))
print(cpdag(g).astype(int))
```

```text
mec 2 min (0,)
[[0 1 0 0 0]
 [1 0 1 0 0]
 [0 0 0 0 1]
 [0 0 1 0 0]
 [0 0 0 0 0]]
```

Read the CPDAG as: a `1` in both `[i, j]` and `[j, i]` is undirected; a `1` only
in `[i, j]` is oriented `i → j`. Here the v-structure `1 → 2 ← 3` is oriented,
Meek's R1 then forces `2 → 4`, and only `0 – 1` is left undirected. Two DAGs in
the class, one intervention to settle it.

A plain chain is far less identified:

```python
g2 = from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
print("chain5 mec", mec_size(g2), "min", min_intervention_set(g2))
print(cpdag(g2).astype(int))
```

```text
chain5 mec 5 min (0,)
[[0 1 0 0 0]
 [1 0 1 0 0]
 [0 1 0 1 0]
 [0 0 1 0 1]
 [0 0 0 1 0]]
```

Every edge is undirected and the class has 5 members, but one intervention at
the root still identifies it. At the other extreme, the complete DAG has no
v-structures, so every ordering is equivalent:

```python
full = from_edges(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])
print(mec_size(full), min_intervention_set(full))
```

```text
120 (1, 3)
```

All 5! = 120 orderings are observationally equivalent, and two single-node
interventions are needed.

## 5. Structure helpers

```python
print(is_dag(from_edges(3, [(0, 1), (1, 2), (2, 0)])), topological_order(g))
```

```text
False [0, 1, 3, 2, 4]
```

`topological_order` breaks ties by smallest index, so it is deterministic. The
lab samples in this order, which is part of why the same seed always gives the
same data.

---

## Why this matters for the project

`mec_size` is the plateau an observe-only experimenter should hit, and
`min_intervention_set` is the information-theoretic floor on how many
interventions any method could need. Both assume infinite data. The planned
benchmark measures how much of the gap between a random designer and that floor
each experimenter closes on a finite budget. See [Results](../results.md).
