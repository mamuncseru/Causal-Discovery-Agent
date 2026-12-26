# Tutorial 01 · Build a world in the lab

You will define a five-variable linear-Gaussian world by hand, open a budgeted
lab on it, observe and intervene, check the samples against the closed-form
moments, and run out of budget.

**Time:** 10 minutes · **Needs:** NumPy, `PYTHONPATH=src`

!!! note "Hand-built worlds"
    The planned `generator.py` will sample worlds and standardise them to unit
    marginal variance. It does not exist yet, so here the weights are chosen by
    hand and the world is **not** standardised. That matters only for reading
    `samples_to_detect`, which assumes standardised coefficients.

Every snippet below runs top to bottom in one Python session; the outputs are
real.

---

## 1. Define the world

A chain with a collider: `A → B → C ← D` and `C → E`.

```python
import numpy as np
from cda.graph import from_edges, edge_list
from cda.envs.base import OBSERVE, Intervention
from cda.envs.lab import World, Lab, moments, BudgetExhausted

adj = from_edges(5, [(0, 1), (1, 2), (3, 2), (2, 4)])
weights = np.zeros((5, 5))
weights[0, 1] = 0.8
weights[1, 2] = 0.5
weights[3, 2] = 0.3
weights[2, 4] = 0.7

world = World(
    adj=adj,
    weights=weights,
    noise_scale=np.ones(5),
    intercepts=np.zeros(5),
    labels=("A", "B", "C", "D", "E"),
    seed=0,
)
print(world.n_variables, world.n_edges)
print(edge_list(world.adj))
for (i, j), w in world.edge_strengths().items():
    print(f"{i}->{j}  |w|={w:.1f}  samples_to_detect={world.samples_to_detect(i, j):.0f}")
```

```text
5 4
[(0, 1), (1, 2), (2, 4), (3, 2)]
0->1  |w|=0.8  samples_to_detect=12
1->2  |w|=0.5  samples_to_detect=32
2->4  |w|=0.7  samples_to_detect=16
3->2  |w|=0.3  samples_to_detect=89
```

`World` validates itself: a cyclic `adj`, a weight on a non-edge, or the wrong
number of labels raises `ValueError`. The `8 / w²` rule already sorts the edges:
`D → C` is the expensive one.

## 2. Observe, then intervene

```python
lab = Lab(world, sample_budget=1000, block_size=200)
obs = lab.run(OBSERVE)                       # block_size rows: 200
do_b = Intervention(targets=(1,), values=(2.0,))
print(do_b)
hit = lab.run(do_b, 400)
print(lab.samples_used, lab.budget_left, lab.experiments_run)
print(lab.dataset.targets_used())
print(lab.dataset.free_mask()[[0, 200]].astype(int))
```

```text
do(X1:=+2.0)
600 400 2
((1,),)
[[1 1 1 1 1]
 [1 0 1 1 1]]
```

`do(X1:=+2.0)` replaces B's mechanism with `N(2.0, 1.0²)` (the default
`scale=1.0`). The free mask shows the difference between the two batches: row 0
(observational) has every mechanism running; row 200 (first row of the
intervention batch) has B's switched off.

## 3. Check against the closed form

`moments()` solves `X = (I - W')^-1 (c + e)` under the intervened regime.

```python
np.set_printoptions(precision=2, suppress=True)
mean, cov = moments(world, do_b)
print("analytic mean:", mean)
print("sample mean:  ", hit.data.mean(axis=0))
print("corr(A,B) observed:", np.corrcoef(obs.data[:, 0], obs.data[:, 1])[0, 1].round(2))
print("corr(A,B) under do(B):", np.corrcoef(hit.data[:, 0], hit.data[:, 1])[0, 1].round(2))
```

```text
analytic mean: [0.  2.  1.  0.  0.7]
sample mean:   [-0.09  1.97  0.99  0.06  0.75]
corr(A,B) observed: 0.64
corr(A,B) under do(B): 0.04
```

The intervention shifted B to 2.0, and the shift propagated downstream
(C = 0.5 · 2.0 = 1.0, E = 0.7 · 1.0 = 0.7) but not upstream: A and D stay at 0.
Cutting the arrow into B also destroyed the A–B correlation. That asymmetry is
what lets an experimenter orient edges that observation alone cannot.

## 4. Run out of budget

```python
try:
    lab.run(OBSERVE, 500)
except BudgetExhausted as e:
    print("BudgetExhausted:", e)
```

```text
BudgetExhausted: asked for 500 samples with 400 left of 1000
```

The lab, not the experimenter, holds the count. In the planned runner, this
exception ends the episode; agents never catch it, so they cannot discover the
budget by probing past it.

## 5. Same experiment, same rows

```python
lab2 = Lab(world, sample_budget=1000)
again = lab2.run(do_b, 400)
print(np.array_equal(again.data, hit.data))
```

```text
True
```

The second lab never observed, yet its first `do(B)` batch is identical to the
first lab's. Random streams are keyed by world seed, condition, regime and how
many times that regime has run, not by episode history. See
[Budgets and common random numbers](../guides/reproducibility.md).

---

**Next:** [Tutorial 02 · DAGs and equivalence classes](equivalence-classes.md).
