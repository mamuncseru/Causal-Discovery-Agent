# Concepts

This page explains the ideas the code is built on. Everything described as
*implemented* can be checked in `src/cda/`; everything else is marked planned.

---

## The structural model

Each variable is produced by its own mechanism:

$$
X_j = c_j + \sum_{i \in \mathrm{pa}(j)} W_{ij} X_i + s_j \varepsilon_j,
\qquad \varepsilon_j \sim \mathcal{N}(0, 1).
$$

The graph is a DAG stored as a boolean matrix with `adj[i, j] == True` meaning
*i is a parent of j*. Numpy rather than a node/edge object, because the hot paths
(scoring all 29,281 five-node DAGs, millions of acyclicity checks) are matrix
operations, and because a plain array is hashable through `tobytes()`, which is
what will make the exact posterior cacheable.

### Why linear-Gaussian

It is the largest model class in which the posterior over graphs can be computed
**exactly** for five variables. That buys the strongest possible baseline: a
Bayes-optimal experimental designer that is not an approximation and cannot be
beaten by better inference, only by better priors. A nonlinear system would make
the environment more interesting and the comparison much weaker.

The stated cost: with linear mechanisms the *value* an intervention sets is
nearly irrelevant, so the design space really is "which variables to clamp".

## Interventions

An intervention on `j` replaces its mechanism with

$$
X_j \sim \mathcal{N}(v_j, \text{scale}^2),
$$

cutting every arrow **into** `j` and leaving every other mechanism untouched.
`regime()` implements this by zeroing **column** `j` of the weight matrix
(arrows into `j`, not out of it) and replacing the intercept and noise scale.

Two details matter:

- **Stochastic, not constant.** `do(X_j := v)` with a fixed `v` leaves `X_j`
  with zero variance, so nothing downstream can be regressed on it and edges out
  of `j` become invisible for reasons unrelated to causal structure. Keeping
  variance severs the parents just as cleanly while keeping `X_j` informative
  about its children.
- **Mechanism invariance.** Because only the intervened mechanisms change, a
  correct parent set predicts the data under every regime and a wrong one does
  not. That is what makes an intervention informative.

`Intervention(targets=(), ...)` is observation, exported as `OBSERVE`. "Do
nothing" competes for budget on the same terms as everything else.

### The free mask

Rows drawn under `do(X_j)` say nothing about what normally determines `X_j`, but
a great deal about what `X_j` determines. `Dataset.free_mask()` returns a
`(n_rows, n_variables)` boolean array that is `True` where a variable's own
mechanism ran. A likelihood that ignores it concludes that intervened variables
have no parents; one that drops intervened rows entirely throws away the point
of intervening. The mask is shared by every arm so none can get this wrong in its
own favour.

## Equivalence: what data could ever tell you

**Markov equivalence.** Two DAGs with the same skeleton and the same
v-structures (unshielded colliders `i → k ← j`) generate exactly the same
observational distributions (Verma and Pearl). `markov_equivalent(a, b)` tests
this; `mec_size(adj)` counts the class by enumeration. An observe-only
experimenter can never do better than the class.

**Interventional equivalence.** After intervening on a family of target sets,
fewer graphs remain indistinguishable. `i_markov_equivalent(a, b, targets)` uses
the Hauser and Bühlmann construction: attach one extra "regime" parent per target
set (`augmented()`), then ask the ordinary Markov-equivalence question on the
bigger graph. `i_mec_size(adj, targets)` counts what remains. This is an
*infinite-data* question: what the interventions could reveal, not what a sample
happened to show.

**Minimum intervention set.** `min_intervention_set(adj, max_size=4)` searches
families of single-node interventions in increasing size and returns the first
that leaves a class of size 1 (`()` if the graph is already identified, `None`
if nothing up to `max_size` works). It assumes infinite samples and a perfect
learner, so it is a hard, information-theoretic ceiling on intervention
efficiency.

**Essential graph.** `cpdag(adj)` returns what observational data pins down:
`C[i, j] and C[j, i]` is an undirected edge, `C[i, j] and not C[j, i]` is an edge
every DAG in the class orients `i → j`. It orients v-structures and closes under
Meek's rules R1–R3 (R4 is only needed with background knowledge).

**Enumeration.** `enumerate_dags(n)` walks the 3^(n choose 2) ways to leave each
pair absent, forward or backward, keeping the acyclic ones. That is 59,049
candidates at `n = 5` (29,281 DAGs), 14 million at `n = 6`, 10 billion at
`n = 7`, so it refuses `n > MAX_ENUMERABLE = 6`.

## Edge difficulty

With standardised coefficients, detecting edge `i → j` at about 80% power and a
5% level takes roughly

$$
n \approx \frac{8}{W_{ij}^2}
$$

samples. `World.edge_strengths()` and `World.samples_to_detect(i, j)` report it
per edge, so a missed edge can be read as "faint signal" or "bad design", which
are different failures. The rule assumes standardised worlds; the generator that
standardises them is planned.

## The contracts

| Contract | What it says | State |
| --- | --- | --- |
| Scoring isolation | Agents may *manipulate* graphs (`graph.py`) but may never import the module that *grades* one (`scoring.py`) | Rule stated in `graph.py`; `scoring.py` and `tests/test_contracts.py` planned |
| Ground-truth isolation | Agents read `n_variables`, `labels` and returned batches, never `Environment.world` | Interface implemented; structural check planned |
| Budget charged by the producer | The lab counts samples and raises `BudgetExhausted`; agents never catch it, so they cannot probe the budget | Implemented in `Lab.run` |
| Shared data handling | One `free_mask`, one data-summary module for all arms, so "the LLM arm won" cannot mean "it got a better summary" | `free_mask` implemented; summary module planned |
| Common random numbers | Same regime, same repetition index, same world → same rows in every arm | Implemented in `_stream` |

## Labels and the prior

`Environment.labels` exists because half the question is what happens when a
language model brings a prior about what variable names mean. A purely
statistical arm ignores labels and produces identical results whatever they say.
`World.condition` (default `"scrambled"`) records which labelling a world was
run under.
