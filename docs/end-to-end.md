# Design Overview

!!! warning "Work in progress"
    Most of this page describes the **intended** pipeline, reconstructed from
    the module docstrings. Only the boxes marked *built* exist. There are no
    bench scripts and no `runs/*.json` reports yet.

The experiment is an episode loop. An experimenter repeatedly picks a regime
(observe, or intervene on some variables), the lab samples it and charges the
budget, and the experimenter updates its belief about the graph. When the
budget runs out, the recovered graph is scored against the truth by a module the
experimenter cannot import.

```mermaid
flowchart LR
  G["World generator<br/>planned: generator.py"] --> W["World<br/>built: envs/lab.py"]
  W --> L["Lab: sample + charge budget<br/>built: envs/lab.py"]
  A["Experimenter<br/>planned: agents/"] -- "Intervention" --> L
  L -- "Batch" --> D["Dataset + free_mask<br/>built: envs/base.py"]
  D --> B["Exact posterior over DAGs<br/>planned: belief/"]
  B --> A
  A -. "LLM calls" .-> K["Backends: mock / hf / anthropic<br/>planned: backends/"]
  A -- "final graph" --> S["Scoring<br/>planned: scoring.py"]
  W -- "ground truth" --> S
  E["graph.py: enumerate, MEC, I-MEC, CPDAG<br/>built"] --> B
  E --> S
```

| Stage | Module | State | What it does |
| --- | --- | --- | --- |
| Graph machinery | `src/cda/graph.py` | ✅ Built | Acyclicity, enumeration of all DAGs up to 6 nodes, Markov and interventional equivalence, MEC sizes, minimum intervention set, CPDAG |
| Environment interface | `src/cda/envs/base.py` | ✅ Built | `Intervention`, `Batch`, `Dataset`, abstract `Environment` |
| Linear-Gaussian lab | `src/cda/envs/lab.py` | ✅ Built | `World`, `regime`, `moments`, `draw`, budgeted `Lab`, `BudgetExhausted` |
| World generator | `generator.py` | ⏳ Planned | Sample worlds and standardise them to unit marginal variance |
| Exact belief | `src/cda/belief/` | ⏳ Empty package | Posterior over all 29,281 five-node DAGs, cached by adjacency bytes |
| Experimenters | `src/cda/agents/` | ⏳ Empty package | Bayes-optimal designer, oracle designer, baselines, LLM arm |
| LLM backends | `src/cda/backends/` | ⏳ Empty package | A mock backend for tests and CPU runs, a Hugging Face backend (GPU), an Anthropic backend; a call ledger charged by the backend |
| Data summary | (shared module) | ⏳ Planned | One function turning raw batches into text for every LLM arm |
| Scoring | `scoring.py` | ⏳ Planned | Compares a recovered graph against the truth; agents may not import it |
| Contract tests | `tests/test_contracts.py`, `tests/test_lab.py` | ⏳ Planned | Import-graph isolation; sampler vs. theory; intervention orientation |

---

## 1. A world

A `World` is a fully specified linear-Gaussian system: a boolean adjacency
matrix (`adj[i, j]` means *i is a parent of j*), standardised edge weights,
noise scales, intercepts, human-readable labels, a seed, and metadata fields
`tier`, `condition` (default `"scrambled"`) and `domain`. It validates itself on
construction: acyclic, no weight on a non-edge, one label per variable.

The planned generator will standardise worlds to unit marginal variance, which
makes each weight a standardised coefficient and therefore an honest measure of
how hard the edge is to see. Today you build worlds by hand (see
[Tutorial 01](tutorials/build-a-world.md)).

## 2. An episode in the lab

`Lab(world, sample_budget=..., block_size=200)` is one episode. The
experimenter can read `n_variables`, `labels`, `samples_used`,
`experiments_run`, `budget_left` and whatever `run()` returns. Each call to
`run(intervention, n_samples)`:

1. validates the targets and the sample count,
2. raises `BudgetExhausted` if the request would overspend,
3. draws rows by ancestral sampling under the intervened regime, using a random
   stream keyed by world, regime, and how many times that regime has run,
4. appends a `Batch` to `lab.dataset` and charges the budget.

Observation (`OBSERVE`, the empty target set) costs the same as intervening.

## 3. Belief, design, scoring (planned)

The belief module will compute the exact posterior over every DAG from
`Dataset.rows()` and `Dataset.free_mask()`: rows where a variable was
intervened on say nothing about its parents, but everything about its children.
The Bayes-optimal designer will choose the next regime by reasoning over that
exact posterior; its design objective is not written yet. A separate oracle
designer is mentioned in `moments()`: it may use the analytic moments of the true
world to judge what an intervention would reveal without spending budget. The LLM
arm receives the same data through a shared summary module and spends its calls
through a ledger charged by the backend.

At the end, `scoring.py` compares the experimenter's graph with `world.adj`,
alongside `graph.i_mec_size(world.adj, dataset.targets_used())`, which says what
the collected interventions *could* have identified with infinite data.
