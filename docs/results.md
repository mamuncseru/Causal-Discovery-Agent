# Results

!!! warning "No results yet"
    This project is at an early stage. No experimenter, exact belief module,
    world generator, scoring module or benchmark script has been written yet,
    and `runs/` contains only `.gitkeep`. Every item below is **what will be
    measured**, derived from the interfaces and docstrings already in
    `src/cda/`.

---

## What will be measured

The benchmark is designed so that every reported metric is anchored to an exact
theoretical reference rather than a heuristic.

| Metric | Reference in code | What it tests |
| --- | --- | --- |
| **Observational plateau** | `graph.mec_size(world.adj)` | An observe-only baseline should stall at the size of the Markov equivalence class. This is a prediction about the environment, not an excuse for poor recovery. |
| **Identifiability frontier** | `graph.i_mec_size(world.adj, dataset.targets_used())` | Whether the interventions an experimenter actually chose *could* have identified the graph with infinite data, separating design failures from finite-sample noise. |
| **Intervention efficiency** | `graph.min_intervention_set(world.adj)` | The information-theoretic floor on single-node interventions needed to uniquely identify the graph. The headline efficiency question is how much of the gap between random design and this floor each method closes. |
| **Edge recovery by difficulty** | `world.edge_strengths()`, `world.samples_to_detect(i, j)` | Per-edge standardised weight and approximate 80%-power sample count (`8 / w²`). Distinguishes missing faint edges (signal-limited) from missing strong edges (design-limited). |
| **Label-prior effect (`Δ labels`)** | `world.condition` (`"scrambled"` vs. meaningful), `env.labels` | Comparing the LLM arm on meaningful versus scrambled variable names, alongside a label-blind statistical arm whose identical scores under both conditions serve as the control. |
| **Sample and call cost** | `lab.samples_used`, planned backend call ledger | All experimenters pay for observations and interventions out of one `sample_budget`; LLM calls are billed by the backend ledger. |

---

## Planned arms

The module docstrings and `requirements.txt` outline the arms to be compared:

- **Observe-only baseline** — spends the entire budget on `OBSERVE`; verifies
  the Markov equivalence plateau.
- **Random intervention designer** — picks regimes at random; sets the lower
  bound for intervention efficiency.
- **Exact Bayes-optimal experimental designer** — maintains the exact posterior
  over all 29,281 five-node DAGs (`belief/`) and selects interventions
  optimally. Because inference is exact, it can only be beaten by better
  priors.
- **Oracle designer** — uses `lab.moments(world, intervention)` to evaluate
  what an intervention would reveal without spending budget.
- **LLM experimenter** — receives a shared data summary and chooses
  interventions via `backends/` (`mock`, `hf`, or `anthropic`), run on both
  meaningful and scrambled labels.

---

## Known design limitations

Already stated in the source docstrings:

- **Linear-Gaussian mechanisms.** Chosen because it is the largest model class
  where the exact posterior over all 29,281 five-node DAGs is tractable. The
  cost is that under linear mechanisms, the *value* an intervention is set to
  is nearly irrelevant, so the design space collapses to "which variables to
  clamp".
- **Five-variable working size.** Exact enumeration (`enumerate_dags`) checks
  59,049 candidates at `n = 5` (29,281 DAGs), 14 million at `n = 6`, and 10
  billion at `n = 7` (`MAX_ENUMERABLE = 6`). Scaling beyond five variables
  would require approximate inference and would weaken the exact baseline.
