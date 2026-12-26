# Roadmap

!!! warning "Work in progress: early stage"
    The repository currently holds ~760 lines of foundation code (`graph.py`,
    `envs/base.py`, `envs/lab.py`) and empty packages for `agents/`, `belief/`
    and `backends/`. The source docstrings refer to a `ROADMAP.md` describing
    the isolation contract and limitations, but that file has not been written
    yet. This page collects the plan implied by the code.

---

## Component status

| Component | Location | Status | Notes |
| --- | --- | --- | --- |
| DAG utilities, Markov & I-equivalence, CPDAG | `src/cda/graph.py` | ✅ Written | Exact enumeration up to `n = 6` (`29,281` DAGs at `n = 5`), `mec_size`, `i_mec_size`, `min_intervention_set`, Meek R1–R3 `cpdag` |
| Environment interface, interventions, dataset | `src/cda/envs/base.py` | ✅ Written | `Intervention`, `OBSERVE`, `Batch`, `Dataset` with `free_mask()`, abstract `Environment` |
| Linear-Gaussian lab | `src/cda/envs/lab.py` | ✅ Written | `World`, `regime`, `moments`, `draw`, common random numbers (`_stream`), budgeted `Lab`, `BudgetExhausted` |
| World generator & standardisation | `src/cda/envs/generator.py` (planned) | ⏳ Not started | Sample worlds across tiers and standardise to unit marginal variance so `W[i, j]` is a standardised coefficient |
| Exact posterior over DAGs | `src/cda/belief/` | ⏳ Not started | Empty package; exact marginal likelihood and posterior over all 29,281 five-node DAGs using `Dataset.free_mask()`, cached via `adj.tobytes()` |
| Experimenters | `src/cda/agents/` | ⏳ Not started | Empty package; observe-only, random, exact Bayes-optimal designer, oracle designer, and LLM experimenter |
| Shared data summary | (planned shared module) | ⏳ Not started | Single formatter turning raw `Dataset` batches into text so every LLM arm sees identical summaries |
| LLM backends & call ledger | `src/cda/backends/` | ⏳ Not started | Empty package; `mock` (CPU/tests), `hf` (`torch`/`transformers`), and `anthropic`, with backend-charged call ledger |
| Scoring module | `scoring.py` (planned) | ⏳ Not started | Evaluates recovered graphs against `World.adj`; must not be importable by `agents/` |
| Tests & contract checks | `tests/test_lab.py`, `tests/test_contracts.py` (planned) | ⏳ Not started | Sampler vs. `moments()`, intervention column-zeroing orientation, import-graph and `Environment.world` isolation |
| Benchmark runner & reports | `bench/`, `runs/` (planned) | ⏳ Not started | Paired runs across meaningful and scrambled labels, writing JSON reports under `runs/` |

---

## Planned verification contracts

The docstrings specify two test files to be added before running experiments:

- **`tests/test_lab.py`** — verifies ancestral sampling (`draw`) against
  closed-form `moments()` and explicitly asserts that `regime()` zeroes column
  `j` (incoming edges) rather than row `j` (outgoing edges).
- **`tests/test_contracts.py`** — enforces the import-graph split between
  `graph.py` (allowed in `agents/`) and `scoring.py` (forbidden in `agents/`),
  and checks that agents never access `Environment.world`.
