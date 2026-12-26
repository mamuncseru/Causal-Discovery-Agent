# Tutorials

Two short walkthroughs covering everything that exists in the repository today.
Both run in seconds on a laptop CPU and need only NumPy.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Build a world in the lab](build-a-world.md) | Define a linear-Gaussian `World`, observe and intervene in `Lab`, check samples against `moments()`, hit `BudgetExhausted`, and verify common random numbers | 10 min |
| 02 | [DAGs and equivalence classes](equivalence-classes.md) | Enumerate all 29,281 five-node DAGs, measure `mec_size` and `i_mec_size`, compute `min_intervention_set`, and read a `cpdag()` | 10 min |

All snippets assume you are at the repository root with `src/` on the path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

More tutorials (exact posterior belief updates, the Bayes-optimal experimental
designer, and the LLM experimenter) will be added once `belief/`, `agents/` and
`backends/` are implemented.
