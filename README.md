# Causal Discovery Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-d97706)](https://mamuncseru.github.io/Causal-Discovery-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

An experimenter that has to learn a hidden causal graph by choosing which
variables to intervene on, paying for every sample out of one budget. The plan is
to compare a language-model experimenter against an **exact Bayes-optimal
experimental designer** on a five-variable linear-Gaussian system, small enough
that the posterior over all 29,281 DAGs can be computed exactly.

> **Early stage.** What exists today is the foundation: DAG and equivalence-class
> utilities and the simulated lab. No experimenter, belief model, scoring module,
> test suite or result exists yet.

📖 **Documentation:** <https://mamuncseru.github.io/Causal-Discovery-Agent/>

## The question

> When a language model designs causal experiments, can it identify the graph
> with fewer samples than an exact Bayes-optimal designer, and if it can, is that
> because of what the variable names mean?

On a five-variable linear-Gaussian system the Bayes-optimal designer is not an
approximation: it can only be beaten by better priors, not by better inference.
Variable labels are the only channel through which a prior can enter, so the
design runs each world with meaningful and with scrambled labels. A purely
statistical arm gives identical results under both, which is the control that
makes any difference in the LLM arm attributable to the words.

## Headline result

**No results yet.** Nothing has been run. The [Results
page](https://mamuncseru.github.io/Causal-Discovery-Agent/results/) lists what
will be measured.

## Quick start

```bash
git clone https://github.com/mamuncseru/Causal-Discovery-Agent.git
cd Causal-Discovery-Agent
pip install numpy                 # the only package the current code imports
export PYTHONPATH="$PWD/src"

python -c "from cda.graph import enumerate_dags; print(len(enumerate_dags(5)))"   # 29281
```

`requirements.txt` also lists `torch`, `transformers` and `anthropic` for the
planned LLM backends; none of them is imported by the code that exists today.
There is no `tests/` directory yet, so `pytest` collects nothing.

## How the comparison is meant to be kept honest

These contracts are described in the source docstrings. The enforcement points
(`scoring.py`, `tests/test_contracts.py`, `tests/test_lab.py`) do not exist yet.

| Contract | Where it lives |
| --- | --- |
| **Scoring isolation:** agents may manipulate graphs (`graph.py`) but may never import the module that grades one (`scoring.py`) | Planned: `tests/test_contracts.py` checks the import graph |
| **Ground-truth isolation:** agents see `n_variables`, `labels` and returned batches, never `Environment.world` | `envs/base.py` interface; planned structural check |
| **Budget charged by the environment:** the lab, not the experimenter, counts samples and raises `BudgetExhausted` | `envs/lab.py` `Lab.run` |
| **Shared data handling:** one `Dataset.free_mask` and one data-summary module for every arm | `envs/base.py`; summary module planned |
| **Common random numbers:** the same experiment at the same point in two arms' histories returns the same rows | `envs/lab.py` `_stream` |

## Status

| Component | State |
| --- | --- |
| DAG utilities, Markov / interventional equivalence, CPDAG (`graph.py`) | ✅ Written |
| Environment interface, interventions, dataset (`envs/base.py`) | ✅ Written |
| Linear-Gaussian lab with analytic moments and budget (`envs/lab.py`) | ✅ Written |
| World generator with standardisation (`generator.py`) | ⏳ Not started |
| Exact posterior over DAGs (`belief/`) | ⏳ Not started (empty package) |
| Experimenters: Bayes-optimal designer, baselines, LLM arm (`agents/`) | ⏳ Not started (empty package) |
| LLM backends: mock, Hugging Face, Anthropic (`backends/`) | ⏳ Not started (empty package) |
| Scoring, contract tests, benchmark runs | ⏳ Not started |

The docstrings refer to a `ROADMAP.md` with the full plan and limitations; it has
not been written yet. The [Roadmap
page](https://mamuncseru.github.io/Causal-Discovery-Agent/roadmap/) collects what
the code says is planned.

## Layout

```
src/cda/
  graph.py      DAGs, Markov and I-equivalence, enumeration, CPDAG
  envs/
    base.py     Intervention, Batch, Dataset, Environment interface
    lab.py      linear-Gaussian World, sampler, analytic moments, budgeted Lab
  agents/       (empty) experimenters
  belief/       (empty) exact posterior over graphs
  backends/     (empty) LLM backends
runs/           future JSON reports (only .gitkeep for now)
docs/           this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
