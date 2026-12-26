# Getting Started

This page takes you from a fresh clone to a running lab and an enumerated space
of graphs. Nothing here needs a GPU, a model download or an API key.

!!! warning "Work in progress: early stage"
    Only the foundation exists: DAG and equivalence-class utilities
    (`cda.graph`), the environment interface (`cda.envs.base`) and the
    linear-Gaussian lab (`cda.envs.lab`). The `agents`, `belief` and `backends`
    packages are empty, and there is no world generator, scoring module, test
    suite or benchmark script yet. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- **NumPy.** It is the only third-party package the current code imports.
- `requirements.txt` also lists `scipy`, `pyyaml`, `matplotlib`, `torch`,
  `transformers`, `huggingface_hub` and `anthropic`. These are for planned
  parts of the project (the real LLM backends need `torch`/`transformers` or
  `anthropic`), and nothing that exists today imports them.

## Install

```bash
git clone https://github.com/mamuncseru/Causal-Discovery-Agent.git
cd Causal-Discovery-Agent

python -m venv .venv && source .venv/bin/activate
pip install numpy                 # or: pip install -r requirements.txt
```

There is no package to install. Put `src/` on the path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Check the import

```bash
python -c "from cda.graph import enumerate_dags; print(len(enumerate_dags(5)))"
```

```text
29281
```

That is every directed acyclic graph on five labelled nodes, the hypothesis
space the planned exact posterior will range over. It takes under a second
(0.81 s on our machine) and is cached after the first call.

## Step 2: About the tests

`pytest.ini` points at `tests/`, but that directory does not exist yet, so

```bash
python -m pytest -q
```

collects **0 tests** (pytest exits with code 5, "no tests collected"). The
docstrings name the tests that are planned: `tests/test_contracts.py` for the
import-graph isolation rule and `tests/test_lab.py` for the sampler and the
orientation of interventions.

## Step 3: Run the tutorials

The two [tutorials](tutorials/index.md) exercise everything that exists:

1. [Build a world in the lab](tutorials/build-a-world.md): define a world,
   observe, intervene, compare to the analytic moments, hit the budget.
2. [DAGs and equivalence classes](tutorials/equivalence-classes.md): enumerate
   graphs, measure Markov equivalence classes, find minimal intervention sets.

---

## What next

- Read the [Design Overview](end-to-end.md) for how the pieces are meant to fit.
- Read [Concepts](concepts.md) for interventions, equivalence and the contracts.
- See [Results](results.md) for what will be measured.
