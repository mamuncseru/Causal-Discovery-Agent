# Implementing an environment

Every system under study implements `cda.envs.base.Environment`. The interface
is deliberately small: an experimenter can only observe or intervene and pay
for samples out of one budget.

## The interface

```python
from cda.envs.base import Batch, Dataset, Environment, Intervention

class MyEnvironment(Environment):
    @property
    def n_variables(self) -> int:
        ...

    @property
    def labels(self) -> tuple[str, ...]:
        ...

    def reset(self) -> None:
        ...

    def run(self, intervention: Intervention, n_samples: int) -> Batch:
        ...

    @property
    def samples_used(self) -> int:
        ...

    @property
    def experiments_run(self) -> int:
        ...

    @property
    def world(self):
        """Full ground truth. Agents must not read this."""
        ...
```

See `src/cda/envs/lab.py` (`Lab`) for the reference linear-Gaussian
implementation.

## Rules every environment follows

- **Keep ground truth behind `world`.** Experimenters may read `n_variables`,
  `labels`, budget counters and the `Batch` returned by `run()`. They must
  never read `world`. That is the isolation contract (to be enforced
  structurally in `tests/test_contracts.py`).
- **Charge observation and intervention from one budget.** `OBSERVE` is just
  `Intervention()` with `targets=()`. The environment — not the agent — counts
  samples and raises `BudgetExhausted` if a call would overspend.
- **Return raw float arrays.** `Batch.data` has shape `(n_samples, n_variables)`
  in `float64`. Converting data to text for an LLM belongs in a single shared
  summary module, never inside an environment or agent, so every arm sees the
  same representation.
- **Use stochastic interventions.** Clamping `X_j` to a constant leaves it with
  zero variance, hiding its outgoing edges. `Intervention` carries both
  `values` and a positive `scale` (default `1.0`) so intervened variables keep
  variance while having their incoming arrows cut.
- **Record batches in a `Dataset`.** `Dataset.add(batch)` validates the column
  count and exposes `rows()`, `free_mask()`, `targets_used()` and
  `samples_by_regime()` uniformly across arms.
- **Preserve labels as the only semantic channel.** `labels` is a tuple of
  `n_variables` strings. Purely statistical arms ignore it; LLM arms may read
  it, which is how the meaningful-vs-scrambled-labels control works.

## Checking the free mask

Any likelihood or belief model should read `dataset.free_mask()` rather than
inspecting `Batch.intervention` ad hoc:

```python
import numpy as np
from cda.envs.base import Batch, Dataset, Intervention, OBSERVE

ds = Dataset(n_variables=3)
ds.add(Batch(OBSERVE, np.zeros((2, 3))))
ds.add(Batch(Intervention(targets=(1,), values=(2.0,)), np.zeros((2, 3))))
print(ds.free_mask().astype(int))
```

Rows under `do(X1:=+2.0)` have column 1 set to `False` (0) because variable 1's
own mechanism did not run, while columns 0 and 2 remain `True` (1).
