# Budgets and common random numbers

Two mechanics in `src/cda/envs/lab.py` keep comparisons between experimenters
clean and low-variance: **producer-side budget accounting** and **regime-keyed
common random numbers**.

---

## Budget accounting

A `Lab` episode is configured with a total `sample_budget` and a default
`block_size` (200):

```python
lab = Lab(world, sample_budget=1000, block_size=200)
```

Every call to `lab.run(intervention, n_samples=None)`:

1. uses `block_size` if `n_samples` is omitted,
2. rejects `n_samples <= 0` or out-of-range target indices with `ValueError`,
3. raises `BudgetExhausted` if `n_samples > lab.budget_left`,
4. samples rows, appends a `Batch` to `lab.dataset`, and increments
   `samples_used`.

Observation (`OBSERVE`) is charged identically to an intervention. In the
planned benchmark runner, `BudgetExhausted` ends the episode; agents never
catch it, so an agent cannot discover the remaining budget by probing past it.

To inspect how a finished episode spent its budget:

- `lab.samples_used` and `lab.budget_left` give total counts.
- `lab.experiments_run` gives the number of `run()` calls (`lab.dataset.n_batches`).
- `lab.dataset.targets_used()` returns the distinct non-empty intervention
  target tuples in first-use order — the exact argument `graph.i_mec_size`
  expects.
- `lab.dataset.samples_by_regime()` maps each `intervention.key()` tuple
  `(targets, values, scale)` to total samples collected under that regime.

---

## Common random numbers

When two experimenters run on the same `World`, comparing them with a single
sequential RNG per episode introduces unnecessary noise: if arm A observes once
before intervening on `X1`, and arm B intervenes on `X1` immediately, their
`do(X1)` batches would draw from different parts of the RNG stream.

`Lab` avoids this with `_stream(world, intervention, index)` in
`src/cda/envs/lab.py`:

- Each `run()` hashes `(world.seed, world.condition, intervention.key(), index)`
  with `blake2b` (8 bytes) to seed a fresh `np.random.default_rng`.
- `index` is the 0-based count of how many times **that specific regime** has
  been run in the current episode, tracked in `lab._regime_counts`.
- `draw()` samples variables in `topological_order(world.adj)`, which breaks
  ties by smallest node index and is therefore deterministic.

As a result:

- Two arms that both run `do(X1:=+2.0)` for the first time on the same world
  get the **exact same rows**, regardless of what other experiments they ran
  earlier.
- Running the same regime a second time (`index = 1`) draws an independent
  batch.
- Calling `lab.reset()` clears `dataset`, `_used`, and `_regime_counts`, so a
  re-run reproduces the same sequence of batches.
- Changing `world.condition` (for example from `"scrambled"` to a meaningful
  label condition) changes the hash input, so paired comparisons across label
  conditions should keep that in mind when designing the runner.
