# ADAPT-Agent 0.7.0 optimisation review

12 December 2026 · [main at 3b596ad](https://github.com/CodeHalwell/ADAPT-Agent/commit/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d) · [PyPI 0.7.0](https://pypi.org/project/adapt-agent/0.7.0/)

I reviewed candidate selection, scoring, validation, checkpoint reuse and
configuration replay. The wheel and source archive matched PyPI's SHA-256
hashes. All 79 files under `adapt_agent/` matched the checkout byte for byte.
The ten findings below reproduced on the wheel and the original checkout.
This working tree now includes fixes and regression tests for all ten.
The release remains unchanged. Source links below point to the reviewed commit.

## High priority

1. **Shared inputs can earn a verified result.**
   [Holdout resolution](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L2675)
   records a warning, while [verified](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L353)
   checks only significance and the basis name. A lookup table trained and
   validated on the same ten inputs scored 10/10 and returned `verified=True`.
   The [CLI verification gate](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/cli/__init__.py#L2234) accepts
   that flag. Reject overlap or remove shared inputs before computing a verdict.

2. **Reducing report storage can change the live agent.**
   [Trial acceptance](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L3785) and
   [validation](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L3008) fall back to
   comparing means when individual scores are unavailable. Five training wins
   and one win on ten validation cases gave p = 0.5 and rejection at
   `max_results=10`. With the cap at five, the same change was applied with
   no p-value, even with `allow_small_sample=False`. Retain all paired scores
   independently of output storage or decline to apply the change.

3. **Resuming can reuse scores from a different metric configuration.**
   [The checkpoint fingerprint](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L5393)
   omits values captured by functions, including
   [exact-match normalisation](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/metrics.py#L714).
   With `repeats=1`, a candidate returning `CORRECT` for `correct` scored 8/8
   after switching to strict matching on resume and 0/8 on a fresh run.
   [Adding a tag](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L5296) to a
   previously untagged run also allowed reuse. Use a new checkpoint path
   until the fingerprint includes scoring options and detects newly added tags.

4. **Changing the judge dispatch path changes the grading instructions.**
   [Per-row checks](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/evals.py#L267) pass the
   raw judge into [a new metric](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/metrics.py#L1129).
   A judge stub checking for both `judge_criteria` and `judge_rubric` saw
   them with `metrics="judge"` and neither with `metrics="checks"` and a
   `check="judge"` row. The same response scored 1.0 then 0.0 without an error.
   Pass the configured metric through both routes.

## Medium priority

| Finding | Reproduction and suggested change |
|---|---|
| [Cross-validation inserts zeroes](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/optimizers.py#L2384) | A perfect ten-row agent with no winning candidate scored 1.0 on both sides with one repeat and 0.0 with two. Measure the unchanged agent on these folds and reuse those scores for both sides. |
| [Strict comparisons miss deleted cases](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/reporting.py#L452) | With `max_results=1`, compare baseline IDs A, B, C with only A. `fail_on_missing=True` reported no missing rows or warnings. Reject truncated comparisons in strict mode by checking the retained count against `n_evaluated`. |
| [Tool-sequence grading fails on lists](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/metrics.py#L1172) | Nesting `expected_tools=["search"]` in a `tool_sequence` check scored a matching call at zero with an unhashable-list error. Moving the list onto the row scored 1.0. Test whether the key is hashable before cache lookup. |
| [CLI JSON loses baseline identity](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/cli/__init__.py#L1914) | Changing the model after export reduced the replay from 1.0 to 0.0. The library JSON flagged `model` as changed. CLI JSON reported no drift. Include the baseline fingerprint in CLI JSON. |
| [A throwing setter can leave its change live](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/parameters.py#L444) | A setter stored `bad` then raised. After `ParameterWriteError` the live value was still `bad`. Restore the failing binding as well as earlier writes and verify the restored snapshot. |
| [Strict numeric bounds accept strings](https://github.com/CodeHalwell/ADAPT-Agent/blob/3b596ad52f91a7ffe229f3c9f009f37d2e82ea3d/adapt_agent/optimization/parameters.py#L216) | Applying the string `"10.0"` to a parameter bounded between 0 and 1 succeeded. Reject non-numeric values on bounded parameters before invoking the setter. |

## Reproduce four verdict failures

From the repository root with the release wheel installed in `.venv`, run
the [offline diagnostic](check_verdicts.py) against each copy. The release printed four failures
and exited 1. The patched checkout passed all four and exited 0. Neither
command uses a model or API key.

```bash
.venv/bin/python -E examples/performance/check_verdicts.py
PYTHONPATH=. .venv/bin/python examples/performance/check_verdicts.py
```

The [performance examples](README.md) use separate inputs, keep all row
scores, run without checkpoints and reload the Python export into a fresh
agent. The final comparison is independent of the optimiser's validation flag.
