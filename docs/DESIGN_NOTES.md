# Design Notes

## No fabricated numbers

If a metric cannot be computed, it is recorded as pending. Estimation is not evidence, and an approximate value presented as measured is worse than an honest gap.

## External recomputation

Every criterion must be re-derivable from disk by any independent script. Model self-evaluation is never accepted as evidence, which is why the judge recomputes rather than reads a self-report.

## Rollback as a first-class operation

Every recorded experiment carries a before/after reference and a recipe pointer, so a regression can be reverted by pointer without touching weights.
