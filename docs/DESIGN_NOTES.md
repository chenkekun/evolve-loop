# Design Notes

## Honest accounting

Metrics that are not yet available are recorded as pending rather than approximated, so every recorded value is either measured or explicitly deferred.

## External recomputation

Every criterion is re-derivable from disk by an independent script. The judge recomputes evidence rather than reading a self-report, which keeps the evaluation path auditable.

## Rollback as a first-class operation

Every recorded experiment carries a before/after reference and a recipe pointer, so a regression can be reverted by pointer without touching weights.
