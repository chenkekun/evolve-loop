# evolve-loop

**A closed-loop framework for reproducible self-evaluation, agenda generation, and rollback-safe iteration over model artifacts.**

Every round of work is treated as a hypothesis with an externally recomputable criterion: an artifact is produced, a judge re-derives the numbers from disk without trusting the producer, a failure is attributed, and the next item enters the agenda. Nothing is promoted on the strength of a self-report.

[![verify](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-MIT-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

**English** | [简体中文](README.zh-CN.md)

```bash
python3 -m py_compile *.py
python3 selfeval.py --help
python3 agenda.py --help
python3 closed_loop.py --help
```

## What is in the box

| Module | Responsibility |
|---|---|
| `ruler-v1.json` | The ruler: a frozen set of metrics, gates, and reference thresholds. Thresholds are *reference only* — the code surfaces numbers and never auto-promotes or auto-fails. |
| `selfeval.py` | Evaluates the metrics that can be computed now, records `pending` for metrics not yet available, appends to the ledger, and emits a verdict from an explicit decision record. |
| `agenda.py` | Builds the next agenda from four read-only sources (open loops, previous hypotheses, ruler gaps, operator notes), scores candidates by value × verifiability ÷ cost, and **rejects any item without an objective criterion**. |
| `closed_loop.py` | The execution path: run a real task → independently recompute the evidence → attribute failure → next agenda. Supports integrity and regression tasks. |
| `closed_loop_ext.py`, `closed_loop_tools.py`, `closed_loop_audit.py` | Extensions for additional task types, evidence tooling, and negative controls that prove the judge can actually return FAIL. |
| `tokguard.py` | Vocabulary id-space hygiene: append-only ids, retired ids never reused, mapping and validation of proposals. |
| `loop.sh` | One-command daily sweep: back up the ledger → self-evaluate → audit for idle output → print the agenda. |

## Design principles

- **Honest accounting.** Metrics that are not yet available are recorded as pending rather than approximated.
- **Decisions, not thresholds.** The ruler states reference values; promotion and rollback are recorded decisions, not code branches. With no decision on file, the verdict is `pending`.
- **External recomputation.** Every criterion must be re-derivable from disk by any independent script; model self-evaluation is not evidence.
- **Rollback is first-class.** Every recorded experiment carries a before/after reference and a recipe pointer, so a regression can be reverted by pointer without touching weights.
- **Read-only by default.** The framework reads the state store without mutating it and leaves model directories untouched.

## Status

The framework and its evaluation path are implemented and exercised. Training-coupled metrics are declared as pending until compute is available. The repository provides a methodology reference for reproducible iteration.

## License

MIT

[![last commit](https://img.shields.io/github/last-commit/chenkekun/evolve-loop?style=flat-square)](https://github.com/chenkekun/evolve-loop/commits/main)
