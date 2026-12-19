# Reproducible Results

All numbers below are produced by the self-contained scripts in this repository (Python standard library only, no GPU, no external state). Run with `python verify_all.py`, or run the checks individually as shown.

## 1. Module compilation

Script: `verify_all.py` — `py_compile` over `agenda.py`, `closed_loop.py`, `selfeval.py`, `tokguard.py`.

| Check | Result |
|---|---:|
| Modules compiled | 4 / 4 |

## 2. CLI entry points

| Script | `--help` exit code |
|---|---:|
| `selfeval.py` | 0 |
| `agenda.py` | 0 |
| `closed_loop.py` | 0 |
| `tokguard.py` | 0 |

## 3. Checkpoint integrity controls

Script: `python closed_loop.py negative --task ckpt-integrity` — synthetic checkpoints created on disk, then independently re-judged.

| Check | Result |
|---|---:|
| Malformed checkpoints judged FAIL | 7 / 7 |
| Positive control judged PASS | 1 / 1 |

Covers: truncated weights, parameter-count mismatch, rank mismatch, tensor-count mismatch, multiple weight files, empty evidence, tampered fingerprint.

## 4. Corpus leak controls

Script: `python closed_loop.py negative --task corpus-leak` — synthetic corpora created on disk, then independently re-judged.

| Check | Result |
|---|---:|
| Leak fixtures judged FAIL | 5 / 5 |
| Positive control judged PASS | 1 / 1 |

Covers: verbatim answer copy, partial shingle overlap, training self-duplication, empty evidence, tampered fingerprint.

## 5. Agenda generation

Script: `python agenda.py --top 1` — generates `agenda-YYYYMMDD.json` from the configured read-only sources.

| Check | Result |
|---|---:|
| Agenda generated | yes |

## Environment

Python 3.10–3.12, standard library only. `verify_all.py` asserts every result in this file and exits non-zero on any mismatch.
