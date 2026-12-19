# Testing

```bash
python verify_all.py
```

`verify_all.py` compiles every module, checks the CLI entry points, runs the checkpoint-integrity and corpus-leak negative controls, and generates an agenda. It exits non-zero on any mismatch.

CI runs `verify_all.py` on Python 3.10 and 3.12.
