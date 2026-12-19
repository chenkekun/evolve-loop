# Testing

The repository's CI compiles every module and checks that the command-line entry points are importable:

```bash
python3 -m py_compile *.py
python3 selfeval.py --help
python3 agenda.py --help
python3 closed_loop.py --help
```

The negative-control path in `closed_loop.py` demonstrates that the judge can return FAIL; it is exercised as part of the module's own checks.
