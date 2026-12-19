#!/usr/bin/env python3
"""Run the self-contained checks and assert the published results.

Exit code is non-zero on any mismatch.
Run: python verify_all.py
Deps: standard library only
"""
import re
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
FAILURES = []


def run(args):
    p = subprocess.run([sys.executable] + args, cwd=HERE,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def check(name, ok, detail):
    print(f"[{name}] {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        FAILURES.append(name)


def main():
    # 1. compile every module
    rc, out = run(["-m", "py_compile", "agenda.py", "closed_loop.py", "selfeval.py", "tokguard.py"])
    check("1/5 modules compile", rc == 0, "agenda.py, closed_loop.py, selfeval.py, tokguard.py")

    # 2. CLI entry points
    ok = True
    for script in ("selfeval.py", "agenda.py", "closed_loop.py", "tokguard.py"):
        rc, _ = run([script, "--help"])
        ok = ok and rc == 0
    check("2/5 CLI entry points", ok, "all four --help exit 0")

    # 3. ckpt-integrity negative controls (7 synthetic bad ckpts + 1 positive control)
    rc, out = run(["closed_loop.py", "negative", "--task", "ckpt-integrity"])
    m = re.search(r"ckpt-integrity PASS \((\d+)/(\d+)", out)
    ok = rc == 0 and m is not None and m.group(1) == m.group(2) == "7"
    check("3/5 ckpt-integrity controls", ok,
          f"{m.group(1)}/{m.group(2)} bad ckpts judged FAIL, positive control PASS" if ok else out[:300])

    # 4. corpus-leak negative controls (5 synthetic leaked corpora + 1 positive control)
    rc, out = run(["closed_loop.py", "negative", "--task", "corpus-leak"])
    m = re.search(r"corpus-leak PASS \((\d+)/(\d+)", out)
    ok = rc == 0 and m is not None and m.group(1) == m.group(2) == "5"
    check("4/5 corpus-leak controls", ok,
          f"{m.group(1)}/{m.group(2)} leak fixtures judged FAIL, positive control PASS" if ok else out[:300])

    # 5. agenda generation works on a clean checkout
    rc, out = run(["agenda.py", "--top", "1"])
    ok = rc == 0 and "agenda-" in out
    check("5/5 agenda generation", ok, "agenda generated" if ok else out[:300])

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        return 1
    print("5/5 passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
