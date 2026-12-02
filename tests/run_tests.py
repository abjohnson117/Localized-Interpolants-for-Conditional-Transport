"""Run every test_* function in tests/ (pytest also works:  python -m pytest tests)."""

import importlib
import pkgutil
import sys
import time
import traceback

import tests


def main():
    failed = 0
    for mod in sorted(m.name for m in pkgutil.iter_modules(tests.__path__) if m.name.startswith("test_")):
        m = importlib.import_module(f"tests.{mod}")
        for name in sorted(n for n in dir(m) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(m, name)()
                print(f"PASS  {mod}::{name}  ({time.time() - t0:.1f}s)", flush=True)
            except Exception:
                failed += 1
                print(f"FAIL  {mod}::{name}\n{traceback.format_exc()}", flush=True)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
