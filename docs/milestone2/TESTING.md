# How to run the tests

Run everything from the repository root.

The command in `README.md` (`discover -s tests`) runs only Milestone 1. It does not reach `tests/milestone2`.

## Milestone 1 (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Result on 2026-12-20: 103 tests passed.

## Milestone 2

Needs `torch` and `torchvision` (not listed in `requirements*.txt`) and `src` on `PYTHONPATH`. The project's Windows `.venv` has no torch, so use WSL, Linux or Colab.

General form:

```bash
PYTHONPATH=src python -B -m unittest discover -s tests/milestone2 -p "test_*.py" -v
```

Warning: this general form includes one test, `test_release_membership_order_and_exact_counts_on_synthetic_media_observations`, that reads the real TEST row manifest (which contains TEST labels). The script below skips it.

## Milestone 2 on this laptop (WSL, skips the TEST-label test)

The experiment tests need the system Matplotlib, so they run as a separate group. Paste this into PowerShell:

```powershell
$script = @'
import sys, unittest
group = sys.argv[1]
skip = "test_release_membership_order_and_exact_counts_on_synthetic_media_observations"
def cases(suite):
    for item in suite:
        yield from (cases(item) if isinstance(item, unittest.TestSuite) else [item])
found = cases(unittest.TestLoader().discover("tests/milestone2", pattern="test_*.py"))
chosen = [c for c in found
          if ("test_classification_experiments" in c.id()) == (group == "experiment") and not c.id().endswith(skip)]
result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(chosen))
sys.exit(not result.wasSuccessful())
'@
$python = '/home/ahmed/.venvs/robot-yolo/bin/python'
$script | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - prior
$script | wsl -d Ubuntu-24.04 --exec env PYTHONPATH=src:/usr/lib/python3/dist-packages PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - experiment
```

Expected: 182 tests pass in the first group and 18 in the second (PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130). The full suite has 201 tests; one is skipped on purpose.

Without torch (Windows `.venv`, `PYTHONPATH=src`), some tests are skipped and `test_classification_experiments` fails to import.
