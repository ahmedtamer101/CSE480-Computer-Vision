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

Expected: 182 tests pass in the first group and 18 in the second (PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130). At that stage the full suite had 201 tests; one is skipped on purpose. The suite has grown since: it now has 383 tests (382 run, one skipped on purpose); use the six-group commands in "Full Milestone 2 suite (current)" below.

Without torch (Windows `.venv`, `PYTHONPATH=src`), some tests are skipped and `test_classification_experiments` fails to import.

## Full Milestone 2 suite (current)

The Milestone 2 tests run in six groups, with the selection script of the Phase 8 handover (`docs/milestone2/PHASE_8_FINAL_EVALUATION_HANDOVER.md`). The `prior` group also holds the three report test modules (`test_report_assets`, `test_report_demo`, `test_report_diagrams`, 26 tests); there is no separate `report` group in the handover script. Sixteen of the `prior` tests draw plots and are skipped ("Matplotlib is required") unless the system Matplotlib is on the path, so run every group, `prior` included, with `PYTHONPATH=src:/usr/lib/python3/dist-packages` (`$plots`). The network is disabled with `unshare -rn`, and the one test that reads TEST labels is left out, as before.

Paste this into PowerShell from the repository root. Set `$python` to the WSL Python that has PyTorch, TorchVision and pycocotools.

```powershell
$script = @'
import sys, unittest
group = sys.argv[1]
skip = "test_release_membership_order_and_exact_counts_on_synthetic_media_observations"
def cases(suite):
    for item in suite:
        yield from (cases(item) if isinstance(item, unittest.TestSuite) else [item])
def kind(name):
    module = name.split(".")[0]
    if module.startswith("test_final"):
        return "final"
    if module.startswith("test_instance"):
        return "instance"
    if module.startswith("test_segmentation"):
        return "segmentation"
    if "test_classification_search" in name or "test_search_training" in name:
        return "search"
    return "experiment" if "test_classification_experiments" in name else "prior"
found = cases(unittest.TestLoader().discover("tests/milestone2", pattern="test_*.py"))
chosen = [c for c in found if kind(c.id()) == group and not c.id().endswith(skip)]
result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(chosen))
sys.exit(not result.wasSuccessful())
'@
$python = 'python3'   # the WSL Python with PyTorch, TorchVision and pycocotools
$plots = 'src:/usr/lib/python3/dist-packages'
foreach ($group in 'prior', 'experiment', 'search', 'segmentation', 'instance', 'final') {
    $script | wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=$plots PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B - $group
}
```

To run only the report tests:

```powershell
wsl -d Ubuntu-24.04 --exec unshare -rn env PYTHONPATH=src:/usr/lib/python3/dist-packages PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $python -B -m unittest tests.milestone2.test_report_assets tests.milestone2.test_report_demo tests.milestone2.test_report_diagrams
```

Result on 2026-12-22 (Milestone 1 in the Windows `.venv`, Python 3.14.7; Milestone 2 in WSL Ubuntu 24.04, Python 3.12.3, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, Matplotlib 3.6.3, pycocotools 2.0.11, network disabled):

| Suite or group | Tests run | Passed | Failed | Skipped |
|---|---|---|---|---|
| Milestone 1 (`discover -s tests`) | 103 | 103 | 0 | 0 |
| Milestone 2 `prior` (includes the 26 report tests) | 208 | 208 | 0 | 0 |
| Milestone 2 `experiment` | 18 | 18 | 0 | 0 |
| Milestone 2 `search` | 47 | 47 | 0 | 0 |
| Milestone 2 `segmentation` | 39 | 39 | 0 | 0 |
| Milestone 2 `instance` | 44 | 44 | 0 | 0 |
| Milestone 2 `final` | 26 | 26 | 0 | 0 |
| **Total** | **485** | **485** | **0** | **0** |

Milestone 2 alone: 382 tests run and pass. With `PYTHONPATH=src` only (the `prior` command of the Phase 8 handover), `prior` still runs 208 tests but skips 16 of them.
