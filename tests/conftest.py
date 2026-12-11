import os
import sys
from pathlib import Path

# Cap joblib/loky workers for the whole test session. The ElasticNet baseline
# runs GridSearchCV(n_jobs=-1), which spawns one loky worker per CPU. On
# many-core Windows machines (seen at 28-32 workers, joblib 1.4.2 / loky 3.4.1)
# that pool intermittently deadlocks: every call is dispatched, the workers sit
# idle and the parent waits forever for results. A small pool never hits it and
# the test's grid is tiny anyway. loky reads this variable each time it sizes a
# pool, so setting it here -- before any test runs -- covers every n_jobs=-1 in
# the suite, including in the library code. An explicit value in the
# environment still wins. Real `proforma20q baselines` runs are unaffected.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

# Make the src/ package importable and the fixtures module available.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
