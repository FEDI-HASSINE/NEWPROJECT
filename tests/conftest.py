from pathlib import Path
import sys


# Ensure imports like `import app...` work even when pytest is launched from tests/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
