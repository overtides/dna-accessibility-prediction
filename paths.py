# paths.py
# Centralize project paths and resolve file paths relative to the project root.

from pathlib import Path

# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parent

# Main project directories
REFERENCE_DIR = PROJECT_ROOT / "reference"
RUNS_DIR = PROJECT_ROOT / "runs"
TESTS_DIR = PROJECT_ROOT / "tests"

# Reference genome
REFERENCE_GENOME = REFERENCE_DIR / "hg38.fa"

# Resolve relative paths from the project root.
def resolve_path(path):
    path = Path(path).expanduser()

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path