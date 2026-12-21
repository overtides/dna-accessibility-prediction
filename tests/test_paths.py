# test_paths.py
# Test project-relative and absolute path resolution.

import sys
from pathlib import Path

# Add project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from paths import PROJECT_ROOT, resolve_path

def test_relative_path_resolves_from_project_root():
    result = resolve_path("reference/hg38.fa")

    assert result == PROJECT_ROOT / "reference/hg38.fa"


def test_absolute_path_is_preserved():
    absolute_path = PROJECT_ROOT / "reference/hg38.fa"

    result = resolve_path(absolute_path)

    assert result == absolute_path


def test_resolved_path_is_absolute():
    result = resolve_path("reference/hg38.fa")

    assert result.is_absolute()