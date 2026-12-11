"""Execute the analysis notebooks top to bottom and save them with their outputs.

    python scripts/run_notebooks.py            # all notebooks in notebooks/
    python scripts/run_notebooks.py 03         # only those whose name starts with 03

The notebooks read results/ (or $PMNIST_RESULTS) and write their summary JSON and figures there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def run(path: Path, timeout: int = 600) -> None:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, path)
    print(f"executed {path.relative_to(ROOT)}")


def main() -> None:
    prefixes = sys.argv[1:]
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if not prefixes or any(path.name.startswith(p) for p in prefixes):
            run(path)


if __name__ == "__main__":
    main()
