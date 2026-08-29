from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "reports" / "notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)
    notebooks = sorted((root / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    if len(notebooks) != 9:
        raise RuntimeError(f"expected 9 notebooks, found {len(notebooks)}")
    for path in notebooks:
        with path.open() as handle:
            notebook = nbformat.read(handle, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=240,
            kernel_name="python3",
            resources={"metadata": {"path": str(root)}},
        )
        client.execute()
        output = output_dir / path.name
        with output.open("w") as handle:
            nbformat.write(notebook, handle)
        print(f"executed {path.name}")


if __name__ == "__main__":
    main()
