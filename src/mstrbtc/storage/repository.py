from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd


class ResearchStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.processed = self.root / "data" / "processed"
        self.processed.mkdir(parents=True, exist_ok=True)
        self.database = self.processed / "catalog.duckdb"

    def write_frame(self, name: str, frame: pd.DataFrame, metadata: dict[str, object]) -> Path:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise ValueError("dataset name must be a safe SQL identifier")
        path = self.processed / f"{name}.parquet"
        frame.to_parquet(path, index=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {
            "dataset": name,
            "generated_at": datetime.now(UTC).isoformat(),
            "sha256": digest,
            "rows": len(frame),
            "columns": list(frame.columns),
            "python": platform.python_version(),
            "git_commit": self._git_commit(),
            **metadata,
        }
        manifest_path = self.processed / f"{name}.manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        escaped_path = str(path).replace("'", "''")
        with duckdb.connect(str(self.database)) as con:
            con.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{escaped_path}')"
            )
        return path

    def _git_commit(self) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=self.root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
