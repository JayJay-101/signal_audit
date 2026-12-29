"""Per-video stage status. A stage reruns only if its inputs (fingerprint) changed or it never finished."""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path


def write_text(path: Path, text: str) -> None:
    """Atomic write: a Colab disconnect never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_csv(path: Path, df) -> None:
    write_text(path, df.to_csv(index=False))


def fingerprint(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Manifest:
    def __init__(self, directory: Path):
        self.path = directory / "manifest.json"
        self.stages = read_json(self.path, {})

    def done(self, stage: str, fp: str) -> bool:
        s = self.stages.get(stage, {})
        return s.get("status") == "done" and s.get("fingerprint") == fp

    def run(self, stage: str, fp: str, fn, force: bool = False) -> None:
        if not force and self.done(stage, fp):
            print(f"[{stage}] cached")
            return
        print(f"[{stage}] running")
        started = time.time()
        entry = {"status": "running", "fingerprint": fp}
        self.stages[stage] = entry
        write_json(self.path, self.stages)
        try:
            fn()
        except BaseException as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                         traceback=traceback.format_exc())
            write_json(self.path, self.stages)
            raise
        entry.update(status="done", runtime_s=round(time.time() - started, 2))
        write_json(self.path, self.stages)
        print(f"[{stage}] done in {entry['runtime_s']}s")
