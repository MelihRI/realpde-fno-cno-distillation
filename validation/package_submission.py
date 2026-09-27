#!/usr/bin/env python3
"""Create a Codabench-portable submission zip with POSIX member paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path


REQUIRED_ROOT_MEMBERS = {
    "submission.py",
    "sim_real_fno_fp16.pth",
    "load_baseline.py",
    "rpde_baselines/",
    "_vendor/",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    args = parse_args()
    source = args.source_dir.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)

    members = sorted(source.rglob("*"), key=lambda path: path.relative_to(source).as_posix())
    with tempfile.NamedTemporaryFile(
        prefix=output.stem + "_",
        suffix=".tmp.zip",
        dir=output.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(
            temporary_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
            allowZip64=True,
        ) as archive:
            for path in members:
                relative = path.relative_to(source).as_posix()
                if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                    continue
                if path.is_dir():
                    archive.writestr(relative.rstrip("/") + "/", b"")
                else:
                    archive.write(path, arcname=relative)

        with zipfile.ZipFile(temporary_path) as archive:
            names = archive.namelist()
        missing = sorted(REQUIRED_ROOT_MEMBERS.difference(names))
        invalid = [name for name in names if "\\" in name or name.startswith("../")]
        if missing or invalid:
            raise ValueError(f"Invalid archive: missing={missing}, invalid={invalid[:5]}")
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(
        json.dumps(
            {
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "sha256": sha256(output),
                "entries": len(names),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
