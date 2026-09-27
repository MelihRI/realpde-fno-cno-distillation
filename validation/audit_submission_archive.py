#!/usr/bin/env python3
"""Audit and round-trip-extract a Codabench submission archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath


MAX_EXTRACTED_BYTES = 256 * 1024 * 1024
REQUIRED_ROOT_FILES = {"submission.py", "sim_real_fno_fp16.pth", "load_baseline.py"}
REQUIRED_ROOT_DIRS = {"rpde_baselines", "_vendor"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def source_files(root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if (
            not path.is_file()
            or "__pycache__" in relative.parts
            or path.suffix in {".pyc", ".pyo"}
        ):
            continue
        result[relative.as_posix()] = path
    return result


def main() -> None:
    args = parse_args()
    archive_path = args.archive.resolve()
    source = args.source_dir.resolve()
    extract = args.extract_dir.resolve()
    if not archive_path.is_file() or not source.is_dir():
        raise FileNotFoundError("Archive or source directory is missing")
    if extract.exists():
        raise FileExistsError(f"Refusing to overwrite extraction: {extract}")

    invalid_paths: list[str] = []
    duplicate_paths: list[str] = []
    casefold_paths: dict[str, str] = {}
    file_payload_hashes: dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        first_bad_crc = archive.testzip()
        if len(names) != len(set(names)):
            seen: set[str] = set()
            duplicate_paths = [name for name in names if name in seen or seen.add(name)]
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            if (
                not name
                or "\\" in name
                or name.startswith("/")
                or path.is_absolute()
                or ".." in path.parts
                or any(re.match(r"^[A-Za-z]:", part) for part in path.parts)
            ):
                invalid_paths.append(name)
            folded = name.casefold()
            if folded in casefold_paths and casefold_paths[folded] != name:
                duplicate_paths.append(name)
            casefold_paths[folded] = name
            if not member.is_dir():
                file_payload_hashes[name] = sha256_bytes(archive.read(member))
        extracted_bytes = sum(
            member.file_size for member in members if not member.is_dir()
        )
        root_files = {name for name in file_payload_hashes if "/" not in name}
        roots = {PurePosixPath(name).parts[0] for name in names if name}
        has_nested_root = not REQUIRED_ROOT_FILES.issubset(root_files)
        missing_root_files = sorted(REQUIRED_ROOT_FILES - root_files)
        missing_root_dirs = sorted(REQUIRED_ROOT_DIRS - roots)
        bytecode_members = [
            name
            for name in names
            if "__pycache__" in PurePosixPath(name).parts
            or PurePosixPath(name).suffix in {".pyc", ".pyo"}
        ]
        if (
            first_bad_crc is not None
            or invalid_paths
            or duplicate_paths
            or has_nested_root
            or missing_root_dirs
            or bytecode_members
            or extracted_bytes >= MAX_EXTRACTED_BYTES
        ):
            raise ValueError(
                "Archive contract failed: "
                f"crc={first_bad_crc}, invalid={invalid_paths[:3]}, "
                f"duplicates={duplicate_paths[:3]}, nested={has_nested_root}, "
                f"missing_dirs={missing_root_dirs}, bytecode={bytecode_members[:3]}, "
                f"extracted_bytes={extracted_bytes}"
            )
        extract.mkdir(parents=True)
        archive.extractall(extract)

    source_map = source_files(source)
    extracted_map = source_files(extract)
    source_paths = set(source_map)
    extracted_paths = set(extracted_map)
    archive_paths = set(file_payload_hashes)
    if source_paths != extracted_paths or source_paths != archive_paths:
        raise ValueError(
            "Round-trip path mismatch: "
            f"source_only={sorted(source_paths - extracted_paths)[:5]}, "
            f"extracted_only={sorted(extracted_paths - source_paths)[:5]}, "
            f"archive_delta={sorted(source_paths ^ archive_paths)[:5]}"
        )
    mismatched_hashes: list[str] = []
    for relative in sorted(source_paths):
        expected = sha256_file(source_map[relative])
        if (
            sha256_file(extracted_map[relative]) != expected
            or file_payload_hashes[relative] != expected
        ):
            mismatched_hashes.append(relative)
    if mismatched_hashes:
        raise ValueError(f"Round-trip hash mismatch: {mismatched_hashes[:5]}")

    payload = {
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256_file(archive_path),
        "entries": len(names),
        "files": len(source_paths),
        "extracted_bytes": extracted_bytes,
        "extracted_limit_bytes": MAX_EXTRACTED_BYTES,
        "crc_clean": first_bad_crc is None,
        "invalid_paths": invalid_paths,
        "duplicate_paths": duplicate_paths,
        "nested_root": has_nested_root,
        "missing_root_files": missing_root_files,
        "missing_root_dirs": missing_root_dirs,
        "bytecode_members": bytecode_members,
        "source_archive_extracted_paths_equal": True,
        "source_archive_extracted_hashes_equal": True,
        "extract_dir": str(extract),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
