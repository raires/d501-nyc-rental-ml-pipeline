"""Small local artifact store used when the hosted tracking service is unavailable.

The project keeps versioned artifacts and aliases on disk so the MLflow pipeline can
run without a W&B account. Nothing in this module contacts an external service.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _artifact_root() -> Path:
    configured = os.environ.get("D501_ARTIFACTS_DIR")
    if configured:
        root = Path(configured)
    else:
        root = Path(__file__).resolve().parents[2] / ".d501_artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _load_index(root: Path) -> dict:
    index_path = root / "index.json"
    if not index_path.exists():
        return {"artifacts": {}}
    with index_path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _save_index(root: Path, index: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=root, delete=False
    ) as stream:
        json.dump(index, stream, indent=2, sort_keys=True)
        temporary_path = Path(stream.name)
    temporary_path.replace(root / "index.json")


def _parse_ref(reference: str) -> tuple[str, str]:
    if ":" not in reference:
        raise ValueError(
            f"Artifact reference {reference!r} needs a version or alias, "
            "for example 'sample.csv:latest'."
        )
    return reference.rsplit(":", 1)


class LocalArtifact:
    """Artifact assembled locally before it is registered in the store."""

    def __init__(self, name: str, type: str, description: str = "", metadata=None):
        self.name = name
        self.type = type
        self.description = description
        self.metadata = metadata or {}
        self.aliases: list[str] = []
        self._files: list[tuple[Path, str]] = []

    def add_file(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        self._files.append((source, name or source.name))

    def add_dir(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_dir():
            raise NotADirectoryError(source)
        self._files.append((source, name or source.name))

    def wait(self):
        return self


class ResolvedArtifact:
    def __init__(self, path: Path):
        self.path = path

    def file(self) -> str:
        if self.path.is_file():
            return str(self.path)
        files = [
            path
            for path in self.path.rglob("*")
            if path.is_file() and path.name != "artifact.json"
        ]
        if len(files) != 1:
            raise ValueError(
                f"Expected one file in artifact {self.path}, found {len(files)}."
            )
        return str(files[0])

    def download(self) -> str:
        return str(self.path)


class LocalRun:
    def __init__(self, job_type: str):
        self.job_type = job_type
        self.id = uuid.uuid4().hex[:8]
        self.config = LocalConfig()
        self.summary = {}
        self._root = _artifact_root()
        self._run_dir = self._root / "runs" / self.id
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = datetime.now(timezone.utc).isoformat()

    def use_artifact(self, reference: str) -> ResolvedArtifact:
        return ResolvedArtifact(resolve_artifact(reference))

    def log_artifact(self, artifact: LocalArtifact):
        return log_artifact(artifact, self)

    def log(self, values: dict) -> None:
        logged = {}
        for key, value in values.items():
            if hasattr(value, "savefig"):
                image_path = self._run_dir / f"{key}.png"
                value.savefig(image_path, bbox_inches="tight")
                logged[key] = str(image_path)
            else:
                logged[key] = value
        self._write_run_record(logged_values=logged)

    def _write_run_record(self, logged_values=None) -> None:
        record = {
            "id": self.id,
            "job_type": self.job_type,
            "started_at": self._started_at,
            "config": dict(self.config),
            "summary": dict(self.summary),
            "logged_values": logged_values or {},
        }
        with (self._run_dir / "run.json").open("w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, default=str)

    def finish(self) -> None:
        self._write_run_record()


def init_run(job_type: str) -> LocalRun:
    return LocalRun(job_type)


class LocalConfig(dict):
    def update(self, values=None, **kwargs):
        if values is not None and hasattr(values, "__dict__"):
            super().update(vars(values))
        elif values is not None:
            super().update(values)
        super().update(kwargs)


def Artifact(name: str, type: str, description: str = "", metadata=None):
    return LocalArtifact(name, type, description, metadata)


def log_artifact(artifact: LocalArtifact, run: LocalRun | None = None) -> str:
    root = _artifact_root()
    index = _load_index(root)
    artifacts = index.setdefault("artifacts", {})
    entry = artifacts.setdefault(
        artifact.name, {"latest": None, "aliases": {}, "versions": []}
    )
    version_number = len(entry["versions"])
    version = f"v{version_number}"
    version_dir = root / artifact.name / version
    version_dir.mkdir(parents=True, exist_ok=False)

    for source, relative_name in artifact._files:
        destination = version_dir / relative_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)

    metadata = {
        "name": artifact.name,
        "type": artifact.type,
        "description": artifact.description,
        "metadata": artifact.metadata,
        "version": version,
        "logged_by": run.id if run else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with (version_dir / "artifact.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, default=str)

    entry["latest"] = version
    entry["versions"].append(version)
    for alias in artifact.aliases:
        entry["aliases"][alias] = version
    _save_index(root, index)
    return str(version_dir)


def resolve_artifact(reference: str) -> Path:
    name, requested_version = _parse_ref(reference)
    root = _artifact_root()
    index = _load_index(root)
    try:
        entry = index["artifacts"][name]
    except KeyError as error:
        raise FileNotFoundError(f"No local artifact named {name!r}.") from error

    version = entry["aliases"].get(requested_version, requested_version)
    if version == "latest":
        version = entry.get("latest")
    if version not in entry["versions"]:
        raise FileNotFoundError(
            f"Artifact {name!r} has no version or alias {requested_version!r}."
        )
    return root / name / version


def set_artifact_alias(reference: str, alias: str) -> None:
    name, requested_version = _parse_ref(reference)
    root = _artifact_root()
    index = _load_index(root)
    entry = index["artifacts"][name]
    version = entry["aliases"].get(requested_version, requested_version)
    if version == "latest":
        version = entry["latest"]
    if version not in entry["versions"]:
        raise FileNotFoundError(
            f"Artifact {name!r} has no version or alias {requested_version!r}."
        )
    entry["aliases"][alias] = version
    _save_index(root, index)


def has_artifact_alias(name: str, alias: str) -> bool:
    root = _artifact_root()
    entry = _load_index(root).get("artifacts", {}).get(name, {})
    return alias in entry.get("aliases", {})
