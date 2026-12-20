"""Tracking facade for the D501 ML pipeline.

The default backend is the existing local artifact store. Set
``D501_TRACKING_BACKEND=comet`` or ``D501_TRACKING_BACKEND=trackio`` to publish
experiments and artifacts to a hosted tracker. Credentials are read from
environment variables and are never stored in this repository.

Comet and Trackio are hosted alternatives because W&B access through CoreWeave
Forge was unavailable. Trackio is the Hugging Face option; it records the
pipeline's own runs and artifacts and does not import or reproduce W&B data.
This substitution needs to be disclosed because the course rubric names W&B.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

from . import local_tracking


def _backend() -> str:
    backend = os.environ.get("D501_TRACKING_BACKEND", "local").strip().lower()
    if backend not in {"local", "comet", "trackio"}:
        raise ValueError(
            "D501_TRACKING_BACKEND must be 'local', 'comet', or 'trackio'."
        )
    return backend


def _comet_settings() -> tuple[str | None, str]:
    return os.environ.get("COMET_WORKSPACE"), os.environ.get(
        "COMET_PROJECT_NAME", "nyc_airbnb"
    )


def _trackio_settings() -> tuple[str, str | None]:
    static_sync = _trackio_space_sdk() == "static"
    space_variable = "TRACKIO_SYNC_SPACE_ID" if static_sync else "TRACKIO_SPACE_ID"
    return (
        os.environ.get("TRACKIO_PROJECT", "nyc_airbnb"),
        os.environ.get(space_variable, "RAires/d501-trackio-static"),
    )


def _trackio_space_sdk() -> str:
    sdk = os.environ.get("TRACKIO_SPACE_SDK", "gradio").strip().lower()
    if sdk not in {"gradio", "static"}:
        raise ValueError("TRACKIO_SPACE_SDK must be 'gradio' or 'static'.")
    return sdk


def _start_comet(job_type: str | None = None):
    try:
        import comet_ml
    except ImportError as error:
        raise RuntimeError(
            "Comet tracking was selected, but comet-ml is not installed in "
            "this MLflow component environment."
        ) from error

    workspace, project_name = _comet_settings()
    experiment = comet_ml.start(
        workspace=workspace,
        project_name=project_name,
        online=True,
    )
    if job_type:
        experiment.add_tag(job_type)
    return experiment


class CometArtifact:
    def __init__(self, name: str, type: str, description: str = "", metadata=None):
        self.name = name
        self.type = type
        self.description = description
        self.metadata = dict(metadata or {})
        self._files: list[tuple[Path, str | None]] = []
        self.aliases: list[str] = []

    def add_file(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        self._files.append((source, name))

    def add_dir(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_dir():
            raise NotADirectoryError(source)
        self._files.append((source, name or source.name))


class CometResolvedArtifact:
    def __init__(self, logged_artifact):
        self.logged_artifact = logged_artifact
        self._download_root: Path | None = None

    def download(self) -> str:
        if self._download_root is None:
            self._download_root = Path(tempfile.mkdtemp(prefix="d501-comet-artifact-"))
            self.logged_artifact.download(local_path=str(self._download_root))
        return str(self._download_root)

    def file(self) -> str:
        root = Path(self.download())
        files = [path for path in root.rglob("*") if path.is_file()]
        if len(files) != 1:
            raise ValueError(
                f"Expected one file in artifact {self.logged_artifact.name!r}, "
                f"found {len(files)}. Use download() for a multi-file artifact."
            )
        return str(files[0])


class CometRun:
    def __init__(self, job_type: str):
        self.experiment = _start_comet(job_type)
        self.config = _ConfigDict()
        self.summary: dict = {}

    def use_artifact(self, reference: str) -> CometResolvedArtifact:
        if ":" in reference:
            name, version_or_alias = reference.rsplit(":", 1)
        else:
            name, version_or_alias = reference, "latest"
        workspace, _ = _comet_settings()
        artifact = self.experiment.get_artifact(
            artifact_name=name,
            workspace=workspace,
            version_or_alias=version_or_alias,
        )
        return CometResolvedArtifact(artifact)

    def log_artifact(self, artifact: CometArtifact):
        import comet_ml

        aliases = sorted(set(["latest", *artifact.aliases]))
        metadata = {"description": artifact.description, **artifact.metadata}
        comet_artifact = comet_ml.Artifact(
            name=artifact.name,
            artifact_type=artifact.type,
            aliases=aliases,
            metadata=metadata,
        )
        for source, logical_path in artifact._files:
            comet_artifact.add(str(source), logical_path=logical_path)
        return self.experiment.log_artifact(comet_artifact)

    def log(self, values: dict) -> None:
        import matplotlib.pyplot as plt

        for key, value in values.items():
            if hasattr(value, "savefig"):
                with tempfile.TemporaryDirectory(prefix="d501-comet-figure-") as temp_dir:
                    image_path = Path(temp_dir) / f"{key}.png"
                    value.savefig(image_path, bbox_inches="tight")
                    self.experiment.log_asset(str(image_path), file_name=image_path.name)
                plt.close(value)
            else:
                self.experiment.log_metric(key, value)

    def finish(self) -> None:
        if self.config:
            self.experiment.log_parameters(self.config)
        if self.summary:
            self.experiment.log_metrics(self.summary)
        self.experiment.end()


class TrackioArtifact:
    """Artifact assembled before it is registered by Trackio."""

    def __init__(self, name: str, type: str, description: str = "", metadata=None):
        self.name = name
        self.type = type
        self.description = description
        self.metadata = dict(metadata or {})
        self.aliases: list[str] = []
        self._files: list[tuple[Path, bool]] = []

    def add_file(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        self._files.append((source, False))

    def add_dir(self, local_path: str, name: str | None = None) -> None:
        source = Path(local_path).resolve()
        if not source.is_dir():
            raise NotADirectoryError(source)
        self._files.append((source, True))


class TrackioResolvedArtifact:
    """Trackio artifact adapter with the file/download methods used by the pipeline."""

    def __init__(self, artifact):
        self.artifact = artifact
        self._download_root: Path | None = None

    def download(self) -> str:
        if self._download_root is None:
            downloaded = self.artifact.download()
            self._download_root = Path(downloaded).resolve()
        return str(self._download_root)

    def file(self) -> str:
        root = Path(self.download())
        if root.is_file():
            return str(root)
        files = [path for path in root.rglob("*") if path.is_file()]
        if len(files) != 1:
            raise ValueError(
                f"Expected one file in artifact {self.artifact.name!r}, "
                f"found {len(files)}. Use download() for a multi-file artifact."
            )
        return str(files[0])


class TrackioRun:
    """Hugging Face Trackio adapter replacing the unavailable W&B path.

    This preserves the pipeline's tracking calls, but it is a platform
    substitution for evaluation evidence, not a W&B-compatible project.
    """

    def __init__(self, job_type: str):
        try:
            import trackio
        except ImportError as error:
            raise RuntimeError(
                "Trackio tracking was selected, but trackio is not installed in "
                "this MLflow component environment."
            ) from error

        self.trackio = trackio
        self.job_type = job_type
        self.project, self.space_id = _trackio_settings()
        self.config = _ConfigDict()
        self.summary: dict = {}
        self._run = None

    def _ensure_run(self):
        if self._run is None:
            options = {
                "project": self.project,
                "name": f"{self.job_type}-{uuid4().hex[:8]}",
                "group": self.job_type,
                "config": dict(self.config),
            }
            if self.space_id and _trackio_space_sdk() != "static":
                options["space_id"] = self.space_id
            self._run = self.trackio.init(**options)
        return self._run

    def use_artifact(self, reference: str) -> TrackioResolvedArtifact:
        self._ensure_run()
        return TrackioResolvedArtifact(self.trackio.use_artifact(reference))

    def log_artifact(self, artifact):
        self._ensure_run()
        if isinstance(artifact, TrackioResolvedArtifact):
            return self.trackio.log_artifact(artifact.artifact)

        trackio_artifact = self.trackio.Artifact(
            name=artifact.name,
            type=artifact.type,
            description=artifact.description,
            metadata=artifact.metadata,
        )
        for source, is_directory in artifact._files:
            if is_directory:
                trackio_artifact.add_dir(str(source))
            else:
                trackio_artifact.add_file(str(source))
        return self.trackio.log_artifact(
            trackio_artifact,
            aliases=sorted(set(artifact.aliases)),
        )

    def log(self, values: dict) -> None:
        self._ensure_run()
        payload = {}
        for key, value in values.items():
            if hasattr(value, "savefig"):
                with tempfile.TemporaryDirectory(prefix="d501-trackio-figure-") as temp_dir:
                    image_path = Path(temp_dir) / f"{key}.png"
                    value.savefig(image_path, bbox_inches="tight")
                    self.trackio.log({key: self.trackio.Image(str(image_path))})
            else:
                payload[key] = value
        if payload:
            self.trackio.log(payload)

    def finish(self) -> None:
        if self._run is None and not self.config and not self.summary:
            return
        self._ensure_run()
        if self.summary:
            self.trackio.log(self.summary)
        self.trackio.finish()


class _ConfigDict(dict):
    def update(self, values=None, **kwargs):
        if values is not None and hasattr(values, "__dict__"):
            super().update(vars(values))
        elif values is not None:
            super().update(values)
        super().update(kwargs)


def init_run(job_type: str):
    backend = _backend()
    if backend == "comet":
        return CometRun(job_type)
    if backend == "trackio":
        return TrackioRun(job_type)
    return local_tracking.init_run(job_type)


def sync_trackio_static() -> None:
    """Publish local Trackio runs as a public, read-only static dashboard."""
    if _backend() != "trackio" or _trackio_space_sdk() != "static":
        return
    project, space_id = _trackio_settings()
    if not space_id:
        raise ValueError("TRACKIO_SPACE_ID is required for static Trackio sync.")

    try:
        import trackio
    except ImportError as error:
        raise RuntimeError(
            "Trackio static sync was selected, but trackio is not installed "
            "in the main MLflow environment."
        ) from error

    trackio.sync(project=project, space_id=space_id, sdk="static")


def Artifact(name: str, type: str, description: str = "", metadata=None):
    backend = _backend()
    if backend == "comet":
        return CometArtifact(name, type, description, metadata)
    if backend == "trackio":
        return TrackioArtifact(name, type, description, metadata)
    return local_tracking.Artifact(name, type, description, metadata)


def resolve_artifact(reference: str):
    backend = _backend()
    if backend == "local":
        return local_tracking.resolve_artifact(reference)
    if backend == "trackio":
        run = TrackioRun("artifact_lookup")
        try:
            return Path(run.use_artifact(reference).file())
        finally:
            run.finish()
    run = CometRun("artifact_lookup")
    try:
        return Path(run.use_artifact(reference).file())
    finally:
        run.finish()


def has_artifact_alias(name: str, alias: str) -> bool:
    backend = _backend()
    if backend == "local":
        return local_tracking.has_artifact_alias(name, alias)
    if backend == "trackio":
        run = TrackioRun("artifact_alias_check")
        try:
            run.use_artifact(f"{name}:{alias}")
            return True
        except (FileNotFoundError, ValueError):
            return False
        finally:
            run.finish()
    import comet_ml

    workspace, _ = _comet_settings()
    try:
        comet_ml.API().get_artifact(workspace, name, alias=alias)
        return True
    except Exception:
        return False


def set_artifact_alias(reference: str, alias: str) -> None:
    backend = _backend()
    if backend == "local":
        local_tracking.set_artifact_alias(reference, alias)
        return
    if backend == "trackio":
        run = TrackioRun("artifact_alias_update")
        try:
            artifact = run.use_artifact(reference).artifact
            downloaded_path = artifact.download()
            run.trackio.log_artifact(
                downloaded_path,
                name=artifact.name,
                type=artifact.type,
                aliases=[alias],
            )
        finally:
            run.finish()
        return
    import comet_ml

    name, version_or_alias = reference.rsplit(":", 1)
    workspace, _ = _comet_settings()
    artifact = comet_ml.API().get_artifact(
        workspace, name, alias=version_or_alias
    )
    artifact.update_aliases(sorted(set(artifact.aliases) | {alias}))
