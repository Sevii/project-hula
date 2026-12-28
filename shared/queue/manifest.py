"""Declarative YAML/JSON job manifests and DAG validation for `hula-q`."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ALLOWED_GROUPS: tuple[str, ...] = ("gpu", "cpu")
_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_EXTERNAL_DEP_RE = re.compile(r"^(?:pueue:)?(\d+)$")


class ManifestError(ValueError):
    """Raised when a queue manifest is malformed or invalid."""


@dataclass
class JobSpec:
    name: str
    cmd: list[str]
    group: str = "gpu"
    depends_on: list[str] = field(default_factory=list)
    est_min: float = 0.0
    run_dir: str | None = None
    artifact: str | None = None
    requires_paths: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cmd": list(self.cmd),
            "group": self.group,
            "depends_on": list(self.depends_on),
            "est_min": self.est_min,
            "run_dir": self.run_dir,
            "artifact": self.artifact,
            "requires_paths": list(self.requires_paths),
            "env": dict(self.env),
            "description": self.description,
        }


@dataclass
class BatchManifest:
    batch: str
    jobs: list[JobSpec]
    snapshot: bool = True
    min_free_disk_gb: float = 10.0
    source_path: str | None = None

    def toposort_jobs(self) -> list[JobSpec]:
        """Return jobs in topological order (dependencies first). Raises ManifestError on cycles."""
        by_name = {j.name: j for j in self.jobs}
        indegree: dict[str, int] = {j.name: 0 for j in self.jobs}
        dependents: dict[str, list[str]] = {j.name: [] for j in self.jobs}

        for job in self.jobs:
            for dep in job.depends_on:
                if dep in by_name:
                    indegree[job.name] += 1
                    dependents[dep].append(job.name)

        # Preserve original manifest ordering among ready jobs.
        order_idx = {j.name: i for i, j in enumerate(self.jobs)}
        ready = sorted([name for name, deg in indegree.items() if deg == 0], key=order_idx.__getitem__)
        ordered: list[JobSpec] = []

        while ready:
            cur = ready.pop(0)
            ordered.append(by_name[cur])
            for nxt in dependents[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=order_idx.__getitem__)

        if len(ordered) != len(self.jobs):
            remaining = [name for name, deg in indegree.items() if deg > 0]
            raise ManifestError(f"Dependency cycle detected among jobs: {', '.join(remaining)}")

        return ordered


def parse_external_dep(dep: str) -> int | None:
    """Return integer pueue task ID if `dep` refers to an external task (e.g. 'pueue:12' or '12')."""
    m = _EXTERNAL_DEP_RE.match(dep.strip())
    return int(m.group(1)) if m else None


def _coerce_cmd(raw_cmd: Any, job_name: str) -> list[str]:
    if isinstance(raw_cmd, str):
        parts = shlex.split(raw_cmd)
    elif isinstance(raw_cmd, list) and all(isinstance(x, (str, int, float)) for x in raw_cmd):
        parts = [str(x) for x in raw_cmd]
    else:
        raise ManifestError(f"Job {job_name!r}: 'cmd' must be a non-empty list of strings or a shell string.")
    if not parts:
        raise ManifestError(f"Job {job_name!r}: 'cmd' cannot be empty.")
    return parts


def _coerce_str_list(raw: Any, field_name: str, job_name: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (str, int)):
        return [str(raw)]
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    raise ManifestError(f"Job {job_name!r}: {field_name!r} must be a list of strings.")


def validate_manifest_dict(data: dict[str, Any], *, source_path: str | None = None) -> BatchManifest:
    if not isinstance(data, dict):
        raise ManifestError("Manifest root must be a YAML/JSON mapping.")

    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ManifestError("Manifest must contain a non-empty 'jobs' list.")

    defaults = data.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ManifestError("'defaults' must be a mapping.")

    default_group = str(defaults.get("group", "gpu"))
    if default_group not in ALLOWED_GROUPS:
        raise ManifestError(f"defaults.group must be one of {ALLOWED_GROUPS}, got {default_group!r}.")

    default_env_raw = defaults.get("env") or {}
    if not isinstance(default_env_raw, dict):
        raise ManifestError("defaults.env must be a mapping.")
    default_env = {str(k): str(v) for k, v in default_env_raw.items()}

    batch_name = str(data.get("batch") or (Path(source_path).stem if source_path else "batch")).strip()
    if not batch_name:
        batch_name = "batch"
    batch_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", batch_name)

    snapshot = bool(defaults.get("snapshot", data.get("snapshot", True)))
    min_free_disk_gb = float(defaults.get("min_free_disk_gb", data.get("min_free_disk_gb", 10.0)))

    jobs: list[JobSpec] = []
    seen_names: set[str] = set()

    for idx, item in enumerate(raw_jobs):
        if not isinstance(item, dict):
            raise ManifestError(f"Job entry #{idx + 1} must be a mapping.")
        name = str(item.get("name", "")).strip()
        if not name or not _JOB_NAME_RE.match(name):
            raise ManifestError(
                f"Job entry #{idx + 1} has invalid name {name!r}; must match {_JOB_NAME_RE.pattern}."
            )
        if name in seen_names:
            raise ManifestError(f"Duplicate job name in manifest: {name!r}.")
        seen_names.add(name)

        group = str(item.get("group", default_group))
        if group not in ALLOWED_GROUPS:
            raise ManifestError(f"Job {name!r}: group must be one of {ALLOWED_GROUPS}, got {group!r}.")

        cmd = _coerce_cmd(item.get("cmd"), name)
        depends_on = _coerce_str_list(item.get("depends_on"), "depends_on", name)
        requires_paths = _coerce_str_list(item.get("requires_paths"), "requires_paths", name)

        job_env_raw = item.get("env") or {}
        if not isinstance(job_env_raw, dict):
            raise ManifestError(f"Job {name!r}: 'env' must be a mapping.")
        env = {**default_env, **{str(k): str(v) for k, v in job_env_raw.items()}}

        est_min = float(item.get("est_min", 0.0) or 0.0)
        run_dir = str(item["run_dir"]).strip() if item.get("run_dir") else None
        artifact = str(item["artifact"]).strip() if item.get("artifact") else None
        description = str(item.get("description", "")).strip()

        jobs.append(
            JobSpec(
                name=name,
                cmd=cmd,
                group=group,
                depends_on=depends_on,
                est_min=est_min,
                run_dir=run_dir,
                artifact=artifact,
                requires_paths=requires_paths,
                env=env,
                description=description,
            )
        )

    # Validate dependency targets exist (either in this batch or external pueue ID).
    for job in jobs:
        for dep in job.depends_on:
            if dep == job.name:
                raise ManifestError(f"Job {job.name!r} cannot depend on itself.")
            if dep not in seen_names and parse_external_dep(dep) is None:
                raise ManifestError(
                    f"Job {job.name!r}: unknown dependency {dep!r} "
                    "(must be another job name in this manifest or 'pueue:<id>')."
                )

    manifest = BatchManifest(
        batch=batch_name,
        jobs=jobs,
        snapshot=snapshot,
        min_free_disk_gb=min_free_disk_gb,
        source_path=source_path,
    )
    # Trigger cycle check eagerly.
    manifest.jobs = manifest.toposort_jobs()
    return manifest


def load_manifest(path: Path) -> BatchManifest:
    """Load and validate a YAML or JSON queue manifest."""
    if not path.is_file():
        raise ManifestError(f"Manifest file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    return validate_manifest_dict(data, source_path=str(path))


def build_single_job_manifest(
    *,
    name: str,
    cmd: list[str],
    group: str = "gpu",
    after: list[str] | None = None,
    est_min: float = 0.0,
    run_dir: str | None = None,
    artifact: str | None = None,
    requires_paths: list[str] | None = None,
    env: dict[str, str] | None = None,
    description: str = "",
    snapshot: bool = True,
    min_free_disk_gb: float = 10.0,
) -> BatchManifest:
    """Construct a validated single-job manifest for `hula-q add`."""
    return validate_manifest_dict(
        {
            "batch": name,
            "defaults": {"group": group, "snapshot": snapshot, "min_free_disk_gb": min_free_disk_gb},
            "jobs": [
                {
                    "name": name,
                    "group": group,
                    "cmd": cmd,
                    "depends_on": after or [],
                    "est_min": est_min,
                    "run_dir": run_dir,
                    "artifact": artifact,
                    "requires_paths": requires_paths or [],
                    "env": env or {},
                    "description": description,
                }
            ],
        }
    )
