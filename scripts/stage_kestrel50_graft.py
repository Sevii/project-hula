"""Stage the two-arm Kestrel-50M comparison. Only selected inputs enter the image."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

AUDIT = "docs/audits/kestrel25_300m_preflight.json"
EXTRA = (
    AUDIT,
    "docs/audits/kestrel25_spectral_v1_init.json",
    "scripts/kestrel50_graft.py",
    "scripts/kestrel_starter.py",
    "scripts/kestrel_bc.py",
    "scripts/stage_kestrel50_graft.py",
    "shared/evaluation/__init__.py",
    "shared/evaluation/manifest.py",
    "shared/evaluation/lua_exec.py",
    "shared/evaluation/python_tasks.py",
    "shared/posttrain/__init__.py",
    "shared/posttrain/verifiers/__init__.py",
    "shared/posttrain/verifiers/prontoqa.py",
    *(
        f"shared/spectral_graft/{name}.py"
        for name in (
            "__init__",
            "cohorts",
            "comparison",
            "initialization",
            "pilot",
            "rules",
        )
    ),
)
LAUNCHER = "scripts/modal_kestrel50_graft.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage():
    from scripts.stage_kestrel_bc import BUNDLE, lua_inputs

    parent = Path("outputs/spectral_graft/kestrel50")
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="stage-", dir=parent))
    sources = set(EXTRA) | {
        "models/__init__.py",
        "scripts/modal_mantis.py",
        "data/lua_sft/tokenizer.json",
        *(
            f"shared/{m}.py"
            for m in (
                "__init__",
                "blocks",
                "model_api",
                "data",
                "muon",
                "optim",
                "provenance",
                "telemetry",
            )
        ),
    }
    for package in (
        "shared/kernels",
        "models/kestrel25",
        "models/kestrel50",
        "models/trapdoor24",
        "models/mantis_turbo",
        "models/mantis50",
    ):
        sources.update(
            str(p)
            for p in Path(package).rglob("*")
            if p.suffix in {".py", ".cu", ".cuh"} and "tests" not in p.parts
        )
    for name in sorted(sources | {LAUNCHER, "README.md", "pyproject.toml", "uv.lock"}):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, folder / name)
    shutil.copyfile(BUNDLE / "qwen.pt", folder / "qwen.pt")
    (folder / "lua.json").write_text(json.dumps(lua_inputs()))
    files = {
        name: sha(folder / name) for name in sorted(sources | {"qwen.pt", "lua.json"})
    }
    pins = json.loads(Path(AUDIT).read_text())["stage"]["files"]
    for name in ("qwen.pt", "lua.json", "data/lua_sft/tokenizer.json"):
        if files[name] != pins[name]:
            raise ValueError(f"Input changed: {name}")
    meta = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "launcher": sha(folder / LAUNCHER),
        "lock": sha(folder / "uv.lock"),
        "files": files,
    }
    (folder / "stage.json").write_text(json.dumps(meta, indent=2) + "\n")
    return folder.resolve()


if __name__ == "__main__":
    print(stage())
