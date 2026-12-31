"""Stage only the audited `nextgen_1b_v1` shards from popos into a private Modal Volume."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

MANIFEST = "97093144932edf69b9050c823ce53a6c81234c9a3062b0f2e51eee80fdc10b17"
SOURCE = "popos:Projects/hula_shards/shards_8k_nextgen_v1/"
DATA_VOLUME = f"hula-nextgen-v1-{MANIFEST[:8]}"
TOKENIZER_PATH = Path("data/lua_sft/tokenizer.json")


def fetch(paths: dict[str, str], folder: Path, source: str = SOURCE) -> None:
    subprocess.run(
        ["rsync", "-L", "--files-from=-", source, str(folder) + "/"],
        input="".join(f"{name}\n" for name in paths),
        text=True,
        check=True,
    )
    for name, sha in paths.items():
        with (folder / name).open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
            if digest != sha:
                raise ValueError(f"Dataset hash mismatch for {name}: got {digest}, expected {sha}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=SOURCE, help="rsync source root on popos")
    ap.add_argument("--volume", default=DATA_VOLUME, help="target Modal Volume name")
    ap.add_argument("--workers", type=int, default=2, help="parallel fetch+upload workers")
    ap.add_argument("--batch-size", type=int, default=6, help="files per rsync+upload batch")
    ap.add_argument("--dry-run", action="store_true", help="verify manifest & list pending files without uploading")
    args = ap.parse_args(argv)

    volume = modal.Volume.from_name(args.volume, create_if_missing=True, version=2)
    existing = {entry.path.lstrip("/") for entry in volume.listdir("/", recursive=True)}

    with tempfile.TemporaryDirectory(prefix="nextgen-manifest-") as tmp:
        manifest = Path(tmp) / "MANIFEST.json"
        fetch({manifest.name: MANIFEST}, Path(tmp), source=args.source)
        spec = json.loads(manifest.read_text(encoding="utf-8"))
        if spec.get("recipe") != "nextgen_1b_v1":
            raise ValueError(f"Unexpected recipe in manifest: {spec.get('recipe')!r}")
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Missing local tokenizer: {TOKENIZER_PATH}")
        if hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest() != spec["tokenizer_sha256"]:
            raise ValueError("Local tokenizer differs from the pinned nextgen_1b_v1 tokenizer")

        pending = [name for name in spec["sha256"] if name not in existing]
        print(
            f"Volume {args.volume}: {len(pending)} of {len(spec['sha256'])} files pending "
            f"(manifest_present={manifest.name in existing})",
            flush=True,
        )
        if args.dry_run:
            return

        def stage(names: list[str]) -> None:
            with tempfile.TemporaryDirectory(prefix="nextgen-data-") as directory:
                folder = Path(directory)
                fetch({name: spec["sha256"][name] for name in names}, folder, source=args.source)
                size = sum((folder / name).stat().st_size for name in names)
                print(f"Verified {names[0]} (+{len(names) - 1} files, {size / 2**20:.1f} MiB)", flush=True)
                with volume.batch_upload() as batch:
                    for name in names:
                        batch.put_file(folder / name, "/" + name)
                print(f"Uploaded {len(names)} files ({size / 2**20:.1f} MiB)", flush=True)

        if pending:
            groups = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                list(pool.map(stage, groups))

        # Publish MANIFEST.json strictly last so `should_launch` guarantees atomic completeness.
        if manifest.name not in existing:
            with volume.batch_upload() as batch:
                batch.put_file(manifest, "/" + manifest.name)
        print(f"Staged {args.volume} ({len(spec['sha256'])} audited files + MANIFEST.json).", flush=True)


if __name__ == "__main__":
    main()
