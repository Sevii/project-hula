"""Stage only the audited v3 files from popos into a private Modal Volume."""

import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

MANIFEST = "2f623c4b590c17b8656b3f6cccf2d336e96b12e90d7a77c3a6449ac9d0a8832d"
SOURCE = "popos:Projects/hula_shards/shards_8k_kestrel_v3/"
DATA_VOLUME = f"hula-kestrel-v3-{MANIFEST[:8]}"


def fetch(paths, folder):
    subprocess.run(
        ["rsync", "-L", "--files-from=-", SOURCE, str(folder) + "/"],
        input="".join(f"{name}\n" for name in paths),
        text=True,
        check=True,
    )
    for name, sha in paths.items():
        with (folder / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != sha:
                raise ValueError(f"Dataset hash mismatch for {name}")


def main():
    volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True, version=2)
    existing = {entry.path.lstrip("/") for entry in volume.listdir("/", recursive=True)}
    with tempfile.TemporaryDirectory(prefix="hive-manifest-") as tmp:
        manifest = Path(tmp) / "MANIFEST.json"
        fetch({manifest.name: MANIFEST}, Path(tmp))
        spec = json.loads(manifest.read_text())
        tokenizer = Path("data/lua_sft/tokenizer.json")
        if (
            hashlib.sha256(tokenizer.read_bytes()).hexdigest()
            != spec["tokenizer_sha256"]
        ):
            raise ValueError("Local tokenizer differs from the pinned v3 tokenizer")
        pending = [name for name in spec["sha256"] if name not in existing]
        print(f"{len(pending)} of {len(spec['sha256'])} files to stage", flush=True)

        def stage(names):
            with tempfile.TemporaryDirectory(prefix="hive-data-") as directory:
                folder = Path(directory)
                fetch({name: spec["sha256"][name] for name in names}, folder)
                size = sum((folder / name).stat().st_size for name in names)
                print(f"Verified {names[0]} group ({size / 2**20:.1f} MiB)", flush=True)
                with volume.batch_upload() as batch:
                    for name in names:
                        batch.put_file(folder / name, "/" + name)
                print(
                    f"Uploaded {len(names)} files, {size / 2**20:.1f} MiB", flush=True
                )

        # Bound local staging space and overlap reading the next group with uploading.
        with ThreadPoolExecutor(max_workers=2) as pool:
            groups = [pending[i : i + 6] for i in range(0, len(pending), 6)]
            list(pool.map(stage, groups))
        if manifest.name not in existing:
            with volume.batch_upload() as batch:
                batch.put_file(manifest, "/" + manifest.name)
        print(f"Staged {DATA_VOLUME}. The trainer rechecks all hashes.", flush=True)


if __name__ == "__main__":
    main()
