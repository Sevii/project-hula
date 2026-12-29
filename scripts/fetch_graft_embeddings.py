"""Download only pinned public tokenizers and BF16 input tables for the Hula screen."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    file: str
    tensor: str
    shape: tuple[int, int]
    tokenizer_sha256: str


SOURCES = {
    "qwen": Source(
        "Qwen/Qwen3.5-4B",
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "model.safetensors-00001-of-00002.safetensors",
        "model.language_model.embed_tokens.weight",
        (248320, 2560),
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    "nano": Source(
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        "model.safetensors",
        "backbone.embeddings.weight",
        (131072, 3136),
        "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    ),
    "ink": Source(
        "thinkingmachines/Inkling-2-Mini",
        "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "model-00001-of-00001.safetensors",
        "model.llm.embed.weight",
        (201024, 2304),
        "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    ),
}
CHUNK = 16 * 1024**2


def read_range(url, start, size):
    end = start + size - 1
    span = f"{start}-{end}"
    req = Request(
        f"{url}?download=true&range={span}", headers={"Range": f"bytes={span}"}
    )
    with urlopen(req, timeout=90) as response:
        if response.status != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {span}/"):
            raise ValueError("Server did not return the requested byte range")
        data = response.read(size + 1)
    if len(data) != size:
        raise OSError("Short or oversized response")
    return data


def locate(header, source):
    size = int.from_bytes(header[:8], "little")
    if not 0 < size <= len(header) - 8:
        raise ValueError("Incomplete safetensors header")
    entry = json.loads(header[8 : 8 + size])[source.tensor]
    lo, hi = entry["data_offsets"]
    if (
        entry["dtype"] != "BF16"
        or tuple(entry["shape"]) != source.shape
        or lo < 0
        or hi - lo != 2 * source.shape[0] * source.shape[1]
    ):
        raise ValueError("Unexpected input embedding format")
    return size + 8 + lo, hi - lo


def fetch(cache, key):
    src = SOURCES[key]
    out = cache / key
    out.mkdir(exist_ok=True, parents=True)
    base = f"https://huggingface.co/{src.repo}/resolve/{src.revision}/"
    tok = out / "tokenizer.json"
    if not tok.exists():
        with urlopen(base + tok.name, timeout=90) as response:
            data = response.read(64 * 1024**2)
        if hashlib.sha256(data).hexdigest() != src.tokenizer_sha256:
            raise ValueError("Unexpected tokenizer")
        tok.write_bytes(data)
    if hashlib.sha256(tok.read_bytes()).hexdigest() != src.tokenizer_sha256:
        raise ValueError("Wrong cached tokenizer")
    url = base + src.file
    start, length = locate(read_range(url, 0, 2**21), src)
    table = out / f"{src.revision}.bf16"
    if table.exists() and table.stat().st_size == length:
        print(key, "cached", flush=True)
        return
    partial = table.with_suffix(".partial")
    with partial.open("ab") as f:
        while f.tell() < length:
            offset = f.tell()
            size = min(CHUNK, length - offset)
            for attempt in range(5):
                try:
                    data = read_range(url, start + offset, size)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
            f.write(data)
            if offset % (CHUNK * 12) == 0:
                print(key, f"{f.tell() / length:.0%}", flush=True)
        if f.tell() != length:
            raise ValueError("Unexpected partial file length")
    partial.replace(table)
    print(key, "complete", length, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: fetch(args.cache, name), SOURCES))
