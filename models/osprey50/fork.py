"""Fork a raw 1B Mantis-Raptor EMA checkpoint into an Osprey-50M initialization checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.osprey50.model import fork_raptor_checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True, help="Path to Mantis-Raptor EMA checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination Osprey-50M init checkpoint")
    parser.add_argument("--max-seq-len", type=int, default=32_768)
    parser.add_argument("--local-window", type=int, default=1_024)
    parser.add_argument("--audit-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = fork_raptor_checkpoint(
        args.donor,
        args.output,
        max_seq_len=args.max_seq_len,
        local_window=args.local_window,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
