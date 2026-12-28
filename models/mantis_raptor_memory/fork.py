"""Fork a `mantis_raptor` Path A EMA checkpoint into a zero-gate `mantis_raptor_memory` checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.mantis_raptor_memory.model import fork_raptor_checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-events", type=int, default=64)
    parser.add_argument("--read-cycles", type=int, nargs="+", default=[2, 5, 8])
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args(argv)

    report = fork_raptor_checkpoint(
        args.donor,
        args.output,
        max_events=args.max_events,
        read_cycles=tuple(args.read_cycles),
        verify_parity=not args.skip_parity,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
