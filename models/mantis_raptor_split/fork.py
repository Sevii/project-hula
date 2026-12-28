"""Fork a raw `mantis_raptor` checkpoint into `mantis_raptor_split` and audit donor saturation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.mantis_raptor_split.config import SPLIT_FORMS
from models.mantis_raptor_split.model import fork_raptor_checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True, help="Raw mantis_raptor checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination Split checkpoint")
    parser.add_argument("--split-form", choices=SPLIT_FORMS, default="full")
    parser.add_argument("--split-lr-mult", type=float, default=1.0)
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args(argv)

    report = fork_raptor_checkpoint(
        args.donor,
        args.output,
        split_form=args.split_form,
        split_lr_mult=args.split_lr_mult,
        verify_parity=not args.skip_parity,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
