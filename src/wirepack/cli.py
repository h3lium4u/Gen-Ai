"""Command-line interface for wirepack (`wirepack bench`, `wirepack inspect-csn`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from wirepack.adapters.odata import inspect_csn_entity
from wirepack.bench import main as bench_main


def _cmd_inspect_csn(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="wirepack inspect-csn")
    parser.add_argument("path", help="Path to compiled CAP CSN JSON file.")
    parser.add_argument("--entity", default=None, help="Specific entity name to inspect.")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON.",
    )
    args = parser.parse_args(argv)

    entities = inspect_csn_entity(args.path, entity_name=args.entity)
    if args.as_json:
        sys.stdout.write(json.dumps(entities, indent=2) + "\n")
        return 0

    if not entities:
        sys.stdout.write("No matching CSN entities found.\n")
        return 1

    for ent_name, fields in entities.items():
        sys.stdout.write(f"Entity: {ent_name}\n")
        for fname, meta in fields.items():
            key_mark = " [KEY]" if meta.get("key") else ""
            sys.stdout.write(
                f"  - {fname}: {meta.get('type')} -> {meta.get('edm_type')}{key_mark}\n"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Primary CLI entrypoint."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        sys.stdout.write(
            "Usage: wirepack <command> [options]\n\n"
            "Commands:\n"
            "  bench         Run Raw vs Wirepack benchmark suites\n"
            "  inspect-csn   Inspect compiled CAP CSN JSON entity fields\n"
        )
        return 0

    subcmd = args_list[0]
    rest = args_list[1:]
    if subcmd == "bench":
        return bench_main(rest)
    if subcmd == "inspect-csn":
        return _cmd_inspect_csn(rest)

    sys.stderr.write(f"Unknown wirepack subcommand: {subcmd}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
