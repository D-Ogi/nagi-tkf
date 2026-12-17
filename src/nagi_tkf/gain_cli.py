"""CLI entry points for demand-aware GAIN projection and cross-document cataloging."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Iterable, Sequence, Tuple

from . import core, gain, gain_catalog


def add_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    group = sub.add_parser("gain", help="Project, audit, compare, or catalog formal v1-rc1 working sets")
    cmds = group.add_subparsers(dest="action", required=True)

    def _add(name: str, help_text: str, with_policy: bool = False) -> argparse.ArgumentParser:
        p = cmds.add_parser(name, help=help_text)
        p.set_defaults(func=run)
        if with_policy:
            defaults = gain.Policy()
            for field in (
                "max_records",
                "max_steps",
                "context_bytes",
                "metadata_bytes",
                "file_bytes",
                "review_limit",
            ):
                p.add_argument(
                    "--" + field.replace("_", "-"),
                    type=int,
                    default=getattr(defaults, field),
                )
            p.add_argument(
                "--goal",
                action="append",
                default=[],
                metavar="CLAIM_SHA256",
                help="Select only these claim SHA-256 IDs and their transitive premises.",
            )
        if name in ("build", "replay"):
            p.add_argument("--baseline", type=pathlib.Path, help="Require a strict gain over this baseline .ntkf")
            p.add_argument(
                "--want",
                action="append",
                default=[],
                metavar="CLAIM_SHA256",
                help="Requested new claim IDs permitted when comparing against --baseline",
            )
        return p

    p = _add("build", "Create a native 20-section v1-rc1 projection, preserving source", True)
    p.add_argument("file", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--receipt", type=pathlib.Path)

    p = _add("replay", "Rebuild projection from source + policy and compare exact bytes and receipt", True)
    p.add_argument("file", type=pathlib.Path)
    p.add_argument("projection", type=pathlib.Path)
    p.add_argument("receipt", type=pathlib.Path)

    p = _add("context", "Emit verified selected KOBJ records as bounded canonical ASCII JSONL", True)
    p.add_argument("file", type=pathlib.Path)

    p = _add("compare", "Evaluate replacing an older working .ntkf with a newer one without writing files")
    p.add_argument("old", type=pathlib.Path)
    p.add_argument("new", type=pathlib.Path)
    p.add_argument("--goal", action="append", default=[], metavar="CLAIM_SHA256")

    p = _add("catalog", "Group up to 64 verified .ntkf documents by scoped claim")
    p.add_argument("files", nargs="+", type=pathlib.Path)
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--sources", type=int, default=4)
    p.add_argument("--max-bytes", type=int, default=65_536)
    p.add_argument(
        "--include-review",
        action="store_true",
        help="Include candidate claims held for review before policy selection",
    )


def save_exclusive(outputs: Sequence[Tuple[pathlib.Path, bytes]]) -> None:
    """Write output files exclusively ('xb'); roll back every created file on failure."""
    created: list[pathlib.Path] = []
    try:
        for path, data in outputs:
            with path.open("xb") as target:
                created.append(path)
                target.write(data)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def _policy(args: argparse.Namespace) -> gain.Policy:
    return gain.Policy(
        max_records=args.max_records,
        max_steps=args.max_steps,
        context_bytes=args.context_bytes,
        metadata_bytes=args.metadata_bytes,
        file_bytes=args.file_bytes,
        review_limit=args.review_limit,
        goals=tuple(args.goal),
    )


def run(args: argparse.Namespace) -> None:
    read = core.read_bounded_regular_file
    emit = sys.stdout.buffer.write
    if args.action == "catalog":
        if len(args.files) > gain_catalog.MAX_DOCUMENTS:
            raise ValueError(f"At most {gain_catalog.MAX_DOCUMENTS} documents per catalog")

        def _candidates() -> Iterable[dict]:
            seen: set[str] = set()
            for path in args.files:
                data = read(path)
                digest = gain.sha(data)
                if digest not in seen:
                    seen.add(digest)
                    yield from gain.rows(data, args.include_review)

        result = gain_catalog.group(_candidates(), args.limit, args.sources, args.max_bytes)
        emit(gain.canonical(result) + b"\n")
        return

    if args.action == "compare":
        result = gain.compare(read(args.old), read(args.new), args.goal)
        emit(gain.canonical(result) + b"\n")
        return

    raw = read(args.file)
    baseline = read(args.baseline) if getattr(args, "baseline", None) else None
    if args.action == "build":
        binary, result = gain.publish(raw, _policy(args), baseline=baseline, want=args.want)
        outputs = [(args.out, binary)]
        if args.receipt is not None:
            outputs.append((args.receipt, gain.canonical(result) + b"\n"))
        save_exclusive(outputs)
    elif args.action == "context":
        emit(gain.context(raw, _policy(args)))
        return
    elif args.action == "replay":
        result = gain.replay(
            raw,
            read(args.projection),
            read(args.receipt, gain.MAX_RECEIPT_BYTES),
            _policy(args),
            baseline=baseline,
            want=args.want,
        )
    else:
        raise ValueError(f"Unknown gain action: {args.action!r}")
    emit(gain.canonical(result) + b"\n")
