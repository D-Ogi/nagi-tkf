"""CLI entry points for conditional hypotheses (hyp) and bounded reversible trials (expl)."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import stat

from . import core, expl_agent, exploration, gain, gain_cli, hypothesis


def add_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Independent hypothesis evaluation subcommand (strict epistemic quarantine)
    hyp_group = sub.add_parser("hyp", help="Evaluate finite conditional hypotheses (NTKF-HYP/1)")
    hyp_cmds = hyp_group.add_subparsers(dest="hyp_action", required=True)
    p_assess = hyp_cmds.add_parser("assess", help="Evaluate JSON {hypotheses, observations} outside the KB")
    p_assess.add_argument("file", type=pathlib.Path)
    p_assess.set_defaults(func=run_hyp)

    # Bounded reversible exploration trials on native 20-section v1-rc1 containers
    group = sub.add_parser("expl", help="Run bounded reversible trials on native v1-rc1 containers")
    cmds = group.add_subparsers(dest="action", required=True)

    for name, help_text in (
        ("plan", "Precommit a choice before observing any future task"),
        ("review", "Evaluate keep-vs-drop at an idle checkpoint (sunk-cost analysis)"),
        ("run", "Execute a trial and emit active v1-rc1 .ntkf + deterministic .trial.json ledger"),
    ):
        p = cmds.add_parser(name, help=help_text)
        p.set_defaults(func=run_expl)
        p.add_argument("file", type=pathlib.Path)
        p.add_argument("--past", required=True, help="1..16 past task letters from {D, M, P}")
        p.add_argument("--salt", type=int, default=0)
        p.add_argument("--margin", type=int, default=128)
        p.add_argument("--budget", type=int, default=1024)
        p.add_argument("--grace", type=int, help="Step limit without hits before ROLLBACK (default horizon)")
        p.add_argument("--policy", choices=expl_agent.POLICIES, default="patient")
        p.add_argument("--guards", type=pathlib.Path, help="JSON array of guard hypotheses required for COMMIT")
        if name in ("plan", "review"):
            p.add_argument("--horizon", type=int, required=True)
            if name == "review":
                p.add_argument("--prefix", required=True)
                p.add_argument("--delivery", choices=("shared", "fresh"), required=True)
        else:
            p.add_argument("--future", required=True, help="1..32 new task letters from {D, M, P}")
            p.add_argument("--expect-decision", default=None)
            p.add_argument("--out", type=pathlib.Path, required=True)
            p.add_argument("--ledger", type=pathlib.Path, default=None)

    for name, help_text in (
        ("replay", "Verify active v1-rc1 .ntkf and replay .trial.json ledger bit-for-bit"),
        ("inspect", "Replay and print EXPL, HYP, and HIST sections from a verified trial"),
        ("restore", "Recover the bit-exact original 20-section v1-rc1 parent container"),
        ("fallback", "Emit a native 20-section v1-rc1 checkpoint with N tasks without the candidate operator"),
        ("streams", "Export verified common.jsonl, inline.jsonl, and sent.jsonl into an existing directory"),
    ):
        p = cmds.add_parser(name, help=help_text)
        p.set_defaults(func=run_expl)
        p.add_argument("file", type=pathlib.Path, help="Active native v1-rc1 .ntkf container")
        p.add_argument("ledger", type=pathlib.Path, help="Detached NTKF-TRIAL-LEDGER/1 JSON file")
        p.add_argument("--expect-tip", default=None)
        p.add_argument("--expect-decision", default=None)
        if name == "fallback":
            p.add_argument("--step", type=int, default=None)
        if name not in ("replay", "inspect"):
            p.add_argument("--out", type=pathlib.Path, required=True)

    p_chk = cmds.add_parser("check-streams", help="Independently verify common/inline/sent canonical JSONL streams")
    p_chk.add_argument("common", type=pathlib.Path)
    p_chk.add_argument("inline", type=pathlib.Path)
    p_chk.add_argument("sent", type=pathlib.Path)
    p_chk.set_defaults(func=run_expl)


def run_hyp(args: argparse.Namespace) -> None:
    raw = core.read_bounded_regular_file(args.file, 131_072)
    obj = gain.parse_strict_json(raw, "hyp.assess")
    if type(obj) is not dict or set(obj.keys()) != {"hypotheses", "observations"}:
        raise ValueError("Expected JSON object with exact keys {hypotheses, observations}")
    result = hypothesis.evaluate(obj["hypotheses"], obj["observations"])
    print(json.dumps(result, indent=2, sort_keys=True))


def run_expl(args: argparse.Namespace) -> None:
    read = core.read_bounded_regular_file
    action = args.action
    if action == "check-streams":
        result = exploration.verify_streams(
            read(args.common, core.MAX_FILE_BYTES),
            read(args.inline, core.MAX_FILE_BYTES),
            read(args.sent, core.MAX_FILE_BYTES),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if action in ("plan", "review", "run"):
        options = {
            "past": args.past,
            "salt": args.salt,
            "policy": args.policy,
            "margin": args.margin,
            "budget": args.budget,
            "grace": args.grace,
        }
        if args.guards is not None:
            guards_obj = gain.parse_strict_json(read(args.guards, 16_384), "expl.guards")
            if type(guards_obj) is not list:
                raise ValueError("guards file must contain a JSON array")
            options["guards"] = guards_obj
        origin = read(args.file)
        if action in ("plan", "review"):
            result = exploration.precommit(origin, horizon=args.horizon, **options)
            if action == "review":
                result["review"] = expl_agent.review(result["plan"], args.prefix, args.delivery)
        else:
            if args.expect_decision is not None:
                pin = exploration.precommit(origin, horizon=len(args.future), **options)
                if pin["decision_sha256"] != args.expect_decision:
                    raise ValueError("Decision differs from pinned --expect-decision")
            trial = exploration.run(origin, future=args.future, **options)
            replayed = exploration.replay(
                trial.active_ntkf,
                trial.ledger_bytes,
                expect_decision=args.expect_decision,
            )
            ledger_path = args.ledger if args.ledger is not None else pathlib.Path(str(args.out) + ".trial.json")
            gain_cli.save_exclusive([(args.out, trial.active_ntkf), (ledger_path, trial.ledger_bytes)])
            result = replayed.summary()
            result["out"] = str(args.out)
            result["ledger"] = str(ledger_path)
    else:
        active_raw = read(args.file)
        ledger_raw = read(args.ledger, exploration.MAX_LEDGER_BYTES)
        trial = exploration.replay(
            active_raw,
            ledger_raw,
            expect_tip=args.expect_tip,
            expect_decision=args.expect_decision,
        )
        if action == "replay":
            result = trial.summary()
        elif action == "inspect":
            result = {"EXPL": trial.expl, "HYP": trial.hyp, "HIST": trial.hist}
        elif action == "streams":
            try:
                out_st = os.lstat(args.out)
            except OSError as exc:
                raise core.TKFSecurityError(f"Cannot lstat streams output directory {args.out}: {exc}") from exc
            if stat.S_ISLNK(out_st.st_mode) or not stat.S_ISDIR(out_st.st_mode):
                raise core.TKFSecurityError(f"Streams output path must be an existing non-symlink directory: {args.out}")
            files = list(
                zip(
                    (args.out / name for name in ("common.jsonl", "inline.jsonl", "sent.jsonl")),
                    trial.streams(),
                    strict=True,
                )
            )
            gain_cli.save_exclusive(files)
            result = {p.name: len(data) for p, data in files}
        elif action in ("restore", "fallback"):
            data = trial.origin if action == "restore" else trial.fallback(args.step)
            core.decode_tkf(data)
            gain_cli.save_exclusive([(args.out, data)])
            result = {"action": action, "file_sha256": gain.sha(data), "bytes": len(data)}
        else:
            raise ValueError(f"Unknown expl action: {action!r}")

    print(json.dumps(result, indent=2, sort_keys=True))
