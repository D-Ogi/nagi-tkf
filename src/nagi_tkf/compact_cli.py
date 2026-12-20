"""CLI subcommands for NAGI-TKF opt-in Compact Transport Profile (NTKC v1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from . import compact as cp
from . import core as tc


def _cmd_pack_safetensors(ns: argparse.Namespace) -> None:
    raw = tc.read_bounded_regular_file(pathlib.Path(ns.input), tc.MAX_FILE_BYTES)
    rf = cp.import_rank_factor_safetensors(raw, zero_point=ns.zero_point)
    codec = cp.CODEC_RAW if ns.codec == "raw" else cp.CODEC_RANS_O0
    mb = ns.micro_boot.encode("ascii") if ns.micro_boot else b""
    out_bytes = cp.encode_compact_rank_factor(rf, codec_id=codec, micro_boot=mb)
    out_path = pathlib.Path(ns.out)
    out_path.write_bytes(out_bytes)
    print(
        json.dumps(
            {
                "status": "OK",
                "output": str(out_path),
                "bytes": len(out_bytes),
                "input_safetensors_bytes": len(raw),
                "ratio_vs_safetensors": round(len(raw) / len(out_bytes), 4),
                "tensor": rf.name,
                "shape": [rf.rows, rf.cols],
                "rank": rf.rank,
                "codec": cp.CODEC_NAMES[codec],
                "micro_boot": mb.decode("ascii"),
                "file_sha256": hashlib.sha256(out_bytes).hexdigest(),
            },
            indent=2,
        )
    )


def _cmd_pack_tkf(ns: argparse.Namespace) -> None:
    raw = tc.read_bounded_regular_file(pathlib.Path(ns.input), tc.MAX_FILE_BYTES)
    codec_map = {"raw": cp.CODEC_RAW, "rans": cp.CODEC_RANS_O0, "zlib": cp.CODEC_ZLIB_DEFLATE}
    codec = codec_map[ns.codec]
    mb = ns.micro_boot.encode("ascii") if ns.micro_boot else b""
    out_bytes = cp.encode_compact_tkf(raw, codec_id=codec, micro_boot=mb)
    out_path = pathlib.Path(ns.out)
    out_path.write_bytes(out_bytes)
    print(
        json.dumps(
            {
                "status": "OK",
                "output": str(out_path),
                "bytes": len(out_bytes),
                "input_tkf_bytes": len(raw),
                "ratio_vs_tkf": round(len(raw) / len(out_bytes), 4),
                "codec": cp.CODEC_NAMES[codec],
                "micro_boot": mb.decode("ascii"),
                "file_sha256": hashlib.sha256(out_bytes).hexdigest(),
            },
            indent=2,
        )
    )


def _cmd_verify(ns: argparse.Namespace) -> None:
    raw = tc.read_bounded_regular_file(pathlib.Path(ns.file), tc.MAX_FILE_BYTES)
    env = cp.decode_compact(
        raw,
        allow_compressed=ns.allow_compressed,
        max_decoded_bytes=ns.max_decoded_bytes,
    )
    info = {
        "status": "OK",
        "format": "NTKC-v1",
        "bytes": len(raw),
        "payload_kind": cp.PAYLOAD_KIND_NAMES[env.payload_kind],
        "codec": cp.CODEC_NAMES[env.codec_id],
        "decoded_bytes": env.decoded_bytes,
        "encoded_bytes": env.encoded_bytes,
        "micro_boot": env.micro_boot.decode("ascii"),
        "content_sha256": env.content_sha256,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
    }
    if env.rank_factor is not None:
        rf = env.rank_factor
        info["tensor"] = {
            "name": rf.name,
            "rows": rf.rows,
            "cols": rf.cols,
            "rank": rf.rank,
            "qbits": rf.qbits,
            "zero_point": rf.zero_point,
            "scales": list(rf.scales),
            "safetensors_sha256": hashlib.sha256(cp.export_rank_factor_safetensors(rf)).hexdigest(),
        }
    print(json.dumps(info, indent=2))


def _cmd_export_safetensors(ns: argparse.Namespace) -> None:
    raw = tc.read_bounded_regular_file(pathlib.Path(ns.file), tc.MAX_FILE_BYTES)
    env = cp.decode_compact(
        raw,
        allow_compressed=ns.allow_compressed,
        max_decoded_bytes=ns.max_decoded_bytes,
    )
    if env.rank_factor is None:
        raise tc.TKFSecurityError("NTKC payload is not RANK_FACTOR_Q4")
    st_bytes = cp.export_rank_factor_safetensors(env.rank_factor)
    out_path = pathlib.Path(ns.out)
    out_path.write_bytes(st_bytes)
    print(
        json.dumps(
            {
                "status": "OK",
                "output": str(out_path),
                "bytes": len(st_bytes),
                "safetensors_sha256": hashlib.sha256(st_bytes).hexdigest(),
            },
            indent=2,
        )
    )


def _cmd_unpack_tkf(ns: argparse.Namespace) -> None:
    raw = tc.read_bounded_regular_file(pathlib.Path(ns.file), tc.MAX_FILE_BYTES)
    env = cp.decode_compact(
        raw,
        allow_compressed=ns.allow_compressed,
        max_decoded_bytes=ns.max_decoded_bytes,
    )
    if env.payload_kind != cp.PAYLOAD_TKF_CONTAINER:
        raise tc.TKFSecurityError("NTKC payload is not TKF_CONTAINER")
    out_path = pathlib.Path(ns.out)
    out_path.write_bytes(env.decoded_payload)
    print(
        json.dumps(
            {
                "status": "OK",
                "output": str(out_path),
                "bytes": len(env.decoded_payload),
                "tkf_sha256": hashlib.sha256(env.decoded_payload).hexdigest(),
            },
            indent=2,
        )
    )


def add_commands(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("compact", help="Opt-in NTKC minimal-boot max-compression transport commands")
    csub = p.add_subparsers(dest="compact_cmd", required=True)

    sp = csub.add_parser("pack-safetensors", help="Pack a Q4 low-rank SafeTensors patch into NTKC")
    sp.add_argument("input")
    sp.add_argument("--out", required=True)
    sp.add_argument("--codec", choices=["rans", "raw"], default="rans")
    sp.add_argument("--zero-point", type=int, default=8)
    sp.add_argument("--micro-boot", default="NTKC1:Q4SVD")
    sp.set_defaults(func=_cmd_pack_safetensors)

    sp = csub.add_parser("pack-tkf", help="Wrap a verified .ntkf file inside NTKC")
    sp.add_argument("input")
    sp.add_argument("--out", required=True)
    sp.add_argument("--codec", choices=["rans", "zlib", "raw"], default="rans")
    sp.add_argument("--micro-boot", default="NTKC1:TKF")
    sp.set_defaults(func=_cmd_pack_tkf)

    sp = csub.add_parser("verify", help="Verify an NTKC compact transport file (requires --allow-compressed)")
    sp.add_argument("file")
    sp.add_argument("--allow-compressed", action="store_true", default=False)
    sp.add_argument("--max-decoded-bytes", type=int, default=cp.DEFAULT_MAX_DECODED_BYTES)
    sp.set_defaults(func=_cmd_verify)

    sp = csub.add_parser("export-safetensors", help="Export bit-exact SafeTensors from an NTKC RANK_FACTOR_Q4 file")
    sp.add_argument("file")
    sp.add_argument("--out", required=True)
    sp.add_argument("--allow-compressed", action="store_true", default=False)
    sp.add_argument("--max-decoded-bytes", type=int, default=cp.DEFAULT_MAX_DECODED_BYTES)
    sp.set_defaults(func=_cmd_export_safetensors)

    sp = csub.add_parser("unpack-tkf", help="Unpack a verified .ntkf binary from an NTKC TKF_CONTAINER file")
    sp.add_argument("file")
    sp.add_argument("--out", required=True)
    sp.add_argument("--allow-compressed", action="store_true", default=False)
    sp.add_argument("--max-decoded-bytes", type=int, default=cp.DEFAULT_MAX_DECODED_BYTES)
    sp.set_defaults(func=_cmd_unpack_tkf)
