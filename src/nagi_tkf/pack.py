"""Page-aligned multi-document shard container (.ntkp) & zero-copy MmapPack engine.

Pillar 4 of NAGI-TKF v1-rc1:
- MAGIC = b"NAGITKP\\x01", PACK_MINOR = 1, 4096-byte page alignment per document.
- Merkle-authenticated Catalog table mapping doc_id -> (offset_4k, byte_len, doc_merkle_sha256).
- Strict zero-fill padding between 4 KiB-aligned documents (verified fail-closed).
- MmapPack opens an entire multi-document shard in 1 OS mmap and yields zero-copy
  lazy MmapTKF instances via open_doc(doc_id), sharing physical OS pages across processes!
"""

from __future__ import annotations

import hashlib
import mmap
import os
import pathlib
import stat
import struct
from typing import Any, List, Optional, Sequence, Tuple

from . import core as tc
from .mmap_engine import MmapTKF

PACK_MAGIC = b"NAGITKP\x01"
PACK_MINOR = 1
PACK_HEADER_SIZE = 80
PACK_CATALOG_ENTRY_SIZE = 64
PACK_PAGE_ALIGN = 4096
MAX_PACK_DOCS = 1_048_576
MAX_PACK_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB per shard

# Header prefix (48B) + catalog_merkle_sha256 (32B) = 80B
_PACK_HDR_PREFIX = struct.Struct("<8sHHIQQQ8s")      # 48 bytes
_PACK_CAT_ENTRY = struct.Struct("<QQQ32s8s")         # 64 bytes

assert _PACK_HDR_PREFIX.size == 48
assert _PACK_CAT_ENTRY.size == PACK_CATALOG_ENTRY_SIZE


def pack_documents(doc_payloads: Sequence[bytes | bytearray | memoryview]) -> bytes:
    """Pack multiple verified .ntkf byte payloads into a 4 KiB page-aligned .ntkp shard.

    This function checks only the header and the TOC of each payload. The caller does the full verification.
    """
    n_docs = len(doc_payloads)
    if n_docs == 0 or n_docs > MAX_PACK_DOCS:
        raise tc.TKFSecurityError(f"Invalid pack doc_count: {n_docs}")

    catalog_offset = PACK_HEADER_SIZE
    catalog_bytes = n_docs * PACK_CATALOG_ENTRY_SIZE
    cursor = tc.align_up(catalog_offset + catalog_bytes, PACK_PAGE_ALIGN)

    cat_buf = bytearray()
    offsets: List[int] = []
    for doc_id, raw in enumerate(doc_payloads):
        mv = memoryview(raw)
        # Validate header + TOC Merkle of each document before packing
        _, doc_merkle, _ = tc.parse_and_verify_header_toc(mv)
        off = tc.align_up(cursor, PACK_PAGE_ALIGN)
        offsets.append(off)
        blen = len(mv)
        cat_buf.extend(_PACK_CAT_ENTRY.pack(doc_id, off, blen, doc_merkle, b"\x00" * 8))
        cursor = off + blen

    total_bytes = cursor
    if total_bytes > MAX_PACK_BYTES:
        raise tc.TKFSecurityError(f"Pack exceeds MAX_PACK_BYTES ({total_bytes} > {MAX_PACK_BYTES})")

    hdr_prefix = _PACK_HDR_PREFIX.pack(
        PACK_MAGIC, PACK_MINOR, 0, n_docs,
        total_bytes, catalog_offset, catalog_bytes, b"\x00" * 8,
    )
    cat_merkle = hashlib.sha256(hdr_prefix + bytes(cat_buf)).digest()

    out = bytearray(hdr_prefix)
    out.extend(cat_merkle)
    out.extend(cat_buf)
    for off, raw in zip(offsets, doc_payloads):
        pad_n = off - len(out)
        if pad_n > 0:
            out.extend(b"\x00" * pad_n)
        out.extend(raw)
    if len(out) != total_bytes:
        raise tc.TKFSecurityError("Pack encoded length mismatch")
    return bytes(out)


class MmapPack:
    """Zero-copy mmap reader over a 4 KiB page-aligned .ntkp multi-document shard."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        p = pathlib.Path(path)
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._closed: bool = False

        try:
            lst = os.lstat(p)
        except OSError as exc:
            raise tc.TKFSecurityError(f"Cannot lstat pack {p}: {exc}") from exc
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise tc.TKFSecurityError(f"Non-regular or symlink pack refused: {p}")
        if lst.st_size < PACK_HEADER_SIZE or lst.st_size > MAX_PACK_BYTES:
            raise tc.TKFSecurityError(f"Pack size out of bounds: {lst.st_size}")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(os.fspath(p), flags)
        except OSError as exc:
            raise tc.TKFSecurityError(f"Cannot open pack {p}: {exc}") from exc
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_size < PACK_HEADER_SIZE or fst.st_size > MAX_PACK_BYTES:
                raise tc.TKFSecurityError(f"Opened pack fd invalid: {p}")
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        self._mm = mm
        self._mv = memoryview(mm)
        self.total_bytes = len(self._mv)

        try:
            magic, minor, pflags, doc_count, total_bytes, cat_off, cat_bytes, pres = (
                _PACK_HDR_PREFIX.unpack_from(self._mv, 0)
            )
            if magic != PACK_MAGIC or minor != PACK_MINOR or pflags != 0 or any(pres):
                raise tc.TKFSecurityError("Pack header invalid magic/version/flags/reserved")
            if doc_count == 0 or doc_count > MAX_PACK_DOCS:
                raise tc.TKFSecurityError(f"Pack doc_count invalid: {doc_count}")
            if total_bytes != self.total_bytes:
                raise tc.TKFSecurityError(f"Pack total_bytes mismatch: {total_bytes} != {self.total_bytes}")
            if cat_off != PACK_HEADER_SIZE or cat_bytes != doc_count * PACK_CATALOG_ENTRY_SIZE:
                raise tc.TKFSecurityError("Pack catalog geometry invalid")
            if cat_off + cat_bytes > self.total_bytes:
                raise tc.TKFSecurityError("Pack catalog exceeds file bounds")

            self.catalog_merkle_sha256 = bytes(self._mv[48:80])
            with self._mv[cat_off : cat_off + cat_bytes] as cat_mv:
                calc = hashlib.sha256(bytes(self._mv[0:48]) + bytes(cat_mv)).digest()
                if calc != self.catalog_merkle_sha256:
                    raise tc.TKFSecurityError("Pack catalog_merkle_sha256 mismatch (tampered header or catalog)")

                self.doc_count: int = doc_count
                self._catalog: List[Tuple[int, int, bytes]] = []
                prev_end = cat_off + cat_bytes
                for i in range(doc_count):
                    did, off, blen, dmerkle, er = _PACK_CAT_ENTRY.unpack_from(cat_mv, i * PACK_CATALOG_ENTRY_SIZE)
                    if did != i or any(er):
                        raise tc.TKFSecurityError(f"Pack catalog non-canonical doc_id or reserved at {i}")
                    exp_off = tc.align_up(prev_end, PACK_PAGE_ALIGN)
                    if off != exp_off or (off & (PACK_PAGE_ALIGN - 1)) != 0:
                        raise tc.TKFSecurityError(f"Pack doc {i} not 4 KiB page-aligned: {off} != {exp_off}")
                    if blen < tc.HEADER_SIZE or blen > tc.MAX_FILE_BYTES or off + blen > self.total_bytes:
                        raise tc.TKFSecurityError(f"Pack doc {i} bounds invalid")
                    self._catalog.append((off, blen, dmerkle))
                    prev_end = off + blen
                if prev_end != self.total_bytes:
                    raise tc.TKFSecurityError(f"Pack trailing bytes detected: {prev_end} != {self.total_bytes}")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._mv.release()
        except Exception:
            pass
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None

    def __enter__(self) -> "MmapPack":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open_doc(self, doc_id: int) -> MmapTKF:
        """Return a zero-copy lazy MmapTKF backed directly by the pack's single OS mmap."""
        if self._closed:
            raise tc.TKFSecurityError("MmapPack is closed")
        if not (0 <= doc_id < self.doc_count):
            raise tc.TKFSecurityError(f"Pack doc_id out of range: {doc_id}")
        off, blen, expected_merkle = self._catalog[doc_id]
        # Verify zero-fill 4 KiB padding immediately preceding this document on touch
        prev_end = (
            PACK_HEADER_SIZE + self.doc_count * PACK_CATALOG_ENTRY_SIZE
            if doc_id == 0
            else (self._catalog[doc_id - 1][0] + self._catalog[doc_id - 1][1])
        )
        tc.verify_zero_bytes(self._mv, prev_end, off, f"pack-doc-{doc_id}-pad")
        return MmapTKF(self._mv[off : off + blen], expected_merkle=expected_merkle)
