"""Zero-copy mmap engine with Lazy Verify-on-Touch for NAGI-TKF v1-rc1 (.ntkf).

Pillar 1 + 2 + 3:
- Opens regular non-symlink files via read-only mmap (or slices an MmapPack memoryview).
- On open: verifies ONLY the 80B header + 20-entry TOC (1,200 bytes = 1 OS page!), including the
  0-entropy pinned BOOT TOC digest invariant.
- On first access to any section tag: verifies SHA-256 against the Merkle-authenticated TOC
  and verifies zero-fill alignment padding fail-closed, caching the verified tag.
- Exposes 64-byte-aligned zero-copy memoryviews (and optional read-only np.frombuffer views)
  for SYMT, LIDX, ECSR, RCSR, SMTX, FACT, FEAT, and EROL, plus lazy epistemic proof
  verification over KOBJ, OPDF, and CERT.
"""

from __future__ import annotations

import collections
import hashlib
import mmap
import os
import pathlib
import stat
import struct
from typing import Any, Dict, List, Optional, Set, Tuple

from . import core as tc
from . import epistemic_kernel as ek


class MmapTKF:
    """Zero-copy, lazy Verify-on-Touch reader over a NAGI-TKF v1-rc1 document.

    A touch checks the digest and the form of one section. Rules between sections, for example the exact text and
    the ban on proof claims about Lean (SPEC 4.4 and 4.5), hold only after `verify_full()`.
    """

    def __init__(
        self,
        source: os.PathLike[str] | str | memoryview,
        expected_merkle: Optional[bytes] = None,
    ) -> None:
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._owns_mm: bool = False
        self._closed: bool = False

        if isinstance(source, memoryview):
            self._mv = source
        else:
            p = pathlib.Path(source)
            try:
                lst = os.lstat(p)
            except OSError as exc:
                raise tc.TKFSecurityError(f"Cannot lstat file {p}: {exc}") from exc
            if stat.S_ISLNK(lst.st_mode):
                raise tc.TKFSecurityError(f"Symlink refused: {p}")
            if not stat.S_ISREG(lst.st_mode):
                raise tc.TKFSecurityError(f"Non-regular file refused: {p}")
            if lst.st_size < tc.HEADER_SIZE or lst.st_size > tc.MAX_FILE_BYTES:
                raise tc.TKFSecurityError(f"File size out of bounds: {lst.st_size}")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(os.fspath(p), flags)
            except OSError as exc:
                raise tc.TKFSecurityError(f"Cannot open file {p}: {exc}") from exc
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode) or fst.st_size < tc.HEADER_SIZE or fst.st_size > tc.MAX_FILE_BYTES:
                    raise tc.TKFSecurityError(f"Opened fd invalid or out of bounds: {p}")
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            except Exception:
                os.close(fd)
                raise
            self._fd = fd
            self._mm = mm
            self._owns_mm = True
            self._mv = memoryview(mm)

        self._symt_cache: Optional[Tuple[int, int, memoryview, memoryview]] = None
        self._lidx_cache: Optional[Tuple[int, memoryview, memoryview]] = None
        self._csr_cache: Dict[bytes, Tuple[int, int, memoryview, memoryview, memoryview, memoryview]] = {}

        # Verify ONLY Header + TOC (1,200 bytes = 1 OS page!) on open!
        try:
            self.profile, self.root_merkle_sha256, self._toc = tc.parse_and_verify_header_toc(self._mv)
            if expected_merkle is not None and self.root_merkle_sha256 != expected_merkle:
                raise tc.TKFSecurityError("Document root_merkle_sha256 does not match pack catalog")
        except Exception:
            self.close()
            raise

        self.total_bytes: int = len(self._mv)
        self._hdr_toc_bytes: int = tc.HEADER_SIZE + len(tc.CANONICAL_TAGS) * tc.TOC_ENTRY_SIZE
        # Precompute previous section end for pre-section zero-pad verification on touch
        self._prev_end: Dict[bytes, int] = {}
        prev = self._hdr_toc_bytes
        for tag in tc.CANONICAL_TAGS:
            off, blen, _ = self._toc[tag]
            self._prev_end[tag] = prev
            prev = off + blen

        self.verified_tags: Set[bytes] = set()
        self.bytes_verified: int = self._hdr_toc_bytes

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._symt_cache is not None:
            for item in self._symt_cache[2:]:
                try:
                    item.release()
                except Exception:
                    pass
            self._symt_cache = None
        if self._lidx_cache is not None:
            for item in self._lidx_cache[1:]:
                try:
                    item.release()
                except Exception:
                    pass
            self._lidx_cache = None
        for entry in self._csr_cache.values():
            for item in entry[2:]:
                try:
                    item.release()
                except Exception:
                    pass
        self._csr_cache.clear()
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

    def __enter__(self) -> "MmapTKF":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def section_offset(self, tag: bytes) -> int:
        if tag not in self._toc:
            raise tc.TKFSecurityError(f"Unknown section tag: {tag!r}")
        return self._toc[tag][0]

    def section_view(self, tag: bytes) -> memoryview:
        """Return zero-copy memoryview of section `tag`, verifying SHA-256 on first touch."""
        if self._closed:
            raise tc.TKFSecurityError("MmapTKF is closed")
        if tag not in self._toc:
            raise tc.TKFSecurityError(f"Unknown section tag: {tag!r}")
        off, blen, expected_sha = self._toc[tag]
        view = self._mv[off : off + blen]
        if tag not in self.verified_tags:
            try:
                tc.verify_zero_bytes(self._mv, self._prev_end[tag], off, f"pre-{tag.decode('ascii')}-pad")
                actual_sha = hashlib.sha256(view).digest()
                if actual_sha != expected_sha:
                    raise tc.TKFSecurityError(f"Lazy Verify-on-Touch SHA-256 mismatch on section {tag!r}")
                if tag == b"BOOT":
                    if len(view) != 0 and (
                        len(view) != len(tc.CANONICAL_BOOT_V1) or bytes(view) != tc.CANONICAL_BOOT_V1
                    ):
                        raise tc.TKFSecurityError("BOOT payload does not match empty or pinned CANONICAL_BOOT_V1")
            except Exception:
                view.release()
                raise
            self.verified_tags.add(tag)
            self.bytes_verified += blen
        return view

    def has_boot(self) -> bool:
        """Return True iff section[0] (BOOT) carries the pinned Page-0 CANONICAL_BOOT_V1 descriptor."""
        if self._closed:
            raise tc.TKFSecurityError("MmapTKF is closed")
        return self._toc[b"BOOT"][1] == len(tc.CANONICAL_BOOT_V1)

    def boot_bytes(self) -> bytes:
        """Verify and return section[0] (BOOT) bytes (b'' or exact CANONICAL_BOOT_V1)."""
        with self.section_view(b"BOOT") as mv:
            return bytes(mv)

    # ---- Pillar 3: Zero-Decode SYMT (O(log S) binary search & O(1) slice directly on mmap!) ----

    def _get_symt(self) -> Tuple[int, int, memoryview, memoryview]:
        if self._symt_cache is None:
            with self.section_view(b"SYMT") as p:
                if len(p) < 64:
                    raise tc.TKFSecurityError("SYMT truncated 64B header")
                n_syms, pool_len, zpad = tc._SYMT_HDR64.unpack_from(p, 0)
                if any(zpad) or n_syms > tc.MAX_STRINGS or pool_len > tc.MAX_SYMT_POOL_BYTES:
                    raise tc.TKFSecurityError("SYMT invalid header or bounds")
                off_end = 64 + (n_syms + 1) * 4
                if off_end > len(p):
                    raise tc.TKFSecurityError("SYMT truncated offsets")
                pool_start = tc._skip_pad64(p, off_end, "SYMT.offsets_pad")
                if pool_start + pool_len != len(p):
                    raise tc.TKFSecurityError("SYMT length mismatch")
                offs_mv = p[64:off_end].cast("I")
                pool_mv = p[pool_start:]
            self._symt_cache = (n_syms, pool_len, offs_mv, pool_mv)
        return self._symt_cache

    def sym_bytes(self, sid: int) -> bytes:
        n_syms, pool_len, offs_mv, pool_mv = self._get_symt()
        if not (0 <= sid < n_syms):
            raise tc.TKFSecurityError(f"sym_id out of range: {sid}")
        s0, s1 = offs_mv[sid], offs_mv[sid + 1]
        if s1 < s0 or s1 > pool_len:
            raise tc.TKFSecurityError(f"SYMT corrupt offset at {sid}")
        return bytes(pool_mv[s0:s1])

    def sym_text(self, sid: int) -> str:
        return self.sym_bytes(sid).decode("utf-8", errors="strict")

    def sym_lookup(self, s: str) -> int:
        """O(log S) binary search directly over mmap SYMT without decoding other symbols."""
        n_syms, pool_len, offs_mv, pool_mv = self._get_symt()
        target = s.encode("utf-8")
        lo, hi = 0, n_syms - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            s0, s1 = offs_mv[mid], offs_mv[mid + 1]
            if s1 < s0 or s1 > pool_len:
                raise tc.TKFSecurityError(f"SYMT corrupt offset at {mid}")
            mb = bytes(pool_mv[s0:s1])
            if mb == target:
                return mid
            if mb < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    # ---- Pillar 3: Zero-Decode LIDX (O(log L) jump to node_id without touching NODE!) ----

    def lidx_views(self) -> Tuple[int, memoryview, memoryview]:
        if self._lidx_cache is None:
            with self.section_view(b"LIDX") as p:
                if len(p) < 64:
                    raise tc.TKFSecurityError("LIDX truncated 64B header")
                n_lidx, zpad = tc._LIDX_HDR64.unpack_from(p, 0)
                if any(zpad) or n_lidx > tc.MAX_NODES:
                    raise tc.TKFSecurityError("LIDX invalid header or bounds")
                if n_lidx == 0:
                    if len(p) != 64:
                        raise tc.TKFSecurityError("LIDX trailing bytes")
                    empty = p[0:0].cast("I")
                    self._lidx_cache = (0, empty, empty)
                else:
                    l_b = n_lidx * 4
                    sids_end = 64 + l_b
                    if sids_end > len(p):
                        raise tc.TKFSecurityError("LIDX truncated label_sym_ids")
                    nids_start = tc._skip_pad64(p, sids_end, "LIDX.sids_pad")
                    if nids_start + l_b != len(p):
                        raise tc.TKFSecurityError("LIDX length mismatch")
                    sids_mv = p[64:sids_end].cast("I")
                    nids_mv = p[nids_start : nids_start + l_b].cast("I")
                    self._lidx_cache = (n_lidx, sids_mv, nids_mv)
        return self._lidx_cache

    def label_lookup(self, label: str) -> int:
        """O(log S + log L) label -> node_id touching ONLY SYMT and LIDX!"""
        sid = self.sym_lookup(label)
        if sid == -1:
            return -1
        n_lidx, sids_mv, nids_mv = self.lidx_views()
        lo, hi = 0, n_lidx - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            v = sids_mv[mid]
            if v == sid:
                return int(nids_mv[mid])
            if v < sid:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    # ---- Pillar 3: Zero-Decode ECSR & RCSR ----

    def _get_csr(self, tag: bytes) -> Tuple[int, int, memoryview, memoryview, memoryview, memoryview]:
        if tag not in self._csr_cache:
            created: List[memoryview] = []
            try:
                with self.section_view(tag) as p:
                    if len(p) < 64:
                        raise tc.TKFSecurityError(f"{tag!r}: truncated 64B header")
                    n_nodes, nnz, zpad = tc._CSR_HDR64.unpack_from(p, 0)
                    if any(zpad) or n_nodes > tc.MAX_NODES or nnz > tc.MAX_EDGES:
                        raise tc.TKFSecurityError(f"{tag!r}: invalid header or bounds")
                    pos = 64
                    ind_end = pos + (n_nodes + 1) * 4
                    if ind_end > len(p):
                        raise tc.TKFSecurityError(f"{tag!r}: truncated indptr")
                    ind_mv = p[pos:ind_end].cast("I")
                    created.append(ind_mv)
                    if ind_mv[0] != 0 or ind_mv[n_nodes] != nnz:
                        raise tc.TKFSecurityError(f"{tag!r}: invalid indptr endpoints")
                    for r in range(n_nodes):
                        if ind_mv[r] > ind_mv[r + 1]:
                            raise tc.TKFSecurityError(f"{tag!r}: indptr not monotonic at row {r}")
                    pos = tc._skip_pad64(p, ind_end, f"{tag!r}.indptr_pad")
                    if nnz:
                        idx_end = pos + nnz * 4
                        if idx_end > len(p):
                            raise tc.TKFSecurityError(f"{tag!r}: truncated idx array")
                        idx_mv = p[pos:idx_end].cast("I")
                        created.append(idx_mv)
                        for k in range(nnz):
                            if idx_mv[k] >= n_nodes:
                                raise tc.TKFSecurityError(f"{tag!r}: index out of range at edge {k}")
                        pos = tc._skip_pad64(p, idx_end, f"{tag!r}.idx_pad")
                        et_end = pos + nnz
                        if et_end > len(p):
                            raise tc.TKFSecurityError(f"{tag!r}: truncated etype array")
                        et_mv = p[pos:et_end]
                        created.append(et_mv)
                        pos = tc._skip_pad64(p, et_end, f"{tag!r}.etype_pad")
                        wt_end = pos + nnz * 2
                        if wt_end != len(p):
                            raise tc.TKFSecurityError(f"{tag!r}: length mismatch")
                        wt_mv = p[pos:wt_end].cast("H")
                        created.append(wt_mv)
                    else:
                        if pos != len(p):
                            raise tc.TKFSecurityError(f"{tag!r}: trailing bytes on empty CSR")
                        idx_mv = p[0:0].cast("I")
                        created.append(idx_mv)
                        et_mv = p[0:0]
                        created.append(et_mv)
                        wt_mv = p[0:0].cast("H")
                        created.append(wt_mv)
            except Exception:
                for mv in created:
                    try:
                        mv.release()
                    except Exception:
                        pass
                raise
            self._csr_cache[tag] = (n_nodes, nnz, ind_mv, idx_mv, et_mv, wt_mv)
        return self._csr_cache[tag]

    def ecsr_views(self) -> Dict[str, Any]:
        n, nnz, ind, dst, et, wt = self._get_csr(b"ECSR")
        return {"num_nodes": n, "nnz": nnz, "indptr": ind, "dst": dst, "etype": et, "weight": wt}

    def rcsr_views(self) -> Dict[str, Any]:
        n, nnz, ind, src, et, wt = self._get_csr(b"RCSR")
        return {"num_nodes": n, "nnz": nnz, "indptr": ind, "src": src, "etype": et, "weight": wt}

    def out_edges(self, nid: int) -> List[Tuple[int, int, int]]:
        n, _, ind, dst, et, wt = self._get_csr(b"ECSR")
        if not (0 <= nid < n):
            raise tc.TKFSecurityError(f"ECSR node out of range: {nid}")
        return [(int(dst[k]), int(et[k]), int(wt[k])) for k in range(ind[nid], ind[nid + 1])]

    def in_edges(self, nid: int) -> List[Tuple[int, int, int]]:
        n, _, ind, src, et, wt = self._get_csr(b"RCSR")
        if not (0 <= nid < n):
            raise tc.TKFSecurityError(f"RCSR node out of range: {nid}")
        return [(int(src[k]), int(et[k]), int(wt[k])) for k in range(ind[nid], ind[nid + 1])]

    def cone_zero_copy(self, target_label: str, max_depth: int = 6) -> Dict[str, Any]:
        """Bidirectional proof-cone lookup touching ONLY SYMT, LIDX, ECSR, and RCSR!"""
        if max_depth < 0:
            raise tc.TKFSecurityError(f"max_depth must be >= 0: {max_depth}")
        start = self.label_lookup(target_label)
        if start == -1:
            raise tc.TKFSecurityError(f"Label not found in LIDX: {target_label!r}")
        e_nodes, _, e_ind, e_dst, e_et, _ = self._get_csr(b"ECSR")
        r_nodes, _, r_ind, r_src, r_et, _ = self._get_csr(b"RCSR")
        if e_nodes != r_nodes:
            raise tc.TKFSecurityError(f"ECSR/RCSR num_nodes mismatch ({e_nodes} != {r_nodes})")
        if not (0 <= start < e_nodes):
            raise tc.TKFSecurityError(f"LIDX node_id out of range: {start} >= {e_nodes}")
        et_proves = tc.EDGE_TYPE_BY_NAME["PROVES"]
        et_ref = tc.EDGE_TYPE_BY_NAME["REF_DEP"]
        et_cite = tc.EDGE_TYPE_BY_NAME["CITES"]

        seen: Set[int] = {start}
        order: List[Tuple[int, int]] = [(start, 0)]
        q = collections.deque([(start, 0)])
        while q:
            cur, dist = q.popleft()
            if dist >= max_depth:
                continue
            # Follow incoming PROVES edges via zero-copy RCSR (claim -> its proof!)
            for k in range(r_ind[cur], r_ind[cur + 1]):
                if r_et[k] == et_proves:
                    pn = int(r_src[k])
                    if pn not in seen:
                        seen.add(pn)
                        order.append((pn, dist))
                        q.append((pn, dist))
            # Follow outgoing REF_DEP + CITES edges via zero-copy ECSR
            for k in range(e_ind[cur], e_ind[cur + 1]):
                if e_et[k] in (et_ref, et_cite):
                    dn = int(e_dst[k])
                    if dn not in seen:
                        seen.add(dn)
                        order.append((dn, dist + 1))
                        q.append((dn, dist + 1))
        return {
            "target_label": target_label,
            "root_node_id": start,
            "cone_nodes": order,
            "verified_tags": sorted(t.decode("ascii") for t in self.verified_tags),
            "bytes_verified": self.bytes_verified,
            "total_bytes": self.total_bytes,
            "pct_file_touched": round(100.0 * self.bytes_verified / max(1, self.total_bytes), 2),
        }

    # ---- Pillar 1: Zero-Copy 64B-Aligned Numeric Views (FEAT & FACT) ----

    def feat_view(self) -> Tuple[int, int, memoryview]:
        with self.section_view(b"FEAT") as p:
            if len(p) < 64:
                raise tc.TKFSecurityError("FEAT truncated 64B header")
            n_nodes, dims, zpad = tc._FEAT_HDR64.unpack_from(p, 0)
            if any(zpad) or n_nodes > tc.MAX_NODES or dims != tc.FEAT_DIMS or len(p) != 64 + n_nodes * dims * 4:
                raise tc.TKFSecurityError("FEAT invalid header or length")
            return n_nodes, dims, p[64:].cast("f")

    def fact_views(self) -> Dict[str, Any]:
        created: List[memoryview] = []
        try:
            with self.section_view(b"FACT") as p:
                if len(p) < 64:
                    raise tc.TKFSecurityError("FACT truncated 64B header")
                n_nodes, n_c, rk, n_res, res_scale, energy_pct, frob_err, zpad = tc._FACT_HDR64.unpack_from(p, 0)
                if (
                    any(zpad)
                    or n_nodes > tc.MAX_NODES
                    or n_c > tc.MAX_FACT_CONCEPTS
                    or rk > tc.MAX_FACT_RANK
                    or rk > min(n_nodes, n_c)
                    or n_res > tc.MAX_FACT_RESIDUAL
                ):
                    raise tc.TKFSecurityError("FACT invalid header or bounds")
                tc._check_finite(res_scale, "FACT.res_scale")
                tc._check_finite(energy_pct, "FACT.energy_retained_pct")
                tc._check_finite(frob_err, "FACT.frob_rel_err")
                if res_scale < 0.0 or (n_res > 0 and res_scale == 0.0):
                    raise tc.TKFSecurityError("FACT invalid res_scale")

                def _slice_cast(start: int, length: int, fmt: str, label: str) -> memoryview:
                    end = start + length
                    if end > len(p):
                        raise tc.TKFSecurityError(f"FACT truncated {label}")
                    mv = p[start:end].cast(fmt)
                    created.append(mv)
                    return mv

                pos = 64
                if n_c:
                    csym_mv = _slice_cast(pos, n_c * 4, "I", "concept_sym_ids")
                    pos = tc._skip_pad64(p, pos + n_c * 4, "FACT.csym_pad")
                else:
                    csym_mv = _slice_cast(0, 0, "I", "concept_sym_ids")
                if rk:
                    rb = rk * 4
                    sigma_mv = _slice_cast(pos, rb, "f", "sigma")
                    pos = tc._skip_pad64(p, pos + rb, "FACT.sigma_pad")
                    su_mv = _slice_cast(pos, rb, "f", "s_u")
                    pos = tc._skip_pad64(p, pos + rb, "FACT.su_pad")
                    sv_mv = _slice_cast(pos, rb, "f", "s_v")
                    pos = tc._skip_pad64(p, pos + rb, "FACT.sv_pad")
                    qu_mv = _slice_cast(pos, n_nodes * rk, "b", "q_u")
                    pos = tc._skip_pad64(p, pos + n_nodes * rk, "FACT.qu_pad")
                    qv_mv = _slice_cast(pos, n_c * rk, "b", "q_v")
                    pos = tc._skip_pad64(p, pos + n_c * rk, "FACT.qv_pad")
                else:
                    sigma_mv = _slice_cast(0, 0, "f", "sigma")
                    su_mv = _slice_cast(0, 0, "f", "s_u")
                    sv_mv = _slice_cast(0, 0, "f", "s_v")
                    qu_mv = _slice_cast(0, 0, "b", "q_u")
                    qv_mv = _slice_cast(0, 0, "b", "q_v")
                if n_res:
                    rnb = n_res * 4
                    rn_mv = _slice_cast(pos, rnb, "I", "res_node")
                    pos = tc._skip_pad64(p, pos + rnb, "FACT.rnode_pad")
                    rc_mv = _slice_cast(pos, rnb, "I", "res_concept")
                    pos = tc._skip_pad64(p, pos + rnb, "FACT.rcon_pad")
                    if pos + n_res * 2 != len(p):
                        raise tc.TKFSecurityError("FACT length mismatch")
                    rq_mv = _slice_cast(pos, n_res * 2, "h", "res_q16")
                else:
                    if pos != len(p):
                        raise tc.TKFSecurityError("FACT trailing bytes")
                    rn_mv = _slice_cast(0, 0, "I", "res_node")
                    rc_mv = _slice_cast(0, 0, "I", "res_concept")
                    rq_mv = _slice_cast(0, 0, "h", "res_q16")
        except Exception:
            for mv in created:
                try:
                    mv.release()
                except Exception:
                    pass
            raise
        return {
            "num_nodes": n_nodes,
            "num_concepts": n_c,
            "rank": rk,
            "num_res": n_res,
            "res_scale": res_scale,
            "energy_retained_pct": energy_pct,
            "frob_rel_err": frob_err,
            "concept_sym_ids": csym_mv,
            "sigma": sigma_mv,
            "s_u": su_mv,
            "s_v": sv_mv,
            "q_u": qu_mv,
            "q_v": qv_mv,
            "res_node": rn_mv,
            "res_concept": rc_mv,
            "res_q16": rq_mv,
        }

    # ---- Zero-Copy Epistemic Sections (EROL / KOBJ / OPDF / CERT) ----

    def erol_view(self) -> memoryview:
        """Return zero-copy memoryview of the u8[E] L2 edge-role array in EROL."""
        with self.section_view(b"EROL") as p:
            if len(p) < 64:
                raise tc.TKFSecurityError("EROL truncated 64B header")
            n_edges, res0, zpad = tc._EROL_HDR64.unpack_from(p, 0)
            if res0 != 0 or any(zpad) or n_edges > tc.MAX_EDGES or len(p) != 64 + n_edges:
                raise tc.TKFSecurityError("EROL invalid header or length")
            roles_mv = p[64 : 64 + n_edges]
            for i, b in enumerate(roles_mv):
                if b > 6:
                    roles_mv.release()
                    raise tc.TKFSecurityError(f"EROL invalid role enum {b} at {i}")
            return roles_mv

    def kobj_count(self) -> int:
        with self.section_view(b"KOBJ") as s:
            if len(s) < 64:
                raise tc.TKFSecurityError("KOBJ truncated 64B header")
            n_kobj, n_uses, blob_len, res0, zpad = tc._KOBJ_HDR64.unpack_from(s, 0)
            if (
                res0 != 0
                or any(zpad)
                or n_kobj > tc.MAX_KOBJS
                or n_uses > n_kobj * n_kobj
                or blob_len > tc.MAX_EPISTEMIC_BLOB_BYTES
            ):
                raise tc.TKFSecurityError("KOBJ invalid header or bounds")
            rows_end = tc.align_up(64 + n_kobj * tc._KOBJ_ROW.size, tc.SECTION_ALIGN)
            blob_start = tc.align_up(rows_end + (n_kobj + 1 + n_uses) * 4, tc.SECTION_ALIGN)
            if blob_start + blob_len != len(s):
                raise tc.TKFSecurityError("KOBJ section byte length mismatch")
            return int(n_kobj)

    def opdf_count(self) -> int:
        with self.section_view(b"OPDF") as s:
            if len(s) < 64:
                raise tc.TKFSecurityError("OPDF truncated 64B header")
            n_opdf, blob_len, res0, zpad = tc._OPDF_HDR64.unpack_from(s, 0)
            if res0 != 0 or any(zpad) or n_opdf > tc.MAX_OPDFS or blob_len > tc.MAX_EPISTEMIC_BLOB_BYTES:
                raise tc.TKFSecurityError("OPDF invalid header or bounds")
            blob_start = tc.align_up(64 + n_opdf * tc._OPDF_ROW.size, tc.SECTION_ALIGN)
            if blob_start + blob_len != len(s):
                raise tc.TKFSecurityError("OPDF section byte length mismatch")
            return int(n_opdf)

    def cert_count(self) -> int:
        with self.section_view(b"CERT") as s:
            if len(s) < 64:
                raise tc.TKFSecurityError("CERT truncated 64B header")
            n_cert, blob_len, res0, zpad = tc._CERT_HDR64.unpack_from(s, 0)
            if res0 != 0 or any(zpad) or n_cert > tc.MAX_CERTS or blob_len > tc.MAX_EPISTEMIC_BLOB_BYTES:
                raise tc.TKFSecurityError("CERT invalid header or bounds")
            blob_start = tc.align_up(64 + n_cert * tc._CERT_ROW.size, tc.SECTION_ALIGN)
            if blob_start + blob_len != len(s):
                raise tc.TKFSecurityError("CERT section byte length mismatch")
            return int(n_cert)

    def verify_epistemic(self) -> ek.VerifiedKnowledgeBase:
        """Lazily verify all inter-section zero-pads, pinned BOOT, plus KOBJ/OPDF/CERT proof replay."""
        if self._closed:
            raise tc.TKFSecurityError("MmapTKF is closed")
        for tg in tc.CANONICAL_TAGS:
            t_off = self._toc[tg][0]
            tc.verify_zero_bytes(self._mv, self._prev_end[tg], t_off, f"pre-{tg.decode('ascii')}-pad")
        self.boot_bytes()
        with self.section_view(b"KOBJ") as k_mv, self.section_view(b"OPDF") as o_mv, self.section_view(b"CERT") as c_mv:
            _, vkb = tc._decode_epistemic_sections(k_mv, o_mv, c_mv)
        return vkb

    def verify_full(self) -> tc.TKFDocument:
        """Decode and verify all 20 sections and epistemic proofs from the mapped view."""
        if self._closed:
            raise tc.TKFSecurityError("MmapTKF is closed")
        return tc.decode_tkf(self._mv)

    @staticmethod
    def to_numpy(mv: memoryview, dtype: Any, shape: Optional[Tuple[int, ...]] = None) -> Any:
        """Optional zero-copy read-only NumPy view backed directly by the mmap memoryview."""
        import numpy as np  # optional runtime import; never a hard dependency!

        arr = np.frombuffer(mv, dtype=dtype)
        arr.flags.writeable = False
        if shape is not None:
            arr = arr.reshape(shape)
        return arr
