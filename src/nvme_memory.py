#!/usr/bin/env python3
"""Disk-backed conditional memory store with Windows FILE_FLAG_NO_BUFFERING + bounded L1 LRU cache."""
import ctypes
import ctypes.wintypes as wt
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SECTOR_SIZE = 4096
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
FILE_BEGIN = 0

if os.name == "nt":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = wt.HANDLE
    _k32.CreateFileW.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE
    ]
    _k32.SetFilePointerEx.restype = wt.BOOL
    _k32.SetFilePointerEx.argtypes = [wt.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wt.DWORD]
    _k32.ReadFile.restype = wt.BOOL
    _k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [wt.HANDLE]
    _k32.VirtualAlloc.restype = ctypes.c_void_p
    _k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
    _k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
    MEM_COMMIT = 0x1000
    MEM_RESERVE = 0x2000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04


def _read_sector_unbuffered(path: str, byte_offset: int, num_bytes: int) -> bytes:
    """Read sector-aligned bytes bypassing Windows OS page cache via FILE_FLAG_NO_BUFFERING."""
    aligned_off = (byte_offset // SECTOR_SIZE) * SECTOR_SIZE
    delta = byte_offset - aligned_off
    aligned_len = ((delta + num_bytes + SECTOR_SIZE - 1) // SECTOR_SIZE) * SECTOR_SIZE

    if os.name != "nt":
        with open(path, "rb", buffering=0) as f:
            f.seek(aligned_off)
            return f.read(aligned_len)[delta:delta + num_bytes]

    handle = _k32.CreateFileW(
        path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None,
    )
    if handle == INVALID_HANDLE_VALUE or handle is None:
        raise OSError(f"CreateFileW failed (err={ctypes.get_last_error()}) on {path}")

    buf = _k32.VirtualAlloc(None, aligned_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        _k32.CloseHandle(handle)
        raise MemoryError(f"VirtualAlloc({aligned_len}) failed")
    try:
        pos = ctypes.c_longlong(0)
        if not _k32.SetFilePointerEx(handle, aligned_off, ctypes.byref(pos), FILE_BEGIN):
            raise OSError(f"SetFilePointerEx failed (err={ctypes.get_last_error()})")
        nread = wt.DWORD(0)
        if not _k32.ReadFile(handle, buf, aligned_len, ctypes.byref(nread), None):
            raise OSError(f"ReadFile failed (err={ctypes.get_last_error()})")
        raw = ctypes.string_at(buf, nread.value)
        return raw[delta:delta + num_bytes]
    finally:
        _k32.VirtualFree(buf, 0, MEM_RELEASE)
        _k32.CloseHandle(handle)


class NVMeMemoryStore:
    """Sparse external embedding table stored on NVMe (FP16) with bounded L1 RAM LRU cache."""

    def __init__(self, path: str, num_slots: int, dim: int, l1_max_entries: int = 8192, prefetch_workers: int = 4):
        self.path = os.path.abspath(path)
        self.num_slots = int(num_slots)
        self.dim = int(dim)
        self.row_bytes = self.dim * 2  # float16
        self.l1_max_entries = int(l1_max_entries)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=prefetch_workers)
        self._inflight = {}

        # Real telemetry
        self.l1_hits = 0
        self.nvme_reads = 0
        self.nvme_bytes_read = 0
        self.nvme_time_s = 0.0

    def save_table(self, weights_f32: np.ndarray) -> None:
        """Persist (num_slots, dim) array as sector-padded float16 binary file on NVMe."""
        assert weights_f32.shape == (self.num_slots, self.dim), f"Bad shape: {weights_f32.shape}"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        raw = np.ascontiguousarray(weights_f32, dtype=np.float16).tobytes()
        pad = (-len(raw)) % SECTOR_SIZE
        with open(self.path, "wb") as f:
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)
            f.flush()
            os.fsync(f.fileno())
        self._cache.clear()

    def _fetch_uncached(self, slot_id: int) -> np.ndarray:
        t0 = time.perf_counter()
        raw = _read_sector_unbuffered(self.path, slot_id * self.row_bytes, self.row_bytes)
        dt = time.perf_counter() - t0
        self.nvme_reads += 1
        self.nvme_bytes_read += SECTOR_SIZE  # honest minimum physical read
        self.nvme_time_s += dt
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32, copy=True)

    def _put_l1(self, slot_id: int, vec: np.ndarray) -> None:
        self._cache[slot_id] = vec
        self._cache.move_to_end(slot_id)
        while len(self._cache) > self.l1_max_entries:
            self._cache.popitem(last=False)

    def prefetch(self, slot_ids) -> None:
        """Launch async unbuffered NVMe reads for cold slots ahead of compute."""
        for sid in slot_ids:
            sid = int(sid) % self.num_slots
            if sid not in self._cache and sid not in self._inflight:
                self._inflight[sid] = self._pool.submit(self._fetch_uncached, sid)

    def lookup(self, slot_ids) -> np.ndarray:
        """Return (N, dim) float32 vectors from L1 cache or unbuffered NVMe."""
        out = np.empty((len(slot_ids), self.dim), dtype=np.float32)
        for i, sid in enumerate(slot_ids):
            sid = int(sid) % self.num_slots
            if sid in self._cache:
                self.l1_hits += 1
                self._cache.move_to_end(sid)
                out[i] = self._cache[sid]
            elif sid in self._inflight:
                vec = self._inflight.pop(sid).result()
                self._put_l1(sid, vec)
                out[i] = vec
            else:
                vec = self._fetch_uncached(sid)
                self._put_l1(sid, vec)
                out[i] = vec
        return out

    def stats(self) -> dict:
        total = self.l1_hits + self.nvme_reads
        return {
            "l1_hits": self.l1_hits,
            "nvme_reads": self.nvme_reads,
            "hit_rate": (self.l1_hits / total) if total else 0.0,
            "nvme_bytes_read": self.nvme_bytes_read,
            "avg_nvme_us": (self.nvme_time_s / self.nvme_reads * 1e6) if self.nvme_reads else 0.0,
            "l1_entries": len(self._cache),
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)
