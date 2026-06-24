"""
decompress_lzma.py  --  restore .token.npy files from compressed.bin

Usage:
    python decompress_lzma.py <compressed.bin> <output_dir>

Example:
    python decompress_lzma.py compressed.bin restored_tokens/
"""

import sys
import os
import struct
import lzma
import numpy as np
import time

MAGIC        = b"TOKV\x01"
FNAME_LEN    = 128
TOKENS_SHAPE = (1200, 8, 16)
TOKENS_COUNT = 1200 * 8 * 16


def decompress(input_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # ── Read header ────────────────────────────────────────────────────────────
    with open(input_path, "rb") as f:
        magic = f.read(5)
        if magic != MAGIC:
            raise ValueError(f"Not a valid compressed file (bad magic bytes)")

        N = struct.unpack("<I", f.read(4))[0]

        names = []
        for _ in range(N):
            raw = f.read(FNAME_LEN)
            names.append(raw.rstrip(b"\x00").decode("utf-8"))

        comp_size = struct.unpack("<Q", f.read(8))[0]
        compressed = f.read(comp_size)

    print(f"Files to restore: {N}")
    print(f"Compressed size:  {len(compressed) / 1024 / 1024:.1f} MB")

    # ── Decompress ─────────────────────────────────────────────────────────────
    print("Decompressing...")
    t0 = time.time()
    raw_bytes = lzma.decompress(compressed, format=lzma.FORMAT_XZ)
    print(f"Decompressed in {time.time()-t0:.1f}s  "
          f"({len(raw_bytes)/1024/1024:.1f} MB)")

    # ── Validate size ──────────────────────────────────────────────────────────
    expected_bytes = N * TOKENS_COUNT * 2  # int16 = 2 bytes
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"Data size mismatch: got {len(raw_bytes)} bytes, "
            f"expected {expected_bytes} for {N} files"
        )

    # ── Reshape and save ───────────────────────────────────────────────────────
    all_data = np.frombuffer(raw_bytes, dtype=np.int16).reshape(N, *TOKENS_SHAPE)

    print(f"Saving {N} files to {output_dir} ...")
    t0 = time.time()
    for i, name in enumerate(names):
        out_path = os.path.join(output_dir, name + ".token.npy")
        np.save(out_path, all_data[i])
        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"  saved {i+1}/{N}", end="\r")
    print()
    print(f"Done in {time.time()-t0:.1f}s.  Restored {N} files to: {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python decompress_lzma.py <compressed.bin> <output_dir>")
        sys.exit(1)
    decompress(sys.argv[1], sys.argv[2])
