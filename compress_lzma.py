"""
compress_lzma.py  --  lossless compression of .token.npy files

Usage:
    python compress_lzma.py <tokens_dir> <output.bin>

Example:
    python compress_lzma.py . compressed.bin

What it does:
    1. Finds all *.token.npy files in <tokens_dir>
    2. Concatenates raw int16 data from all files
    3. LZMA-compresses the combined byte stream
    4. Writes a single .bin file: header (filenames) + compressed data
"""

import sys
import os
import glob
import struct
import lzma
import numpy as np
import time

MAGIC        = b"TOKV\x01"   # 5 bytes
FNAME_LEN    = 128            # bytes per filename slot in header
TOKENS_SHAPE = (1200, 8, 16)  # fixed for all commavq token files
TOKENS_COUNT = 1200 * 8 * 16  # 153 600 int16 per file


def compress(tokens_dir: str, output_path: str) -> None:
    files = sorted(glob.glob(os.path.join(tokens_dir, "*.token.npy")))
    if not files:
        raise FileNotFoundError(f"No .token.npy files in: {tokens_dir}")

    N = len(files)
    print(f"Found {N} token files in {tokens_dir}")

    names = [os.path.basename(f).replace(".token.npy", "") for f in files]

    # ── Load all files into one flat int16 array ───────────────────────────────
    print("Loading files...")
    t0 = time.time()
    buf = np.empty(N * TOKENS_COUNT, dtype=np.int16)
    for i, path in enumerate(files):
        tok = np.load(path)
        if tok.shape != TOKENS_SHAPE:
            raise ValueError(f"{path}: unexpected shape {tok.shape}, expected {TOKENS_SHAPE}")
        buf[i * TOKENS_COUNT : (i + 1) * TOKENS_COUNT] = tok.reshape(-1)
        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"  loaded {i+1}/{N}", end="\r")
    print()

    raw_bytes = buf.tobytes()
    orig_size = len(raw_bytes)
    print(f"Raw data: {orig_size / 1024 / 1024:.1f} MB  (loaded in {time.time()-t0:.1f}s)")

    # ── LZMA compress ──────────────────────────────────────────────────────────
    print("Compressing with LZMA (this may take a while)...")
    t0 = time.time()
    compressed = lzma.compress(
        raw_bytes,
        format=lzma.FORMAT_XZ,
        preset=lzma.PRESET_EXTREME | 9,
    )
    elapsed = time.time() - t0
    comp_size = len(compressed)
    ratio = orig_size / comp_size
    print(f"Compressed: {comp_size / 1024 / 1024:.1f} MB  "
          f"ratio: {ratio:.2f}x  ({elapsed:.1f}s)")

    # ── Write output ───────────────────────────────────────────────────────────
    # Format:
    #   [5B]  magic TOKV\x01
    #   [4B]  uint32 N  (number of files)
    #   [N * FNAME_LEN bytes]  filenames (null-padded, no extension)
    #   [8B]  uint64  compressed data length
    #   [...]  LZMA-compressed concatenated int16 data
    with open(output_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", N))
        for name in names:
            enc = name.encode("utf-8")[:FNAME_LEN]
            f.write(enc.ljust(FNAME_LEN, b"\x00"))
        f.write(struct.pack("<Q", comp_size))
        f.write(compressed)

    final_size = os.path.getsize(output_path)
    print(f"\nOutput:  {output_path}")
    print(f"Size:    {final_size / 1024 / 1024:.1f} MB  "
          f"(ratio vs raw: {orig_size / final_size:.2f}x)")
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compress_lzma.py <tokens_dir> <output.bin>")
        sys.exit(1)
    compress(sys.argv[1], sys.argv[2])
