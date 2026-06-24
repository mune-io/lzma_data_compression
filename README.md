# commavq Token Compression — LZMA

Lossless compression of `.token.npy` files using LZMA (XZ extreme preset).  
All files are concatenated into a single byte stream before compression, which improves the ratio vs compressing files individually.

**Compression ratio: ~2.37x**

## Requirements

```
pip install numpy
```

## Compress

```
python compress_lzma.py <tokens_dir> <output.bin>
```

Example:
```
python compress_lzma.py ./tokens compressed.bin
```

## Decompress

```
python decompress_lzma.py <compressed.bin> <output_dir>
```

Example:
```
python decompress_lzma.py compressed.bin ./restored_tokens
```

Restored files are identical to the originals (same shape, dtype, values).
