"""Minimal grayscale PNG reader/writer (stdlib only).

Writes 8-bit grayscale PNGs with filter 0; reads 8-bit grayscale PNGs
with filters 0-4 (Sub, Up, Average, Paeth). Enough to save scanned pages
that render on GitHub, without Pillow or OpenCV.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind)
    crc = zlib.crc32(data, crc)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc & 0xFFFFFFFF)


def write_png_gray(image: np.ndarray, path: str) -> None:
    """Write a 2-D uint8 (or float 0..255) array as a grayscale PNG."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("write_png_gray expects a 2-D grayscale array")
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    h, w = img.shape
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    raw = b"".join(b"\x00" + img[row].tobytes() for row in range(h))
    data = _SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9))
    data += _chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(data)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_gray(path: str) -> np.ndarray:
    """Read an 8-bit grayscale PNG into a uint8 array."""
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(_SIGNATURE):
        raise ValueError("not a PNG file")
    pos = len(_SIGNATURE)
    idat = b""
    width = height = bit_depth = colour = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            width, height, bit_depth, colour, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            break
        pos += 12 + length
    if colour != 0 or bit_depth != 8:
        raise ValueError(f"only 8-bit grayscale PNGs are supported (colour={colour}, depth={bit_depth})")
    raw = zlib.decompress(idat)
    stride = width + 1
    if len(raw) < stride * height:
        raise ValueError("truncated PNG pixel data")
    out = np.zeros((height, width), dtype=np.uint8)
    prev = np.zeros(width, dtype=int)
    for y in range(height):
        row = raw[y * stride : (y + 1) * stride]
        ftype = row[0]
        cur = np.frombuffer(row[1:], dtype=np.uint8).astype(int)
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(1, width):
                cur[i] = (cur[i] + cur[i - 1]) & 0xFF
        elif ftype == 2:
            cur = (cur + prev) & 0xFF
        elif ftype == 3:
            left = 0
            for i in range(width):
                cur[i] = (cur[i] + ((left + int(prev[i])) // 2)) & 0xFF
                left = cur[i]
        elif ftype == 4:
            left = up_left = 0
            for i in range(width):
                cur[i] = (cur[i] + _paeth(left, int(prev[i]), up_left)) & 0xFF
                up_left = int(prev[i])
                left = cur[i]
        else:
            raise ValueError(f"unsupported PNG filter type {ftype}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    return out
