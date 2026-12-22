#!/usr/bin/env python3
"""Phase 596 tests: imageio PNG/JPEG.

Independent references: hand-built PNG bytes (zlib + filters) and
ffmpeg encode/decode cross-checks when ffmpeg is present.
"""
import os
import shutil
import struct
import subprocess
import tempfile
import zlib

import numpy as np

import mr
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def png_chunk(ctype, data):
    return struct.pack(">I", len(data)) + ctype + data + \
        struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)


with tempfile.TemporaryDirectory() as td:
    def path(name):
        return os.path.join(td, name).replace("\\", "/")

    # PNG round trip exact: gray, RGB, RGBA, odd size.
    p = path("rgb.png")
    e = env("[X, Y] = meshgrid(1:17, 1:13); "
            "A = cat(3, Y * 10, X * 10, X + Y); "
            f"imageio('write', '{p}', A); "
            f"[B, info] = imageio('read', '{p}'); "
            "d = max(abs(A(:) - B(:)));")
    assert e["d"][0, 0] == 0.0
    assert e["info"].data[0][0]["format"] == "png"
    assert e["info"].data[0][0]["channels"][0, 0] == 3

    p = path("rgba.png")
    e = env("A = cat(3, 200 * ones(4, 5), 100 * ones(4, 5), "
            "50 * ones(4, 5), 128 * ones(4, 5)); "
            f"imageio('write', '{p}', A); B = imageio('read', '{p}');")
    assert e["B"].shape == (4, 5, 4)
    assert e["B"][0, 0, 3] == 128.0

    # Hand-built palette PNG with tRNS and a Sub filter row.
    # 2x1 palette indices [0, 1]; filter Sub: bytes [0, 1].
    raw = bytes([1, 0, 1])
    blob = b"\x89PNG\r\n\x1a\n"
    blob += png_chunk(b"IHDR", struct.pack(
        ">IIBBBBB", 2, 1, 8, 3, 0, 0, 0))
    blob += png_chunk(b"PLTE", bytes([255, 0, 0, 0, 0, 255]))
    blob += png_chunk(b"tRNS", bytes([128, 255]))
    blob += png_chunk(b"IDAT", zlib.compress(raw))
    blob += png_chunk(b"IEND", b"")
    p = path("pal.png")
    with open(p, "wb") as fh:
        fh.write(blob)
    e = env(f"A = imageio('read', '{p}');")
    assert e["A"].shape == (1, 2, 4)
    assert list(e["A"][0, 0]) == [255.0, 0.0, 0.0, 128.0]
    assert list(e["A"][0, 1]) == [0.0, 0.0, 255.0, 255.0]

    # Hand-built 16-bit grayscale PNG.
    raw = b"\x00" + struct.pack(">HH", 0, 65535)
    blob = b"\x89PNG\r\n\x1a\n"
    blob += png_chunk(b"IHDR", struct.pack(
        ">IIBBBBB", 2, 1, 16, 0, 0, 0, 0))
    blob += png_chunk(b"IDAT", zlib.compress(raw))
    blob += png_chunk(b"IEND", b"")
    p = path("g16.png")
    with open(p, "wb") as fh:
        fh.write(blob)
    e = env(f"[A, info] = imageio('read', '{p}');")
    assert list(e["A"].ravel()) == [0.0, 65535.0]
    assert e["info"].data[0][0]["bitDepth"][0, 0] == 16

    # JPEG round trip: smooth gradient survives quality 95 closely.
    p = path("grad.jpg")
    e = env("[X, Y] = meshgrid(1:64, 1:48); "
            "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
            f"imageio('write', '{p}', A, 'Quality', 95); "
            f"B = imageio('read', '{p}'); "
            "d = max(abs(A(:) - B(:))); "
            "m = mean(abs(A(:) - B(:)));")
    assert e["m"][0, 0] < 2.0 and e["d"][0, 0] < 12.0
    with open(p, "rb") as fh:
        head = fh.read(4)
    assert head[:2] == b"\xff\xd8" and head[2:4] == b"\xff\xe0"

    # Grayscale JPEG, odd dimensions.
    p = path("gray.jpg")
    e = env("A = repmat((1:37) * 6, 23, 1); "
            f"imageio('write', '{p}', A, 'Quality', 92); "
            f"B = imageio('read', '{p}'); "
            "d = mean(abs(A(:) - B(:)));")
    assert e["B"].shape == (23, 37)
    assert e["d"][0, 0] < 3.0

    expect_error(f"A = imageio('read', '{path('nope.png')}');")
    bad = path("bad.jpg")
    with open(bad, "wb") as fh:
        fh.write(b"not an image at all........")
    expect_error(f"A = imageio('read', '{bad}');")

    # Hand-built Adam7 interlaced grayscale PNG, 9x9, value
    # 10*x + y at (y, x) zero-based; passes in spec order.
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
              (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2),
              (0, 1, 1, 2)]
    raw = bytearray()
    for x0, y0, dx, dy in passes:
        ys = list(range(y0, 9, dy))
        xs = list(range(x0, 9, dx))
        for y in ys:
            raw.append(0)
            raw += bytes(10 * x + y for x in xs)
    blob = b"\x89PNG\r\n\x1a\n"
    blob += png_chunk(b"IHDR", struct.pack(
        ">IIBBBBB", 9, 9, 8, 0, 0, 0, 1))
    blob += png_chunk(b"IDAT", zlib.compress(bytes(raw)))
    blob += png_chunk(b"IEND", b"")
    p = path("adam7.png")
    with open(p, "wb") as fh:
        fh.write(blob)
    e = env(f"A = imageio('read', '{p}');")
    expected = np.array([[10 * x + y for x in range(9)]
                         for y in range(9)], dtype=float)
    assert np.array_equal(e["A"], expected)

    # ffmpeg cross-checks both directions.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        # ffmpeg encodes a known PNG pattern to JPEG; we decode.
        src_png = path("ff_src.png")
        env("[X, Y] = meshgrid(1:64, 1:48); "
            "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
            f"imageio('write', '{src_png}', A);")
        ff_jpg = path("ff.jpg")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i",
                        src_png, "-q:v", "3", ff_jpg], check=True)
        e = env(f"B = imageio('read', '{ff_jpg}'); "
                "[X, Y] = meshgrid(1:64, 1:48); "
                "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
                "m = mean(abs(A(:) - B(:)));")
        assert e["B"].shape == (48, 64, 3)
        assert e["m"][0, 0] < 4.0

        # ffmpeg decodes our JPEG back to PNG; compare pixels.
        our_jpg = path("ours.jpg")
        env("[X, Y] = meshgrid(1:64, 1:48); "
            "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
            f"imageio('write', '{our_jpg}', A, 'Quality', 95);")
        back_png = path("back.png")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i",
                        our_jpg, back_png], check=True)
        e = env(f"B = imageio('read', '{back_png}'); "
                "[X, Y] = meshgrid(1:64, 1:48); "
                "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
                "m = mean(abs(A(:) - B(:)));")
        assert e["m"][0, 0] < 3.0

        # ffmpeg-written PNG decodes (within its colour-range
        # conversion of one level).
        adam = path("ff.png")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i",
                        src_png, "-vf", "format=rgb24",
                        adam], check=True)
        e = env(f"B = imageio('read', '{adam}'); "
                "[X, Y] = meshgrid(1:64, 1:48); "
                "A = cat(3, X * 4, Y * 5, (X + Y) * 2); "
                "d = max(abs(A(:) - B(:)));")
        assert e["d"][0, 0] <= 1.0

example = mr.BUILTIN_HELP["imageio"].split("مثال: ", 1)[1]
e = env(example)
assert e["B"][0, 0, 0] == 200.0
print("phase 596 imageio: all tests passed")
