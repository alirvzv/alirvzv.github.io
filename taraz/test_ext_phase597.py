#!/usr/bin/env python3
"""Phase 597 tests: audioio WAV/FLAC.

FLAC is lossless: decoded samples must equal the quantised input
exactly.  ffmpeg cross-checks both directions when present.
"""
import os
import shutil
import struct
import subprocess
import tempfile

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


with tempfile.TemporaryDirectory() as td:
    def path(name):
        return os.path.join(td, name).replace("\\", "/")

    # FLAC stereo round trip, exact at 16-bit quantisation.
    p = path("tone.flac")
    e = env("t = (0:7999)' / 8000; "
            "y = [0.5 * sin(2 * pi * 440 * t), "
            "     0.25 * sin(2 * pi * 220 * t)]; "
            f"[n, info] = audioio('write', '{p}', y, 8000, "
            "'Metadata', struct('title', 'tone', "
            "'artist', 'taraz')); "
            f"[z, fs, info] = audioio('read', '{p}'); "
            "d = max(abs(y(:) - z(:)));")
    assert e["fs"][0, 0] == 8000
    assert e["d"][0, 0] <= 1 / 32768
    assert e["info"].data[0][0]["format"] == "flac"
    meta = e["info"].data[0][0]["metadata"].data[0][0]
    assert meta["title"] == "tone" and meta["artist"] == "taraz"
    with open(p, "rb") as fh:
        assert fh.read(4) == b"fLaC"
    # Compression actually compresses a pure tone.
    assert os.path.getsize(p) < 8000 * 2 * 2 // 2

    # Silence and constant and noise-ish signal, 24-bit mono.
    p = path("mix.flac")
    e = env("y = [zeros(1000, 1); 0.5 * ones(1000, 1); "
            "0.1 * sin((1:2000)' * 1.7)]; "
            f"audioio('write', '{p}', y, 44100, "
            "'BitsPerSample', 24); "
            f"[z, fs, info] = audioio('read', '{p}'); "
            "d = max(abs(y - z));")
    assert e["d"][0, 0] <= 1 / (1 << 23)
    assert e["info"].data[0][0]["bitsPerSample"][0, 0] == 24

    # Sample range read (1-based).
    e = env(f"z = audioio('read', '{p}', [1001 1003]);")
    assert e["z"].shape == (3, 1)
    assert abs(e["z"][0, 0] - 0.5) < 1e-6

    # WAV 16/24/float round trips + LIST INFO metadata.
    for bits in ("16", "24", "'float'"):
        p = path(f"w{bits.strip(chr(39))}.wav")
        e = env("t = (0:3999)' / 8000; "
                "y = 0.75 * sin(2 * pi * 330 * t); "
                f"audioio('write', '{p}', y, 8000, "
                f"'BitsPerSample', {bits}, 'Metadata', "
                "struct('title', 'wavtone')); "
                f"[z, fs, info] = audioio('read', '{p}'); "
                "d = max(abs(y - z));")
        tol = 1e-6 if bits == "'float'" else \
            2 / (1 << (int(bits) - 1))
        assert e["d"][0, 0] <= tol, (bits, e["d"])
        meta = e["info"].data[0][0]["metadata"].data[0][0]
        assert meta["title"] == "wavtone"

    # Hand-built 8-bit WAV: unsigned samples 128, 255, 0.
    data = bytes([128, 255, 0])
    fmt = struct.pack("<HHIIHH", 1, 1, 8000, 8000, 1, 8)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + \
        b"data" + struct.pack("<I", len(data)) + data + b"\x00"
    p = path("hand.wav")
    with open(p, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    e = env(f"y = audioio('read', '{p}');")
    assert list(e["y"].ravel()) == [0.0, 127 / 128, -1.0]

    expect_error(f"y = audioio('read', '{path('nope.flac')}');")
    bad = path("bad.flac")
    with open(bad, "wb") as fh:
        fh.write(b"not audio at all........")
    expect_error(f"y = audioio('read', '{bad}');")

    # ffmpeg cross-checks: decode our FLAC, encode FLAC we decode.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        ours = path("ours.flac")
        env("t = (0:7999)' / 8000; "
            "y = [0.5 * sin(2 * pi * 440 * t), "
            "     0.5 * sin(2 * pi * 440 * t)]; "
            f"audioio('write', '{ours}', y, 8000);")
        back = path("back.wav")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", ours,
                        back], check=True)
        e = env(f"[z, fs] = audioio('read', '{back}'); "
                "t = (0:7999)' / 8000; "
                "y = 0.5 * sin(2 * pi * 440 * t); "
                "d = max(abs(y - z(:, 1)));")
        assert e["d"][0, 0] <= 2 / 32768

        src_wav = path("src.wav")
        env("t = (0:7999)' / 8000; "
            "y = [0.6 * sin(2 * pi * 550 * t), "
            "     0.3 * cos(2 * pi * 275 * t)]; "
            f"audioio('write', '{src_wav}', y, 8000);")
        ff_flac = path("ff.flac")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i",
                        src_wav, ff_flac], check=True)
        e = env(f"[z, fs, info] = audioio('read', '{ff_flac}'); "
                "t = (0:7999)' / 8000; "
                "y = [0.6 * sin(2 * pi * 550 * t), "
                "     0.3 * cos(2 * pi * 275 * t)]; "
                "d = max(abs(y(:) - z(:)));")
        assert e["d"][0, 0] <= 2 / 32768

example = mr.BUILTIN_HELP["audioio"].split("مثال: ", 1)[1]
e = env(example)
assert e["fs"][0, 0] == 8000 and e["z"].shape == (8000, 1)
print("phase 597 audioio: all tests passed")
