#!/usr/bin/env python3
"""Phase 598 tests: videoio AVI/GIF.

AVI frames must round-trip exactly; ffmpeg cross-checks both
directions when present.  GIF with few colours is exact too.
"""
import os
import shutil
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


MAKE = ("[X, Y] = meshgrid(1:32, 1:24); "
        "f1 = cat(3, X * 7, Y * 10, (X + Y) * 4); "
        "f2 = cat(3, 255 - X * 7, Y * 10, X * 4); "
        "frames = {f1, f2, f1}; ")

with tempfile.TemporaryDirectory() as td:
    def path(name):
        return os.path.join(td, name).replace("\\", "/")

    p = path("v.avi")
    e = env(MAKE + f"[n, info] = videoio('write', '{p}', frames, "
            "'FrameRate', 10); "
            f"[F, info] = videoio('read', '{p}'); "
            "d1 = max(abs(F{1}(:) - f1(:))); "
            "d2 = max(abs(F{2}(:) - f2(:)));")
    assert e["d1"][0, 0] == 0.0 and e["d2"][0, 0] == 0.0
    info = e["info"].data[0][0]
    assert info["frames"][0, 0] == 3
    assert info["frameRate"][0, 0] == 10.0
    assert info["width"][0, 0] == 32 and info["height"][0, 0] == 24
    assert abs(info["duration"][0, 0] - 0.3) < 1e-9
    with open(p, "rb") as fh:
        blob = fh.read()
    assert blob[:4] == b"RIFF" and blob[8:12] == b"AVI "
    assert b"idx1" in blob and b"00db" in blob

    e = env(f"fr = videoio('frame', '{p}', 2); "
            f"info = videoio('info', '{p}');")
    assert e["fr"].shape == (24, 32, 3)
    expect_error(f"fr = videoio('frame', '{p}', 4);")

    # GIF with four flat colours quantises exactly.
    p = path("v.gif")
    e = env("f1 = cat(3, 255 * ones(10, 12), zeros(10, 12), "
            "zeros(10, 12)); "
            "f2 = cat(3, zeros(10, 12), 255 * ones(10, 12), "
            "zeros(10, 12)); "
            f"videoio('write', '{p}', {{f1, f2}}, "
            "'FrameRate', 5, 'Loop', 0); "
            f"[F, info] = videoio('read', '{p}'); "
            "d1 = max(abs(F{1}(:) - f1(:))); "
            "d2 = max(abs(F{2}(:) - f2(:)));")
    assert e["d1"][0, 0] == 0.0 and e["d2"][0, 0] == 0.0
    assert e["info"].data[0][0]["frameRate"][0, 0] == 5.0
    with open(p, "rb") as fh:
        assert fh.read(6) == b"GIF89a"

    # GIF gradient: palette approximation stays close.
    p = path("g.gif")
    e = env(MAKE + f"videoio('write', '{p}', frames, "
            "'FrameRate', 10); "
            f"F = videoio('read', '{p}'); "
            "m = mean(abs(F{1}(:) - f1(:)));")
    assert e["m"][0, 0] < 6.0

    expect_error(f"F = videoio('read', '{path('nope.avi')}');")
    bad = path("bad.avi")
    with open(bad, "wb") as fh:
        fh.write(b"not a video at all........")
    expect_error(f"F = videoio('read', '{bad}');")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        # ffmpeg decodes our AVI; frame count and pixels check.
        ours = path("ours.avi")
        env(MAKE + f"videoio('write', '{ours}', frames, "
            "'FrameRate', 10);")
        probe = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", ours,
             "-frames:v", "1", path("ff_frame.png")],
            capture_output=True, text=True)
        assert probe.returncode == 0, probe.stderr
        e = env(f"B = imageio('read', '{path('ff_frame.png')}'); "
                "[X, Y] = meshgrid(1:32, 1:24); "
                "f1 = cat(3, X * 7, Y * 10, (X + Y) * 4); "
                "d = max(abs(B(:) - f1(:)));")
        assert e["d"][0, 0] <= 1.0

        # ffmpeg writes rawvideo AVI; we decode it.
        ff_avi = path("ff.avi")
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc=size=32x24:rate=10:duration=0.3",
             "-c:v", "rawvideo", "-pix_fmt", "bgr24", ff_avi],
            check=True)
        e = env(f"[F, info] = videoio('read', '{ff_avi}');")
        assert e["info"].data[0][0]["frames"][0, 0] == 3
        assert e["F"].data[0][0].shape == (24, 32, 3)

        # ffmpeg writes a GIF; we decode it.
        ff_gif = path("ff.gif")
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc=size=32x24:rate=10:duration=0.3",
             ff_gif], check=True)
        e = env(f"[F, info] = videoio('read', '{ff_gif}');")
        assert e["info"].data[0][0]["frames"][0, 0] >= 2

example = mr.BUILTIN_HELP["videoio"].split("مثال: ", 1)[1]
e = env(example)
assert e["info"].data[0][0]["frames"][0, 0] == 2
print("phase 598 videoio: all tests passed")
