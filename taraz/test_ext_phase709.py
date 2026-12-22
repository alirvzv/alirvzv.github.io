#!/usr/bin/env python3
"""Phase 709 tests: musicgen. Determinism and scale membership."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 2 bars at 120 bpm = 8 beats = 4 s; at 22050 Hz that is 88200
# samples.  Bar 1 chord is I in C major below middle C: C E G =
# MIDI 48 52 55; bar 2 is V: G B D = 55 59 62.
src = "[notes, audio, info] = musicgen('Bars', 2, 'Seed', 7); "
assert abs(num(src + "x = info.durationSec;") - 4) < 1e-12
assert num(src + "x = numel(audio);") == 88200
assert num(src + "x = info.peak;") <= 0.95
assert num(src + "x = max(abs(audio));") <= 0.95
chords = val(src + "x = info.chords;", "x").tolist()
assert chords[0] == [48.0, 52.0, 55.0]
assert chords[1] == [55.0, 59.0, 62.0]
# Every note pitch class lies in C major {0,2,4,5,7,9,11}.
notes = val(src + "x = notes;", "x").tolist()
assert len(notes) == num(src + "x = info.noteCount;")
assert all(int(r[2]) % 12 in (0, 2, 4, 5, 7, 9, 11) for r in notes)
assert all(0 <= r[0] < 8 and r[1] > 0 for r in notes)
# Same seed, same composition, note for note.
notes2 = val(src + "x = notes;", "x").tolist()
assert notes == notes2
# A minor at root 57: first chord A C E = 45 48 52.
src2 = ("[notes, audio, info] = musicgen('Scale', 'minor', "
        "'Root', 57, 'Bars', 1, 'Seed', 3); x = info.chords;")
assert val(src2, "x").tolist()[0] == [45.0, 48.0, 52.0]
expect_error("musicgen('Scale', 'locrian');")
expect_error("musicgen('Bars', 0);")
expect_error("musicgen('Tempo', 1000);")
print("phase 709 musicgen: all tests passed")
