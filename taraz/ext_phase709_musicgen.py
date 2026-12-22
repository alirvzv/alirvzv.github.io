"""Phase 709: generative music composition (musicgen).

A seeded Markov melody over a named scale, harmonised by the
I-V-vi-IV progression (transposed into the scale), rendered to audio
with a harmonic tone and exponential decay envelope.  The generator
is fully deterministic for a given seed -- its own linear congruential
generator, not global RNG state -- so a composition is reproducible
and testable note for note.  Notes are returned as
[startBeat, durationBeats, midi, velocity] rows.
"""
import math

_SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "pentatonic": [0, 2, 4, 7, 9],
    "blues": [0, 3, 5, 6, 7, 10],
}
# Chord roots as scale degrees for I-V-vi-IV (0-based), with the
# triad built from scale steps +0/+2/+4 above each root.
_PROGRESSION = [0, 4, 5, 3]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def musicgen(it, a):
        if len(a) % 2 != 0:
            raise EvalError("musicgen گزینه‌های جفت نام-مقدار "
                            "می‌خواهد: [notes, audio, info] = "
                            "musicgen('Scale', 'major', 'Bars', 4, "
                            "'Tempo', 120, 'Seed', 1)")
        opts = H["name_value"]("musicgen", list(a),
                               ["Scale", "Root", "Bars", "Tempo",
                                "Seed", "SampleRate"])
        scale_name = H["text_of"](opts["Scale"]) \
            if "Scale" in opts else "major"
        if scale_name is None \
                or scale_name.strip().lower() not in _SCALES:
            raise EvalError("musicgen: Scale یکی از major و minor و "
                            "dorian و pentatonic و blues است")
        scale = _SCALES[scale_name.strip().lower()]

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        root = int(opt("Root", 60))
        if not 12 <= root <= 96:
            raise EvalError("musicgen: Root نت MIDI میان 12 و 96 است")
        bars = int(opt("Bars", 4))
        if not 1 <= bars <= 64:
            raise EvalError("musicgen: Bars میان 1 و 64 است")
        tempo = opt("Tempo", 120.0)
        if not np.isfinite(tempo) or not 20 <= tempo <= 300:
            raise EvalError("musicgen: Tempo میان 20 و 300 ضرب در "
                            "دقیقه است")
        seed = int(opt("Seed", 1))
        fs = int(opt("SampleRate", 22050))
        if not 4000 <= fs <= 48000:
            raise EvalError("musicgen: SampleRate میان 4000 و 48000 "
                            "است")

        # Deterministic LCG (Numerical Recipes constants).
        state = (seed * 2654435761 + 12345) % (2 ** 32)

        def rnd():
            nonlocal state
            state = (1664525 * state + 1013904223) % (2 ** 32)
            return state / 2 ** 32

        def degree_midi(deg):
            octv, step = divmod(deg, len(scale))
            return root + 12 * octv + scale[step]

        # Melody: eighth-note grid, Markov steps favouring small
        # motion and chord tones on strong beats; rests allowed.
        notes = []
        deg = len(scale)                      # start on the octave
        total_beats = bars * 4
        beat = 0.0
        while beat < total_beats - 1e-9:
            bar = int(beat // 4)
            chord_root = _PROGRESSION[bar % 4] % len(scale)
            chord_tones = {(chord_root + s) % len(scale)
                           for s in (0, 2, 4)}
            strong = abs(beat % 1.0) < 1e-9
            r = rnd()
            if r < 0.12 and not strong:
                beat += 0.5                   # rest
                continue
            step_choices = [-2, -1, -1, 0, 1, 1, 2, 3, -3]
            deg += step_choices[int(rnd() * len(step_choices))]
            deg = max(0, min(2 * len(scale), deg))
            if strong and deg % len(scale) not in chord_tones \
                    and rnd() < 0.8:
                # Snap to the nearest chord tone.
                cands = [d for d in range(max(0, deg - 3), deg + 4)
                         if d % len(scale) in chord_tones]
                if cands:
                    deg = min(cands, key=lambda d: abs(d - deg))
            dur = 0.5 if rnd() < 0.7 else 1.0
            dur = min(dur, total_beats - beat)
            vel = 0.7 + 0.3 * rnd()
            notes.append([beat, dur, degree_midi(deg), vel])
            beat += dur
        # Chord pads: one triad per bar, an octave below the root.
        chords = []
        for bar in range(bars):
            cr = _PROGRESSION[bar % 4] % len(scale)
            triad = [degree_midi(cr + s) - 12 for s in (0, 2, 4)]
            chords.append(triad)
            for m in triad:
                notes.append([bar * 4.0, 4.0, m, 0.35])
        notes.sort(key=lambda row: (row[0], row[2]))
        notes_arr = np.array(notes, dtype=float)

        sec_per_beat = 60.0 / tempo
        total_sec = total_beats * sec_per_beat
        n_samp = int(round(total_sec * fs))
        audio = np.zeros(n_samp)
        for start, dur, midi, vel in notes:
            f = 440.0 * 2.0 ** ((midi - 69) / 12.0)
            i0 = int(round(start * sec_per_beat * fs))
            length = int(round(dur * sec_per_beat * fs))
            if i0 >= n_samp or length <= 0:
                continue
            length = min(length, n_samp - i0)
            t = np.arange(length) / fs
            env = np.exp(-3.0 * t / max(dur * sec_per_beat, 1e-9)) \
                * np.minimum(1.0, t * fs / 64.0)
            tone = (np.sin(2 * math.pi * f * t)
                    + 0.4 * np.sin(4 * math.pi * f * t)
                    + 0.15 * np.sin(6 * math.pi * f * t))
            audio[i0:i0 + length] += vel * env * tone
        peak = np.max(np.abs(audio)) if n_samp else 0.0
        if peak > 0.95:
            audio = audio * (0.95 / peak)
            peak = 0.95
        fields = ["chords", "durationSec", "sampleRate", "peak",
                  "noteCount", "scale"]
        row = {
            "chords": np.array(chords, dtype=float),
            "durationSec": num(total_sec),
            "sampleRate": num(fs),
            "peak": num(peak),
            "noteCount": num(len(notes)),
            "scale": scale_name.strip().lower(),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [notes_arr, audio.reshape(-1, 1), info])

    return {"musicgen": (
        musicgen,
        "[notes, audio, info] = musicgen('Scale', 'major', 'Root', "
        "60, 'Bars', 4, 'Tempo', 120, 'Seed', 1, 'SampleRate', 22050)\n"
        "تولید موسیقی بذرپذیر و قطعی: ملودی مارکوفی روی گام نام‌برده "
        "(major/minor/dorian/pentatonic/blues) با حرکت گام‌به‌گام و "
        "نشستن روی نت‌های آکورد در ضرب‌های قوی، هارمونی I-V-vi-IV و "
        "رندر صوتی با تن هارمونیک و پوش نمایی. notes ردیف‌های "
        "[startBeat, durationBeats, midi, velocity]، audio موج تک‌کاناله "
        "با قلهٔ حداکثر 0.95 و info آکورد هر میزان و مدت قطعه است؛ "
        "بذر یکسان همیشه همان قطعه را می‌سازد.\n"
        "مثال: [notes, audio, info] = musicgen('Bars', 2, 'Seed', 7)",
        (-1, 3), "بینایی و صوت")}
