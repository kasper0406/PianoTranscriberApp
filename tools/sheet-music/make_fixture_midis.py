#!/usr/bin/env python3
"""Write the small synthetic MIDI performances used as sheet-music parity fixtures.

They are generated (not taken from a corpus) so they carry no licence baggage. Each one is a
lightly humanised performance in a different metre, with sustain pedal as CC64:

  waltz_3_4.mid  3/4, ~132 BPM, bass + after-beat chords, pedal per bar          (~45 s)
  jig_6_8.mid    6/8, dotted-quarter ~72 BPM, running eighths in both hands       (~40 s)
  etude_4_4.mid  4/4, ~96 BPM, 16th-note arpeggios over block chords, > 512 notes (~45 s)
  modulation_4_4.mid
                 4/4, 16 bars of C major at ~96 BPM, then 16 bars of E-flat major at ~138 BPM
                 whose last 8 bars put the left hand above middle C: exercises mid-piece key,
                 tempo and clef changes                                            (~70 s)
  pickup_4_4.mid 4/4, ~96 BPM, a two-eighth anacrusis 0.6 s before the first downbeat: the
                 reconciler starts on the downbeat and upstream prepends an opening beat
                 (`prepend_opening_beats_for_notes`)                                (~31 s)
  lead_in_4_4.mid
                 4/4, ~96 BPM, one short note 0.12 s before the first downbeat: too close for the
                 prepend, so Model 2 decodes it before beat 0 and `predict_piece_model2` shifts
                 the grid by a lead beat (v0.4.x decodes a note 0.1 s early onto beat 0)  (~31 s)
  sections_4_4.mid
                 4/4, ~92 BPM, 8 bars of C major, 6 s of silence, 8 bars of A-flat major; the
                 right hand holds half-note melody notes over moving eighths: exercises the
                 silence-gap recursion of the key segmentation and two-voice staves  (~48 s)

Usage: python make_fixture_midis.py OUTPUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import mido
import numpy as np

TICKS_PER_BEAT = 960


class Performance:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.notes: list[tuple[float, float, int, int]] = []  # onset, offset, pitch, velocity
        self.pedals: list[tuple[float, float]] = []

    def note(self, onset: float, dur: float, pitch: int, vel: int, jitter: float = 0.012) -> None:
        on = max(0.0, onset + float(self.rng.normal(0.0, jitter)))
        off = on + max(0.05, dur * float(self.rng.uniform(0.85, 0.98)))
        v = int(np.clip(vel + self.rng.integers(-6, 7), 20, 120))
        self.notes.append((on, off, pitch, v))

    def pedal(self, onset: float, offset: float) -> None:
        self.pedals.append((onset + 0.03, offset - 0.04))

    def write(self, path: Path) -> None:
        events: list[tuple[float, int, mido.Message]] = []
        for on, off, p, v in self.notes:
            events.append((on, 1, mido.Message("note_on", note=p, velocity=v)))
            events.append((off, 0, mido.Message("note_off", note=p, velocity=0)))
        for on, off in self.pedals:
            events.append((on, 2, mido.Message("control_change", control=64, value=127)))
            events.append((off, 0, mido.Message("control_change", control=64, value=0)))
        events.sort(key=lambda e: (e[0], e[1]))
        mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
        track = mido.MidiTrack()
        mid.tracks.append(track)
        tempo = 500_000  # 120 BPM: 1 s = 2 beats
        track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
        last_tick = 0
        for t, _, msg in events:
            tick = int(round(t * TICKS_PER_BEAT * 1e6 / tempo))
            msg.time = max(0, tick - last_tick)
            last_tick = max(last_tick, tick)
            track.append(msg)
        track.append(mido.MetaMessage("end_of_track", time=0))
        mid.save(str(path))


def tempo_curve(n_beats: int, base_ibi: float, rng: np.random.Generator, drift: float) -> np.ndarray:
    """Beat times with a slow random-walk tempo and a ritardando into the last bars."""
    ibis = np.full(n_beats, base_ibi)
    walk = np.cumsum(rng.normal(0.0, drift, n_beats))
    walk -= np.linspace(0.0, walk[-1], n_beats)
    ibis *= np.exp(walk)
    ibis[-6:] *= np.linspace(1.0, 1.25, 6)
    return np.concatenate(([0.4], 0.4 + np.cumsum(ibis)))


C_MAJOR = [0, 2, 4, 5, 7, 9, 11]


def waltz(path: Path) -> None:
    perf = Performance(seed=3)
    bars = 48
    beats = tempo_curve(bars * 3, 60 / 132, perf.rng, 0.01)
    # I - vi - IV - V in G major
    prog = [(43, [59, 62, 67]), (40, [59, 64, 67]), (36, [60, 64, 67]), (38, [57, 62, 66])]
    melody = [71, 74, 72, 71, 69, 67, 69, 71, 74, 76, 74, 72]
    for b in range(bars):
        bass, chord = prog[(b // 2) % 4]
        t0, t1, t2, t3 = beats[3 * b], beats[3 * b + 1], beats[3 * b + 2], beats[3 * b + 3]
        perf.note(t0, t1 - t0, bass, 70)
        for p in chord:
            perf.note(t1, (t2 - t1) * 0.6, p - 12, 48)
            perf.note(t2, (t3 - t2) * 0.6, p - 12, 46)
        m = melody[b % len(melody)]
        if b % 4 == 3:
            perf.note(t0, t3 - t0, m, 78)  # dotted half
        else:
            perf.note(t0, t2 - t0, m, 80)  # half
            perf.note(t2, t3 - t2, melody[(b + 1) % len(melody)], 72)
        perf.pedal(t0, t3)
    perf.write(path)


def jig(path: Path) -> None:
    perf = Performance(seed=6)
    bars = 26
    # One dotted-quarter beat = 3 eighths; build eighth-note times from dotted-quarter beats.
    beats = tempo_curve(bars * 2, 60 / 72, perf.rng, 0.012)
    scale = [62, 64, 66, 67, 69, 71, 73, 74]
    for b in range(bars):
        for half in range(2):
            bi = 2 * b + half
            t0, t1 = beats[bi], beats[bi + 1]
            e = (t1 - t0) / 3
            base = scale[(b + half) % 5]
            for k in range(3):
                vel = 82 if k == 0 else 62
                perf.note(t0 + k * e, e, base + [0, 4, 7][k] + 12 * (half == 1 and b % 3 == 0), vel)
            root = 38 + [0, 5, 7, 0][(b // 2) % 4]
            perf.note(t0, 2 * e, root, 66)
            perf.note(t0 + 2 * e, e, root + 7, 50)
        if b % 2 == 0:
            perf.pedal(beats[2 * b], beats[2 * b + 2])
    perf.write(path)


def etude(path: Path) -> None:
    perf = Performance(seed=9)
    bars = 21  # 21 * 4 * 7 = 588 notes: more than one 512-note Model 2 window
    beats = tempo_curve(bars * 4, 60 / 96, perf.rng, 0.008)
    chords = [[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50]]
    for b in range(bars):
        chord = chords[b % 4]
        for q in range(4):
            bi = 4 * b + q
            t0, t1 = beats[bi], beats[bi + 1]
            s = (t1 - t0) / 4
            arp = [chord[0] + 24, chord[1] + 24, chord[2] + 24, chord[1] + 36]
            if q % 2:
                arp = arp[::-1]
            for k in range(4):
                perf.note(t0 + k * s, s, arp[k], 74 if k == 0 else 58, jitter=0.008)
            for p in chord:
                perf.note(t0, (t1 - t0) * 0.9, p, 60 if q == 0 else 50)
        perf.pedal(beats[4 * b], beats[4 * b + 2])
        perf.pedal(beats[4 * b + 2], beats[4 * b + 4])
    perf.write(path)


def modulation(path: Path) -> None:
    perf = Performance(seed=12)
    first = tempo_curve(16 * 4 + 6, 60 / 96, perf.rng, 0.006)[: 16 * 4]  # drop the ritardando
    second = tempo_curve(16 * 4, 60 / 138, perf.rng, 0.006)
    beats = np.concatenate((first, first[-1] + 60 / 96 + (second - second[0])))
    # I - vi - IV - V, in C major then E-flat major (key signatures 0 and -3).
    progressions = [
        [[48, 60, 64, 67], [45, 60, 64, 69], [41, 60, 65, 69], [43, 59, 62, 67]],
        [[51, 63, 67, 70], [48, 63, 67, 72], [44, 63, 68, 72], [46, 62, 65, 70]],
    ]
    for b in range(32):
        bass, *chord = progressions[b // 16][b % 4]
        high_left = b >= 24
        for q in range(4):
            bi = 4 * b + q
            t0, t1 = beats[bi], beats[bi + 1]
            if q in (0, 2):
                left = [p + 12 for p in chord] if high_left else [bass, bass + 7]
                for p in left:
                    perf.note(t0, (beats[bi + 2] - t0) * 0.9, p, 58)
            # Melody: chord tones an octave up, in eighths.
            e = (t1 - t0) / 2
            for k in range(2):
                perf.note(t0 + k * e, e, chord[(q + k) % 3] + 12, 76 if k == 0 else 62)
        perf.pedal(beats[4 * b], beats[4 * b + 4])
    perf.write(path)


def _opening_piece(perf: Performance, bars: int) -> np.ndarray:
    """12 bars of 4/4 at ~96 BPM (melody in quarters over half-note bass + chords), starting at 1.4 s."""
    beats = tempo_curve(bars * 4, 60 / 96, perf.rng, 0.008) + 1.0
    prog = [(48, [60, 64, 67]), (45, [60, 64, 69]), (41, [60, 65, 69]), (43, [59, 62, 67])]
    melody = [76, 74, 72, 74, 76, 76, 77, 79, 77, 76, 74, 72]
    for b in range(bars):
        bass, chord = prog[b % 4]
        for q in range(4):
            bi = 4 * b + q
            t0, t1 = beats[bi], beats[bi + 1]
            perf.note(t0, t1 - t0, melody[(4 * b + q) % len(melody)], 78 if q == 0 else 66)
            if q in (0, 2):
                perf.note(t0, (beats[bi + 2] - t0) * 0.95, bass, 62)
                for p in chord:
                    perf.note(t0, (beats[bi + 2] - t0) * 0.6, p - 12, 50)
        perf.pedal(beats[4 * b], beats[4 * b + 4])
    return beats


def pickup(path: Path) -> None:
    perf = Performance(seed=15)
    beats = _opening_piece(perf, 12)
    ibi = beats[1] - beats[0]
    perf.note(beats[0] - ibi, ibi / 2, 72, 64, jitter=0.0)  # two-eighth anacrusis
    perf.note(beats[0] - ibi / 2, ibi / 2, 74, 68, jitter=0.0)
    perf.write(path)


def lead_in(path: Path) -> None:
    perf = Performance(seed=18)
    beats = _opening_piece(perf, 12)
    perf.note(beats[0] - 0.12, 0.09, 74, 66, jitter=0.0)  # short lead-in note
    perf.write(path)


def sections(path: Path) -> None:
    perf = Performance(seed=21)
    keys = [
        [(48, [64, 67, 72]), (45, [64, 69, 72]), (41, [65, 69, 72]), (43, [62, 67, 71])],  # C major
        [(44, [63, 68, 72]), (41, [63, 68, 72]), (49, [65, 68, 73]), (51, [63, 67, 70])],  # A-flat major
    ]
    t_start = 1.0
    for prog in keys:
        beats = tempo_curve(8 * 4, 60 / 92, perf.rng, 0.006) - 0.4 + t_start
        for b in range(8):
            bass, (lo, mid, top) = prog[b % 4]
            for half in range(2):
                bi = 4 * b + 2 * half
                t0, t2 = beats[bi], beats[bi + 2]
                perf.note(t0, (t2 - t0) * 0.97, top + 12, 80)  # held half-note melody
                e = (t2 - t0) / 4
                for k, p in enumerate([lo, mid, lo + 12 if lo + 12 < top + 12 else mid, mid]):
                    perf.note(t0 + k * e, e * 0.9, p, 56)  # moving eighths underneath
                perf.note(t0, (t2 - t0) * 0.95, bass - 12 if bass > 47 else bass, 64)
            perf.pedal(beats[4 * b], beats[4 * b + 4])
        t_start = beats[-1] + 6.0  # 6 s of silence before the second section
    perf.write(path)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    waltz(out / "waltz_3_4.mid")
    jig(out / "jig_6_8.mid")
    etude(out / "etude_4_4.mid")
    modulation(out / "modulation_4_4.mid")
    pickup(out / "pickup_4_4.mid")
    lead_in(out / "lead_in_4_4.mid")
    sections(out / "sections_4_4.mid")
    for p in sorted(out.glob("*.mid")):
        print(p)


if __name__ == "__main__":
    main()
