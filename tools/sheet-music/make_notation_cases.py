"""Writer-only reference cases for the sheet-music tests (midi-to-score v0.4.3).

Rebuilds a fixture's ScoreResult from its expected.json the way score_piece_m2 builds it (legacy
BeatGrid plus metadata, with the measure map of the uncorrected result), checks that
build_musicxml_tree reproduces expected.musicxml, and writes seeded variants of it with their
reference documents (default, "clean" and "easy") to notation_cases/. The variants move notes about
(grace notes, voice lanes, unequal chords, tuplets, pickups, pedals) and add the marks the 12
fixtures lack: rolled chords across voices (the "arp." cue), crescendo and diminuendo hairpins,
and 8va / 8vb brackets.

Usage: python -I make_notation_cases.py <midi-to-score src dir> <PianoTranscriberTests/Fixtures/SheetMusic>
"""
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import xml.etree.ElementTree as ET

from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.musicxml import build_musicxml_tree, build_measure_map, _build_measure_layout
from scorer.types import PedalLine, QuantizedNote, ScoreResult

FIX = Path(sys.argv[2])
OUT = FIX / "notation_cases"
# (fixture, seed): each has a hairpin, an "arp." cue and an 8vb bracket.
CASES = [("pickup_4_4", 23), ("pickup_4_4", 37)]
HDR = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
       '"http://www.musicxml.org/dtds/partwise.dtd">\n')


def result_from(e, title):
    segs = [MetreSegment(s["start_bar"], s["end_bar"], s["pulse_grouping_id"], s["written_ts_id"], s["quarters_per_beat"])
            for s in e["metre_segments"]]
    g2 = BeatGridV2(beats_sec=list(e["beats_sec"]), downbeat_indices=list(e["downbeat_indices"]), metre_segments=segs,
                    pickup_beats=e["pickup_beats"], tempo_bpm_median=e["tempo_bpm_median"],
                    beat_confidences=list(e["beat_confidences"]))
    notes = [QuantizedNote(note_id=n["id"], pitch=n["pitch"], onset_sec=n["onset_sec"], offset_sec=n["offset_sec"],
                           velocity=n["velocity"], onset_beat=n["onset_beat"], duration_beat=n["duration_beat"],
                           onset_quarter=n["onset_quarter"], duration_quarter=n["duration_quarter"], measure=n["measure"],
                           beat_in_measure=n["beat_in_measure"], subdivision=n["subdivision"], staff=n["staff"],
                           voice=n["voice"], step=n["step"], alter=n["alter"], octave=n["octave"],
                           under_pedal=n["under_pedal"], is_grace=n["is_grace"]) for n in e["notes"]]
    meta = {"metre_segments": g2.measure_time_signatures(), "metre_qpb_segments": [tuple(s) for s in e["metre_qpb_segments"]],
            "pickup_quarters": e["pickup_quarters"], "key_segments": [tuple(s) for s in e["key_segments"]],
            "tempo_segments": [tuple(s) for s in e["tempo_segments"]], "trim_offset_sec": e["trim_offset_sec"]}
    if "clef_segments" in e:
        meta["clef_segments"] = {int(k): [tuple(s) for s in v] for k, v in e["clef_segments"].items()}
    res = ScoreResult(g2.to_legacy_beat_grid(), e["key_fifths"], e["key_mode"], notes,
                      [PedalLine(**p) for p in e["pedal_lines"]], title=title, composer="", metadata=meta)
    # As score_piece_m2 leaves it: the measure map of the uncorrected result.
    res.metadata["measure_map"] = build_measure_map(res, grid_v2=g2)
    return res


def document(e, title, simplify=None):
    tree = build_musicxml_tree(result_from(e, title), auto_clefs=e.get("auto_clefs", True), detect_repeats=False,
                               simplify=simplify)
    return HDR + ET.tostring(tree.getroot(), encoding="unicode") + "\n"


PC_STEP = [("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]


def spell(n):
    n["step"], n["alter"] = PC_STEP[n["pitch"] % 12]
    n["octave"] = n["pitch"] // 12 - 1


def notation_fuzz(e, rng):
    """Velocity ramps, rolled chords and very high/low passages (dynamics, hairpins, <arpeggiate/>, 8va/8vb)."""
    notes = e["notes"]
    kinds = rng.sample(["ramps", "subito", "rolls", "rollvoices", "high", "low", "flatvel", "rollgrace"], rng.randint(2, 5))
    if not notes:
        return kinds
    order = sorted(range(len(notes)), key=lambda i: notes[i]["onset_quarter"])
    if "flatvel" in kinds:
        v = rng.randint(20, 120)
        for n in notes:
            n["velocity"] = max(1, min(127, v + rng.randint(-3, 3)))
    if "ramps" in kinds:
        for _ in range(rng.randint(1, 4)):
            a = rng.randrange(len(order))
            b = min(len(order), a + rng.randint(8, 80))
            v0, v1 = rng.randint(20, 120), rng.randint(20, 120)
            for k, i in enumerate(order[a:b]):
                t = k / max(1, b - a - 1)
                notes[i]["velocity"] = max(1, min(127, int(round(v0 + (v1 - v0) * t)) + rng.randint(-4, 4)))
    if "subito" in kinds:
        a = rng.randrange(len(order))
        v = rng.choice([25, 40, 100, 120])
        for i in order[a:a + rng.randint(10, 60)]:
            notes[i]["velocity"] = max(1, min(127, v + rng.randint(-5, 5)))
    if "high" in kinds or "low" in kinds:
        for _ in range(rng.randint(1, 3)):
            a = rng.randrange(len(order))
            span = order[a:a + rng.randint(6, 60)]
            for i in span:
                n = notes[i]
                if "high" in kinds and n["staff"] == 1:
                    n["pitch"] = min(108, max(n["pitch"], 74) + rng.choice([12, 12, 24]))
                    spell(n)
                elif "low" in kinds and n["staff"] == 2:
                    n["pitch"] = max(21, min(n["pitch"], 45) - rng.choice([12, 12, 24]))
                    spell(n)
    if "rolls" in kinds or "rollvoices" in kinds or "rollgrace" in kinds:
        new = []
        for r in range(rng.randint(1, 6)):
            base = notes[rng.randrange(len(notes))]
            if base["is_grace"]:
                continue
            k = rng.randint(3, 6)
            gap = rng.choice([0.008, 0.015, 0.02, 0.03, 0.045, 0.06, 0.08])
            down = rng.random() < 0.3
            p = base["pitch"]
            pitches = [p]
            for _ in range(k - 1):
                pitches.append(pitches[-1] + rng.choice([2, 3, 4, 5, 7, 8]))
            if pitches[-1] > 108:
                pitches = [x - (pitches[-1] - 108) for x in pitches]
            if down:
                pitches = pitches[::-1]
            tick_step = rng.choice([0, 0, 1, 2, 3, 6, 12])
            hold = rng.choice([0.03, 0.1, 0.4, 1.0])
            for t, pt in enumerate(pitches):
                nn = dict(base)
                nn["id"] = f"roll_{r}_{t}"
                nn["pitch"] = max(21, pt)
                spell(nn)
                nn["onset_sec"] = base["onset_sec"] + t * gap * rng.choice([1, 1, 1, 0.7, 1.3])
                nn["offset_sec"] = base["onset_sec"] + (k - 1) * gap + hold + rng.choice([0, 0.02, -0.02])
                nn["onset_quarter"] = base["onset_quarter"] + t * tick_step / 24
                nn["duration_quarter"] = rng.choice([0.5, 1.0, 1.5, 2.0, 3.0])
                nn["is_grace"] = "rollgrace" in kinds and t == 0 and rng.random() < 0.3
                if "rollvoices" in kinds:
                    nn["voice"] = rng.choice([1, 1, 2, 3])
                nn["under_pedal"] = rng.random() < 0.5
                new.append(nn)
        if rng.random() < 0.5:
            notes.extend(new)
        else:
            for nn in new:
                notes.insert(rng.randrange(len(notes) + 1), nn)
    return kinds


TS_CHOICES = [  # (grouping, written_ts_id, qpb)
    (2, 0, 0.5), (3, 3, 0.5), (0, 2, 0.5), (2, 0, 1.0), (1, 1, 1.0), (0, 2, 1.0), (3, 3, 1.5), (0, 4, 2.0), (5, 5, 1.5), (1, 6, 0.5), (4, 7, 1.5),
    (1, 9, 2.0), (3, 10, 3.0), (7, 11, 1.0), (7, 12, 0.5), (9, 17, 1.0), (6, 6, 1.5),
]
DUR_DIVS = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18, 20, 24, 30, 32, 36, 40, 48, 60, 72, 96, 120]


def fuzz(e, rng):
    e = copy.deepcopy(e)
    notes = e["notes"]
    n_beats = len(e["beats_sec"])
    kinds = rng.sample(["onsets", "durations", "voices", "staves", "grace", "spelling", "triplets", "fine",
                        "downbeats", "metre", "pickup", "pedals", "keys", "tempo", "chords",
                        "detached", "overlap", "notempo", "augunison", "latepickup"], rng.randint(3, 9))
    p = rng.choice([0.05, 0.15, 0.3])
    for n in notes:
        if "onsets" in kinds and rng.random() < p:
            n["onset_quarter"] = max(-0.5, n["onset_quarter"] + rng.randint(-12, 12) / 24)
        if "durations" in kinds and rng.random() < p:
            n["duration_quarter"] = rng.choice(DUR_DIVS) / 24 * rng.choice([1, 1, 1, 2])
        if "voices" in kinds and rng.random() < p:
            n["voice"] = rng.choice([1, 2, 2, 3, 4, 5])
        if "staves" in kinds and rng.random() < p:
            n["staff"] = 3 - n["staff"]
        if "grace" in kinds and rng.random() < p / 2:
            n["is_grace"] = True
        if "spelling" in kinds and rng.random() < p:
            # an enharmonic respelling (or a wrong one the writer must reject)
            n["step"], n["alter"] = rng.choice([("C", 1), ("D", -1), ("E", 1), ("F", -1), ("B", 1), ("C", -1),
                                                ("G", 2), ("A", -2), (n["step"], n["alter"] + rng.choice([-1, 1]))])
            if rng.random() < 0.5:
                n["octave"] += rng.choice([-1, 0, 1])
        if "fine" in kinds and rng.random() < p:
            n["onset_quarter"] = round(n["onset_quarter"] * 8) / 8 + rng.choice([0, 0.0625, 0.125, 0.1875])
            n["duration_quarter"] = rng.choice([0.0625, 0.125, 0.1875, 0.25, 0.375, 0.0625 * 3, 0.75])
    if "triplets" in kinds:
        for n in notes:
            if rng.random() < 0.6:
                step = rng.choice([3, 6, 3, 1.5])
                n["onset_quarter"] = round(n["onset_quarter"] * step) / step
                n["duration_quarter"] = rng.choice([1, 1, 2, 4]) / step
    if "chords" in kinds:
        # unequal durations within one (staff, voice, onset)
        for i in range(1, len(notes)):
            a, b = notes[i - 1], notes[i]
            if rng.random() < 0.4:
                b["onset_quarter"] = a["onset_quarter"]
                b["staff"] = a["staff"]
                b["voice"] = a["voice"]
                b["duration_quarter"] = rng.choice([a["duration_quarter"], a["duration_quarter"] * 2, 0.5, 1.0, 3.0])
    if "grace" in kinds:
        # grace runs/chords just before a principal note
        for i in range(1, len(notes) - 2):
            if rng.random() < 0.05:
                k = rng.randint(1, 3)
                tgt = notes[i + k] if i + k < len(notes) else notes[-1]
                for j in range(i, min(i + k, len(notes))):
                    notes[j]["is_grace"] = True
                    notes[j]["onset_quarter"] = tgt["onset_quarter"]
                    notes[j]["staff"] = tgt["staff"]
                    notes[j]["voice"] = tgt["voice"]
                    notes[j]["onset_sec"] = tgt["onset_sec"] - rng.choice([0.01, 0.02, 0.05, 0.1]) * (min(i + k, len(notes)) - j)
    if "downbeats" in kinds:
        dbs = list(e["downbeat_indices"])
        for _ in range(rng.randint(1, 4)):
            if len(dbs) > 3 and rng.random() < 0.5:
                dbs.pop(rng.randrange(1, len(dbs)))
            else:
                k = rng.randrange(0, len(dbs) - 1) if len(dbs) > 1 else 0
                lo, hi = dbs[k], (dbs[k + 1] if k + 1 < len(dbs) else n_beats)
                if hi - lo >= 2:
                    dbs.insert(k + 1, rng.randrange(lo + 1, hi))
        if rng.random() < 0.2:
            dbs.append(n_beats + 3)  # out of range: ignored
        e["downbeat_indices"] = sorted(set(dbs))
    if "metre" in kinds:
        n_bars = max(2, len(e["downbeat_indices"]))
        cuts = sorted(set([0] + [rng.randrange(1, n_bars) for _ in range(rng.randint(1, 3))]))
        segs, qsegs = [], []
        for i, s in enumerate(cuts):
            end = cuts[i + 1] if i + 1 < len(cuts) else n_bars + rng.choice([0, 0, 5])
            g, w, q = rng.choice(TS_CHOICES)
            segs.append({"start_bar": s, "end_bar": end, "pulse_grouping_id": g, "written_ts_id": w,
                         "quarters_per_beat": q, "runner_up_ts_id": None, "ts_margin": 0.0})
            qsegs.append([s, end, q])
        e["metre_segments"] = segs
        e["metre_qpb_segments"] = qsegs if rng.random() < 0.9 else []
        if rng.random() < 0.5:
            # note measures from the nominal layout, so the mixed-metre vote can go either way
            r = result_from(e, "x")
            nom = _build_measure_layout(r)
            for n in notes:
                if rng.random() < 0.8:
                    on = max(0, int(round(n["onset_quarter"] * 24)))
                    n["measure"] = nom.div_to_measure_rel(on)[0]
    if "pickup" in kinds:
        e["pickup_quarters"] = rng.choice([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 0.25])
    if "pedals" in kinds:
        top = max((n["onset_quarter"] + n["duration_quarter"] for n in notes), default=4)
        lines = []
        for _ in range(rng.randint(1, 12)):
            on = rng.randint(-4, int(top * 24) + 10) / 24
            off = on + rng.choice([0, 1, 3, 6, 12, 24, 30, 48, 100]) / 24
            lines.append({"onset_beat": 0.0, "offset_beat": 0.0, "onset_quarter": on, "offset_quarter": off})
        e["pedal_lines"] = lines if rng.random() < 0.7 else e["pedal_lines"] + lines
    if "keys" in kinds:
        n_bars = max(2, len(e["downbeat_indices"]))
        cuts = sorted(set([0] + [rng.randrange(1, n_bars) for _ in range(rng.randint(0, 3))]))
        e["key_segments"] = [[s, cuts[i + 1] if i + 1 < len(cuts) else n_bars, rng.randint(-7, 7), rng.choice(["major", "minor"])]
                             for i, s in enumerate(cuts)]
    if "tempo" in kinds:
        n_bars = max(2, len(e["downbeat_indices"]))
        cuts = sorted(set([0] + [rng.randrange(1, n_bars) for _ in range(rng.randint(0, 3))]))
        e["tempo_segments"] = [[s, cuts[i + 1] if i + 1 < len(cuts) else n_bars, rng.uniform(30, 250)]
                               for i, s in enumerate(cuts)]
    if "detached" in kinds:
        # shortened notes leave micro-rests for the tidy pass (staccato / absorbed gaps)
        for n in notes:
            if rng.random() < 0.5:
                n["duration_quarter"] = max(1 / 24, n["duration_quarter"] * rng.choice([0.3, 0.5, 0.75, 0.9]) - rng.choice([0, 1, 2, 3]) / 24)
    if "overlap" in kinds:
        # overlapping notes in one voice: overflow lanes and superseded tied tails
        for i in range(1, len(notes)):
            if rng.random() < 0.25:
                a, b = notes[i - 1], notes[i]
                b["staff"], b["voice"] = a["staff"], a["voice"]
                b["onset_quarter"] = a["onset_quarter"] + rng.choice([0, 0.25, 0.5, 1.0])
                b["duration_quarter"] = rng.choice([0.5, 1.0, 2.0, 3.0, 5.0])
                if rng.random() < 0.3:
                    b["pitch"] = a["pitch"]
                    b["step"], b["alter"], b["octave"] = a["step"], a["alter"], a["octave"]
    if "notempo" in kinds:
        e["tempo_segments"] = []
        if rng.random() < 0.5:
            e["tempo_bpm_median"] = rng.choice([e["tempo_bpm_median"] * 2, e["tempo_bpm_median"] / 2, 300.0, 15.0])
    if "augunison" in kinds:
        # E5 + E#5-style chords in one voice
        for i in range(1, len(notes)):
            if rng.random() < 0.15:
                a, b = notes[i - 1], notes[i]
                b.update(onset_quarter=a["onset_quarter"], duration_quarter=a["duration_quarter"], staff=a["staff"],
                         voice=a["voice"], is_grace=a["is_grace"])
                b["pitch"] = a["pitch"] + rng.choice([1, -1])
                b["step"], b["alter"] = a["step"], a["alter"] + (b["pitch"] - a["pitch"])
                b["octave"] = a["octave"]
    if "latepickup" in kinds:
        e["pickup_quarters"] = rng.choice([1.0, 2.0, 3.0, 1.5])
        pu = e["pickup_quarters"]
        if rng.random() < 0.5:
            # notes start part-way into the pickup (trimmed) or after it (silent pickup)
            shift = rng.choice([0.25, 0.5, 1.0, pu, pu + 0.5])
            first = min((n["onset_quarter"] for n in notes), default=0.0)
            for n in notes:
                n["onset_quarter"] = n["onset_quarter"] - first + shift
    if rng.random() < 0.7:
        kinds = kinds + notation_fuzz(e, rng)
    e["fuzz_kinds"] = kinds
    return e


def main():
    OUT.mkdir(exist_ok=True)
    for name, seed in CASES:
        e = json.loads((FIX / name / "expected.json").read_text())
        assert document(e, name) == (FIX / name / "expected.musicxml").read_text(), \
            f"{name}: rebuilt result does not reproduce expected.musicxml"
        v = fuzz(e, random.Random(f"{name}/{seed}"))
        v["title"] = name
        tag = f"{name}__fuzz{seed}"
        (OUT / f"{tag}.json").write_text(json.dumps(v))
        (OUT / f"{tag}.musicxml").write_text(document(v, name))
        for mode in ("clean", "easy"):
            (OUT / f"{tag}.{mode}.musicxml").write_text(document(v, name, simplify=mode))
        print(tag, v["fuzz_kinds"])


if __name__ == "__main__":
    main()
