"""Writer reference cases for repeat folding (midi-to-score v0.4.3, `build_musicxml_tree(detect_repeats=True)`).

Rebuilds fixtures' ScoreResults from expected.json the way score_piece_m2 builds them (legacy BeatGrid plus
metadata) and writes, to repeat_cases/, pieces with and without repeats: fixtures as they are (some repeat
verbatim), and fixtures with a passage copied onto the bars after it (with one- or two-bar first and second
endings, two repeats in a piece, a repeat right before a key change and one across it, a key-release
piece, and explicit clefs). For each: <name>.json (expected.json's schema, plus optional "clef_segments"),
<name>.rep.musicxml, <name>.rep.clean.musicxml, <name>.rep.easy.musicxml and <name>.map.json (the
repeat_map of the default document).

Usage: python -I make_repeat_cases.py <midi-to-score src dir> <PianoTranscriberTests/Fixtures/SheetMusic>
"""
import bisect, copy, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import xml.etree.ElementTree as ET
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.musicxml import build_musicxml_tree, build_measure_map, _build_measure_layout
from scorer.types import PedalLine, QuantizedNote, ScoreResult

FIX = Path(sys.argv[2])
OUT = FIX / "repeat_cases"
HDR = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
       '"http://www.musicxml.org/dtds/partwise.dtd">\n')


def grid_of(e):
    segs = [MetreSegment(s["start_bar"], s["end_bar"], s["pulse_grouping_id"], s["written_ts_id"], s["quarters_per_beat"])
            for s in e["metre_segments"]]
    return BeatGridV2(beats_sec=list(e["beats_sec"]), downbeat_indices=list(e["downbeat_indices"]), metre_segments=segs,
                      pickup_beats=e["pickup_beats"], tempo_bpm_median=e["tempo_bpm_median"],
                      beat_confidences=list(e["beat_confidences"]))


def result_from(e, title):
    g2 = grid_of(e)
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
    res.metadata["measure_map"] = build_measure_map(res, grid_v2=g2)
    return res


def document(e, title, simplify=None):
    res = result_from(e, title)
    tree = build_musicxml_tree(res, auto_clefs=e.get("auto_clefs", True), detect_repeats=True, simplify=simplify)
    return HDR + ET.tostring(tree.getroot(), encoding="unicode") + "\n", res.metadata.get("repeat_map")


PC_STEP = [("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]


def spell(n):
    n["step"], n["alter"] = PC_STEP[n["pitch"] % 12]
    n["octave"] = n["pitch"] // 12 - 1


def synth(e, s, L, v, title):
    """Bars [s, s+L) copied verbatim onto [s+L+v, s+2L+v); with v, the second ending transposed up a fourth."""
    e = copy.deepcopy(e)
    res = result_from(e, title)
    lay = _build_measure_layout(res)
    d = L + v
    last = s + 2 * d - 1
    if s < 1 or last > lay.last_measure:
        return None
    lens = {lay.ends[m] - lay.starts[m] for m in range(s, last + 1)}
    if len(lens) != 1:
        return None
    mm = {r["measure"]: r for r in res.metadata["measure_map"]}
    ends = [lay.ends[m] for m in range(lay.first_measure, lay.last_measure + 1)]

    def bar(q):
        on = int(q * 24 + 0.5)
        return lay.first_measure + bisect.bisect_right(ends, on)

    out = []
    for n in e["notes"]:
        m = bar(n["onset_quarter"])
        if s + d <= m < s + d + L:
            continue  # replaced by the copy
        if s - 1 <= m <= last + 1 and m <= lay.last_measure and not n["is_grace"]:
            end_q = lay.ends[m] / 24.0
            if n["onset_quarter"] + n["duration_quarter"] > end_q:
                f = (end_q - n["onset_quarter"]) / n["duration_quarter"]
                n["duration_quarter"] = max(1 / 24, end_q - n["onset_quarter"])
                n["duration_beat"] = n["duration_beat"] * f
        out.append(n)
    dq = (lay.starts[s + d] - lay.starts[s]) / 24.0
    dsec = mm[s + d]["start_sec"] - mm[s]["start_sec"]
    dbeat = mm[s + d]["start_beat"] - mm[s]["start_beat"]
    for n in list(out):
        m = bar(n["onset_quarter"])
        if s <= m < s + L:
            c = dict(n)
            c["id"] = n["id"] + "_r"
            c["onset_quarter"] += dq
            c["onset_sec"] += dsec
            c["offset_sec"] += dsec
            c["onset_beat"] += dbeat
            c["measure"] = n["measure"] + d
            out.append(c)
    if v:
        for n in out:
            m = bar(n["onset_quarter"])
            if s + 2 * L + v <= m <= last:
                n["pitch"] = min(108, n["pitch"] + 5)
                spell(n)
    out.sort(key=lambda n: (n["onset_quarter"], n["pitch"]))
    e["notes"] = out
    e["title"] = title
    return e


def write(name, e):
    keep = ["input_mode", "beats_sec", "beat_confidences", "downbeat_indices", "pickup_beats", "tempo_bpm_median",
            "metre_segments", "key_fifths", "key_mode", "pickup_quarters", "trim_offset_sec", "key_segments",
            "tempo_segments", "metre_qpb_segments", "notes", "pedal_lines", "title", "clef_segments", "scale_probs"]
    e = {k: e[k] for k in keep if k in e}
    (OUT / f"{name}.json").write_text(json.dumps(e, allow_nan=False, separators=(",", ":")))
    doc, rm = document(e, e["title"])
    (OUT / f"{name}.rep.musicxml").write_text(doc)
    (OUT / f"{name}.map.json").write_text(json.dumps(rm, separators=(",", ":")))
    for mode in ("clean", "easy"):
        (OUT / f"{name}.rep.{mode}.musicxml").write_text(document(e, e["title"], mode)[0])
    return len(rm["repeats"]) if rm else 0


OUT.mkdir(exist_ok=True)
bases = {}
for name in ["etude_4_4", "modulation_4_4", "sections_4_4", "pickup_4_4", "jig_6_8", "waltz_3_4", "fixture_fr"]:
    e = json.loads((FIX / name / "expected.json").read_text())
    e["title"] = name
    bases[name] = e
cases = {name: bases[name] for name in ["etude_4_4", "modulation_4_4", "sections_4_4", "pickup_4_4"]}
for base, s, L, v in [("etude_4_4", 2, 4, 1), ("etude_4_4", 3, 4, 2), ("jig_6_8", 1, 4, 0), ("sections_4_4", 3, 4, 0),
                      ("sections_4_4", 2, 4, 1), ("fixture_fr", 1, 4, 1)]:
    name = f"{base}__rep{s}_{L}_{v}"
    cases[name] = synth(bases[base], s, L, v, name)
two = synth(bases["waltz_3_4"], 1, 4, 0, "waltz_3_4__two")
cases["waltz_3_4__two"] = synth(two, 11, 4, 1, "waltz_3_4__two")
clefs = copy.deepcopy(bases["etude_4_4"])
clefs["title"] = "etude_4_4__both_treble"
n = len(clefs["measure_map"])
clefs["clef_segments"] = {"1": [[0, n, "treble"]], "2": [[0, n, "treble"]]}
cases["etude_4_4__both_treble"] = clefs
for name, e in cases.items():
    print(f"{name}: {write(name, e)} repeats")
