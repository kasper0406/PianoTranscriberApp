//
//  MusicXMLWriter.swift
//  PianoTranscriber
//
//  Grand-staff MusicXML 3.1 export, ported from midi-to-score v0.4.3 `scorer/musicxml.py`
//  (`build_musicxml_tree(result, auto_clefs=True, detect_repeats=False, tidy_micro_rests=True)` +
//  `export_musicxml`) for the result `score_piece_m2` returns: a legacy `BeatGrid` (downbeats, no metre
//  segments) plus the metre, metre-QPB, pickup, key and tempo segments as metadata. Upstream's
//  defaults are on: dynamics and hairpins (`ScoreDynamics`), octave brackets (`ScoreOttava`) and
//  rolled chords (`RolledChords`, directions in `MusicXMLDirections.swift`); the "clean"/"easy"
//  simplification (`ScoreSimplify`) is opt-in as upstream. Repeat folding (opt-in upstream) is not ported. The output is byte-identical to Python's `ElementTree` serialisation after
//  `ET.indent(space="  ")`.
//

import Foundation

/// Minimal XML element tree serialised like Python's `xml.etree.ElementTree`.
final class XMLNode {
    let tag: String
    var attributes: [(String, String)]
    var text: String?
    var children: [XMLNode] = []

    init(_ tag: String, _ attributes: [(String, String)] = [], text: String? = nil) {
        self.tag = tag
        self.attributes = attributes
        self.text = text
    }

    @discardableResult
    func add(_ tag: String, _ attributes: [(String, String)] = [], text: String? = nil) -> XMLNode {
        let child = XMLNode(tag, attributes, text: text)
        children.append(child)
        return child
    }

    // Both escape per Unicode scalar: a combining mark after "&" or "<" joins it into one
    // `Character`, which a Character-level comparison would miss.
    static func escapeText(_ s: String) -> String {
        guard s.unicodeScalars.contains(where: { $0 == "&" || $0 == "<" || $0 == ">" }) else { return s }
        var out = String.UnicodeScalarView()
        for scalar in s.unicodeScalars {
            switch scalar {
            case "&": out.append(contentsOf: "&amp;".unicodeScalars)
            case "<": out.append(contentsOf: "&lt;".unicodeScalars)
            case ">": out.append(contentsOf: "&gt;".unicodeScalars)
            default: out.append(scalar)
            }
        }
        return String(out)
    }

    static func escapeAttribute(_ s: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in s.unicodeScalars {
            switch scalar {
            case "&": out.append(contentsOf: "&amp;".unicodeScalars)
            case "<": out.append(contentsOf: "&lt;".unicodeScalars)
            case ">": out.append(contentsOf: "&gt;".unicodeScalars)
            case "\"": out.append(contentsOf: "&quot;".unicodeScalars)
            case "\r": out.append(contentsOf: "&#13;".unicodeScalars)
            case "\n": out.append(contentsOf: "&#10;".unicodeScalars)
            case "\t": out.append(contentsOf: "&#09;".unicodeScalars)
            default: out.append(scalar)
            }
        }
        return String(out)
    }

    /// Serialises with two-space indentation (`ET.indent` then `ET.tostring`).
    func serialized() -> String {
        var out = ""
        write(into: &out, level: 0)
        return out
    }

    private func write(into out: inout String, level: Int) {
        out += "<" + tag
        for (k, v) in attributes { out += " \(k)=\"\(Self.escapeAttribute(v))\"" }
        if children.isEmpty {
            if let text, !text.isEmpty {
                out += ">" + Self.escapeText(text) + "</" + tag + ">"
            } else {
                out += " />"
            }
            return
        }
        out += ">"
        let childIndent = "\n" + String(repeating: "  ", count: level + 1)
        if let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            out += Self.escapeText(text)
        } else {
            out += childIndent
        }
        for (i, child) in children.enumerated() {
            child.write(into: &out, level: level + 1)
            out += i == children.count - 1 ? "\n" + String(repeating: "  ", count: level) : childIndent
        }
        out += "</" + tag + ">"
    }
}

enum MusicXMLWriter {
    static let divisionsPerQuarter = 24

    /// `_DIV_TO_SYMBOL`; `timeModification` is (3, 2) for the triplet values.
    private static let divToSymbol: [Int: (type: String, dots: Int, timeModification: (Int, Int)?)] = [
        144: ("whole", 1, nil), 96: ("whole", 0, nil), 72: ("half", 1, nil), 48: ("half", 0, nil), 36: ("quarter", 1, nil),
        24: ("quarter", 0, nil), 18: ("eighth", 1, nil), 16: ("quarter", 0, (3, 2)), 12: ("eighth", 0, nil),
        9: ("16th", 1, nil), 8: ("eighth", 0, (3, 2)), 6: ("16th", 0, nil), 4: ("16th", 0, (3, 2)),
        3: ("32nd", 0, nil), 2: ("32nd", 0, (3, 2)), 1: ("64th", 0, (3, 2)),
    ]
    static func symbol(_ dur: Int) -> (type: String, dots: Int, timeModification: (Int, Int)?) {
        divToSymbol[dur] ?? ("quarter", 0, nil)
    }
    /// `_DECOMPOSE_ORDER` (a dotted whole, 144, only where `allowedDecomposeOrder` permits it).
    static let decomposeOrder = [144, 96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1]
    /// `_TYPE_TO_BEAM_DEPTH`.
    private static let typeToBeamDepth = ["eighth": 1, "16th": 2, "32nd": 3, "64th": 4]

    private static let sharpOrder = ["F", "C", "G", "D", "A", "E", "B"]
    private static let flatOrder = ["B", "E", "A", "D", "G", "C", "F"]
    static let alterToAccidental = [-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"]
    static let stepToDiatonic = ["C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6]
    private static let stepToPC = ["C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11]
    private static let pcToDefaultSpelling: [(String, Int)] = [
        ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
        ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
    ]

    /// `_decompose_divs`: any positive duration (divisions = 24) greedily as values of `allowed`
    /// (default: `_DECOMPOSE_ORDER` without the dotted whole), 1 where none fits.
    static func decompose(_ total: Int, allowed: [Int]? = nil) -> [Int] {
        let order = allowed ?? Array(decomposeOrder.dropFirst())
        var rem = total
        var out: [Int] = []
        while rem > 0 {
            let d = order.first { $0 <= rem } ?? 1
            out.append(d)
            rem -= d
        }
        return out
    }

    /// `_allowed_decompose_order`: no whole in compound or /8, /16 metres, no half in dotted-beat metres
    /// (beat 36 or 18 divisions), no quarter with an 18-division beat; a dotted whole only when allowed.
    static func allowedDecomposeOrder(_ ts: TimeSignature, beatDivs: Int, allowDottedWhole: Bool = false) -> [Int] {
        let compoundOrShort = ts.isCompound || ts.denominator == 8 || ts.denominator == 16
        let allowHalf = beatDivs != 18 && beatDivs != 36
        let allowQuarter = beatDivs != 18
        return decomposeOrder.filter { d in
            (d != 144 || allowDottedWhole) && (d != 96 || !compoundOrShort) && (d != 48 || allowHalf) && (d != 24 || allowQuarter)
        }
    }

    /// `_decompose_span_for_metre`: `[start, end)` of a measure as `(onset, duration)` values that respect
    /// the metre (whole-bar values, strong mid-bar splits, beat boundaries shifted by `phaseOffset` in a
    /// trimmed pickup, simple-metre syncopations and quarter-note triplets kept whole).
    static func decomposeSpanForMetre(_ start: Int, _ end: Int, ts: TimeSignature, beatDivs: Int, mLen: Int,
                                      isRest: Bool = false, isPickup: Bool = false, phaseOffset: Int = 0) -> [(Int, Int)] {
        let a0 = start, b0 = end
        if b0 <= a0 { return [] }
        let bDivs = max(1, beatDivs)
        let ph = phaseOffset
        let num = ts.numerator, den = ts.denominator
        let compoundOrShort = ts.isCompound || den == 8 || den == 16

        if !isPickup {
            if a0 == 0 && b0 == 144 && mLen == 144 && ((num, den) == (12, 8) || (num, den) == (6, 4) || (num, den) == (3, 2)) {
                return [(0, 144)]
            }
            if a0 == 0 && b0 == 96 && mLen == 96 && !compoundOrShort { return [(0, 96)] }
            if a0 == 0 && b0 == 72 && mLen == 96 && num == 4 && den == 4 { return [(0, 72)] }
        }

        var strongSplits: [Int] = []
        if !isPickup {
            if ((num, den) == (4, 4) || (num, den) == (2, 2)) && mLen == 96 {
                strongSplits = [48]
            } else if ((num, den) == (12, 8) || (num, den) == (6, 4)) && mLen == 144 {
                strongSplits = [72]
            } else if (num, den) == (5, 4) && mLen == 120 {
                strongSplits = [72]
            } else if (num, den) == (4, 2) && mLen == 192 {
                strongSplits = [96]
            }
        }
        var subSpans: [(Int, Int)] = []
        var cur = a0
        for sp in strongSplits where cur < sp && sp < b0 {
            subSpans.append((cur, sp))
            cur = sp
        }
        subSpans.append((cur, b0))

        let baseOrder = allowedDecomposeOrder(ts, beatDivs: bDivs)
        let baseSet = Set(baseOrder)
        var out: [(Int, Int)] = []
        for (subA, subB) in subSpans {
            var pos = subA
            let absSubEndM1 = (subB - 1) + ph
            while pos < subB {
                let rem = subB - pos
                let absPos = pos + ph
                let sameHalf = floorDiv(absPos, 48) == floorDiv(absSubEndM1, 48)
                if (bDivs == 24 || bDivs == 48) && rem == 16 && floorMod(absPos, 8) == 0 && (bDivs == 24 || sameHalf) {
                    out.append((pos, 16))
                    pos += 16
                    continue
                }
                let intoBeat = floorMod(absPos, bDivs)
                if intoBeat != 0 {
                    if !isRest && (bDivs == 24 || bDivs == 48) && sameHalf && floorMod(absPos, 24) == 12 && rem == 24 {
                        out.append((pos, rem))
                        pos += rem
                        continue
                    }
                    for d in decompose(min(rem, bDivs - intoBeat), allowed: baseOrder) {
                        out.append((pos, d))
                        pos += d
                    }
                } else {
                    let allowDW = !isPickup && pos == 0 && subB == mLen && mLen == 144
                    let order = allowDW ? allowedDecomposeOrder(ts, beatDivs: bDivs, allowDottedWhole: true) : baseOrder
                    if baseSet.contains(rem) || (allowDW && rem == 144) {
                        out.append((pos, rem))
                        pos += rem
                    } else {
                        for d in decompose(rem > bDivs ? (rem / bDivs) * bDivs : rem, allowed: order) {
                            out.append((pos, d))
                            pos += d
                        }
                    }
                }
            }
        }
        return out
    }

    /// Python `a % b` for ints (sign of the divisor).
    @inline(__always) static func floorMod(_ a: Int, _ b: Int) -> Int {
        let r = a % b
        return r != 0 && (r < 0) != (b < 0) ? r + b : r
    }

    /// Python `a // b` for ints.
    @inline(__always) static func floorDiv(_ a: Int, _ b: Int) -> Int { (a - floorMod(a, b)) / b }

    /// Python `int(round(x))`.
    @inline(__always) static func pyRoundInt(_ x: Double) -> Int { Int(roundHalfEven(x)) }

    /// Python `round(x, 4)` (correctly rounded decimal).
    static func pyRound4(_ x: Double) -> Double { Double(String(format: "%.4f", x))! }

    /// A quarter-note position or length in divisions, `int(round(q * DIVISIONS_PER_QUARTER))`.
    @inline(__always) static func divs(_ quarters: Double) -> Int { pyRoundInt(quarters * Double(divisionsPerQuarter)) }

    /// Python `max(lo, min(hi, x))` / `np.clip(x, lo, hi)` for finite `x`.
    @inline(__always) static func clamp(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
        let upper = x < hi ? x : hi
        return upper > lo ? upper : lo
    }

    /// `_resolve_note_spelling`: trust the spelled fields only when they reconstruct `pitch`.
    static func resolveSpelling(pitch: Int, step: String, alter: Int, octave: Int) -> (step: String, alter: Int, octave: Int) {
        if let pc = stepToPC[step], (-2...2).contains(alter), 12 * (octave + 1) + pc + alter == pitch {
            return (step, alter, octave)
        }
        let (defStep, defAlter) = pcToDefaultSpelling[floorMod(pitch, 12)]
        return (defStep, defAlter, (pitch - floorMod(pitch, 12)) / 12 - 1)
    }

    /// `_key_sig_alters`: key-signature alteration per diatonic step.
    static func keySignatureAlters(_ fifths: Int) -> [String: Int] {
        var alters = ["C": 0, "D": 0, "E": 0, "F": 0, "G": 0, "A": 0, "B": 0]
        let f = max(-7, min(7, fifths))
        if f > 0 {
            for s in sharpOrder.prefix(f) { alters[s] = 1 }
        } else if f < 0 {
            for s in flatOrder.prefix(-f) { alters[s] = -1 }
        }
        return alters
    }

    // MARK: - Measure layout and chord records

    /// `_MeasureNoteSeg`; `voice` is the note's voice lane (`_resolve_same_onset_voice_lanes`, then
    /// overflow lanes from `chordRecords`).
    final class Segment {
        var measure: Int
        var onsetDiv: Int
        var globalOnsetDiv: Int
        var durDiv: Int
        let pitch: Int
        var step: String
        var alter: Int
        var octave: Int
        let staff: Int
        var voice: Int
        let tieGroupID: Int
        var tieStart = false
        var tieStop = false
        var accidental: String?
        var staccato = false
        /// "up" / "down" on the first segment of a rolled-chord note (`<arpeggiate/>`).
        var arpeggiateDir: String?
        var arpeggiateGroupID: Int?

        init(measure: Int, onsetDiv: Int, globalOnsetDiv: Int, durDiv: Int, note: QuantizedNote, voice: Int,
             spelling: (step: String, alter: Int, octave: Int), tieGroupID: Int) {
            self.measure = measure
            self.onsetDiv = onsetDiv
            self.globalOnsetDiv = globalOnsetDiv
            self.durDiv = durDiv
            pitch = note.pitch
            step = spelling.step
            alter = spelling.alter
            octave = spelling.octave
            staff = note.staff
            self.voice = voice
            self.tieGroupID = tieGroupID
        }

        private init(copying s: Segment) {
            measure = s.measure
            onsetDiv = s.onsetDiv
            globalOnsetDiv = s.globalOnsetDiv
            durDiv = s.durDiv
            pitch = s.pitch
            step = s.step
            alter = s.alter
            octave = s.octave
            staff = s.staff
            voice = s.voice
            tieGroupID = s.tieGroupID
            tieStart = s.tieStart
            tieStop = s.tieStop
            accidental = s.accidental
            staccato = s.staccato
            arpeggiateDir = s.arpeggiateDir
            arpeggiateGroupID = s.arpeggiateGroupID
        }

        /// `_clone_seg`.
        func clone(onsetDiv: Int? = nil, globalOnsetDiv: Int? = nil, durDiv: Int? = nil, voice: Int? = nil,
                   tieStart: Bool? = nil, tieStop: Bool? = nil, staccato: Bool? = nil) -> Segment {
            let c = Segment(copying: self)
            if let onsetDiv { c.onsetDiv = onsetDiv }
            if let globalOnsetDiv { c.globalOnsetDiv = globalOnsetDiv }
            if let durDiv { c.durDiv = durDiv }
            if let voice { c.voice = voice }
            if let tieStart { c.tieStart = tieStart }
            if let tieStop { c.tieStop = tieStop }
            if let staccato { c.staccato = staccato }
            return c
        }
    }

    /// `_MeasureGraceNote`.
    final class GraceNote {
        let onsetSec: Double
        let pitch: Int
        var step: String
        var alter: Int
        var octave: Int
        var voice: Int
        let orderIndex: Int
        var accidental: String?

        init(note: QuantizedNote, voice: Int, spelling: (step: String, alter: Int, octave: Int), orderIndex: Int) {
            onsetSec = note.onsetSec
            pitch = note.pitch
            step = spelling.step
            alter = spelling.alter
            octave = spelling.octave
            self.voice = voice
            self.orderIndex = orderIndex
        }
    }

    struct ChordRecord {
        var onset: Int
        var duration: Int
        var notes: [Segment]
    }

    /// `_MeasureLayout`: measure m spans divisions `[starts[m], ends[m])`; measure 0 is a pickup, which
    /// starts at its first note (`pickupPhaseDiv`, 0 when untrimmed).
    struct MeasureLayout: Equatable {
        var firstMeasure: Int
        var lastMeasure: Int
        var starts: [Int: Int]
        var ends: [Int: Int]
        var timeSignatures: [Int: TimeSignature]
        var totalDivs: Int
        var beatDivs: [Int: Int] = [:]
        var tempoQPB: [Int: Double] = [:]
        var gridQPB: [Int: Double] = [:]
        var pickupPhaseDiv = 0

        func bounds(_ m: Int) -> (Int, Int) { (starts[m]!, ends[m]!) }
        func length(_ m: Int) -> Int { ends[m]! - starts[m]! }

        /// `beat_divs_for`.
        func beatDivs(for m: Int) -> Int {
            if let b = beatDivs[m] { return max(1, b) }
            return max(1, MusicXMLWriter.divs(timeSignatures[m]!.quartersPerBeat))
        }

        /// `tempo_qpb_for`: the quarters per beat of the metronome mark.
        func tempoQPB(for m: Int) -> Double {
            if let q = tempoQPB[m] { return pyMax(0.0625, q) }
            return pyMax(0.0625, timeSignatures[m]!.quartersPerBeat)
        }

        /// `grid_qpb_for`: the quarters per beat the grid's beats tick at.
        func gridQPB(for m: Int) -> Double {
            if let q = gridQPB[m] { return pyMax(0.0625, q) }
            return tempoQPB(for: m)
        }

        /// `phase_offset_for`.
        func phaseOffset(for m: Int) -> Int { m == 0 ? pickupPhaseDiv : 0 }

        /// How far measure `m` is drawn from where its notes are in the result, in quarter notes:
        /// the document lays measures end to end from 0 (a pickup trimmed to its first note, a
        /// silent one dropped), while `starts` keeps the result's positions. Add it to a position in
        /// the document to get the result's `onsetQuarter`; nil for a measure the layout lacks.
        func resultOffsetQuarters(measure m: Int) -> Double? {
            guard m >= firstMeasure, m <= lastMeasure, let start = starts[m] else { return nil }
            var drawnStart = 0
            for k in firstMeasure..<m {
                guard let s = starts[k], let e = ends[k] else { return nil }
                drawnStart += e - s
            }
            return Double(start - drawnStart) / Double(MusicXMLWriter.divisionsPerQuarter)
        }

        /// `div_to_measure_rel`.
        func measureAndOffset(_ d: Int) -> (measure: Int, offset: Int) {
            let dc = max(starts[firstMeasure]!, min(totalDivs, d))
            if dc == totalDivs { return (lastMeasure, length(lastMeasure)) }
            var lo = firstMeasure, hi = lastMeasure
            while lo < hi {
                let mid = MusicXMLWriter.floorDiv(lo + hi, 2)
                if dc < ends[mid]! { hi = mid } else { lo = mid + 1 }
            }
            return (lo, max(0, min(length(lo), dc - starts[lo]!)))
        }
    }

    /// A (measure, staff, voice lane) key.
    struct MSV: Hashable, Comparable {
        var measure: Int, staff: Int, voice: Int
        static func < (a: MSV, b: MSV) -> Bool { (a.measure, a.staff, a.voice) < (b.measure, b.staff, b.voice) }
    }
    private struct TieKey: Hashable { var group: Int, pitch: Int, staff: Int, voice: Int }
    /// Grace notes of one (measure, staff, voice) by onset in the measure.
    typealias GraceOnsets = [Int: [GraceNote]]

    /// `_time_sig_for_bar`.
    static func timeSignature(forBar bar: Int, segments: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)],
                                      fallback: TimeSignature) -> TimeSignature {
        if segments.isEmpty { return fallback }
        for s in segments where s.startBar <= bar && bar < s.endBar { return s.timeSignature }
        return segments[segments.count - 1].timeSignature
    }

    /// `_sync_time_sig_for_measure_length`: the written time signature of a bar of `mLen` divisions
    /// whose nominal metre has another length (a local `<time>` for an irregular bar).
    static func syncTimeSignature(_ mLen: Int, nominal ts: TimeSignature) -> TimeSignature {
        let nomLen = max(1, divs(ts.quartersPerBar))
        if mLen == nomLen || mLen <= 0 { return ts }
        if ts.isCompound || ts.denominator == 8 || ts.denominator == 16 {
            if ts.denominator == 8 {
                if mLen % 36 == 0 && mLen >= 36 { return TimeSignature(3 * (mLen / 36), 8) }
                if mLen % 12 == 0 && mLen >= 12 { return TimeSignature(mLen / 12, 8) }
            } else if ts.denominator == 16 && mLen % 6 == 0 && mLen >= 6 {
                return TimeSignature(mLen / 6, 16)
            }
        }
        if ts.denominator == 2 && mLen % 48 == 0 && mLen >= 48 { return TimeSignature(mLen / 48, 2) }
        if mLen % 24 == 0 && mLen >= 24 { return TimeSignature(mLen / 24, 4) }
        if mLen % 12 == 0 && mLen >= 12 { return TimeSignature(mLen / 12, 8) }
        if mLen % 6 == 0 && mLen >= 6 { return TimeSignature(mLen / 6, 16) }
        if mLen % 3 == 0 && mLen >= 3 { return TimeSignature(mLen / 3, 32) }
        return ts
    }

    /// The bar lengths `_build_measure_layout` reads from a legacy grid's downbeats in the display pulse:
    /// measure m (from 1) spans downbeat m - 1 to downbeat m, `db_beats * qpb` quarters with the
    /// quarters per beat of bar m - 1. Nil with fewer than two downbeats.
    static func downbeatBarLengths(_ grid: BeatGrid, qpbSegments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)])
        -> [Int: Int]? {
        let n = grid.beatsSec.count
        let downbeats = Array(Set(grid.downbeatIndices.filter { $0 >= 0 && $0 < n })).sorted()
        guard downbeats.count >= 2 else { return nil }
        let segments = grid.measureTimeSignatures
        var lengths: [Int: Int] = [:]
        for m in 1..<downbeats.count {
            let ts = timeSignature(forBar: m - 1, segments: segments, fallback: grid.timeSignature)
            let qpb = quartersPerBeat(forBar: m - 1, defaultQPB: ts.quartersPerBeat, segments: qpbSegments)
            lengths[m] = max(1, divs(Double(downbeats[m] - downbeats[m - 1]) * qpb))
        }
        return lengths
    }

    /// A (metre, pulse) regime of `_build_measure_layout`'s display-pulse check: numerator, denominator,
    /// quarters per beat rounded to 4 places.
    private struct Regime: Hashable { var numerator: Int, denominator: Int, qpb: Double }
    /// A regime and the beats between the bar's downbeats.
    private struct BarSignature: Equatable { var regime: Regime, downbeatBeats: Int }

    /// `_build_measure_layout` for the result `score_piece_m2` returns (`metadata["metre_segments"]` is
    /// `grid.measureTimeSignatures`, `metadata["metre_qpb_segments"]` is `metreQPBSegments`,
    /// `metadata["pickup_quarters"]` is `pickupQuarters`, no `bar_start_quarters`, the beat grid a legacy
    /// `BeatGrid`): a pickup (trimmed to its first note, dropped when silent), then bars between the grid's
    /// downbeats (in the display pulse or the nominal one, whichever places the notes in their measures),
    /// then nominal bars to the end of the last note. Irregular bars get a matching time signature.
    static func buildLayout(_ result: ScoreResult) -> MeasureLayout {
        let grid = result.grid
        let segments = grid.measureTimeSignatures
        let fallback = grid.timeSignature
        let qpbSegments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)] =
            result.metreQPBSegments.map { ($0.startBar, $0.endBar, pyMax(0.0625, $0.quartersPerBeat)) }
        let ts0 = timeSignature(forBar: 0, segments: segments, fallback: fallback)
        let qpb0 = quartersPerBeat(forBar: 0, defaultQPB: ts0.quartersPerBeat, segments: qpbSegments)
        let pickupBeats = grid.pickupBeats

        var maxEnd = 0
        for nt in result.notes {
            let on = max(0, divs(nt.onsetQuarter))
            // A grace note takes no time; +1 makes the bar it lands on at a downbeat exist.
            maxEnd = max(maxEnd, nt.isGrace ? on + 1 : on + max(1, divs(nt.durationQuarter)))
        }

        // `_resolve_pickup_bounds` (`pickup_quarters` is always given): a pickup with notes or a pedal
        // starts at its first note; a silent one is skipped.
        let puDivs = divs(result.pickupQuarters)
        let puOnsets = puDivs > 0 ? result.notes.map { max(0, divs($0.onsetQuarter)) }.filter { $0 < puDivs } : []
        let hasPuPedal = puDivs > 0 && result.pedalLines.contains { divs($0.offsetQuarter) > 0 && divs($0.onsetQuarter) < puDivs }
        let hasPickup = puDivs > 0 && (!puOnsets.isEmpty || hasPuPedal)
        let effPickup = hasPickup ? puDivs : 0
        let silentPickupSkip = puDivs > 0 && !hasPickup ? puDivs : 0
        var pickupTrim = 0
        if effPickup > 0, let minOn = puOnsets.min(), 0 < minOn && minOn < effPickup { pickupTrim = minOn }

        let nBeats = grid.beatsSec.count
        let downbeats = Array(Set(grid.downbeatIndices.filter { $0 >= 0 && $0 < nBeats })).sorted()

        func build(_ lengths: [Int: Int]?, nomByBar: [Int: Bool]? = nil, nomByRegime: [Regime: Bool]? = nil) -> MeasureLayout {
            func barUsesNominal(_ bar: Int, _ ts: TimeSignature, _ qpb: Double) -> Bool {
                if let v = nomByBar?[bar] { return v }
                if let v = nomByRegime?[Regime(numerator: ts.numerator, denominator: ts.denominator, qpb: pyRound4(qpb))] { return v }
                return false
            }
            var starts: [Int: Int] = [:], ends: [Int: Int] = [:], sigs: [Int: TimeSignature] = [:]
            var beatDivsMap: [Int: Int] = [:], tempoQPBMap: [Int: Double] = [:], gridQPBMap: [Int: Double] = [:]

            let rawPickup = effPickup > 0 ? effPickup : silentPickupSkip
            var pickupUsesNominal: Bool?
            var pickupGridQ = barUsesNominal(1, ts0, qpb0) ? ts0.quartersPerBeat : qpb0
            if pickupBeats > 0 && rawPickup > 0 && abs(qpb0 - ts0.quartersPerBeat) > 1e-4 {
                let errNominal = abs(rawPickup - divs(Double(pickupBeats) * ts0.quartersPerBeat))
                let errQPB = abs(rawPickup - divs(Double(pickupBeats) * qpb0))
                if errNominal < errQPB {
                    pickupGridQ = ts0.quartersPerBeat
                    pickupUsesNominal = true
                } else if errQPB < errNominal {
                    pickupGridQ = qpb0
                    pickupUsesNominal = false
                }
            }
            gridQPBMap[0] = pickupGridQ

            var cur = silentPickupSkip
            let firstMeasure: Int
            if effPickup > 0 {
                starts[0] = pickupTrim
                ends[0] = effPickup
                sigs[0] = ts0
                beatDivsMap[0] = max(1, divs(qpb0))
                tempoQPBMap[0] = qpb0
                cur = effPickup
                firstMeasure = 0
            } else {
                firstMeasure = 1
            }
            var m = 1
            while true {
                let nomTS = timeSignature(forBar: m - 1, segments: segments, fallback: fallback)
                let nomLen = max(1, divs(nomTS.quartersPerBar))
                let mLen = lengths?[m] ?? nomLen
                let effTS = syncTimeSignature(mLen, nominal: nomTS)
                starts[m] = cur
                ends[m] = cur + mLen
                sigs[m] = effTS
                let nomQPB = quartersPerBeat(forBar: m - 1, defaultQPB: nomTS.quartersPerBeat, segments: qpbSegments)
                tempoQPBMap[m] = nomQPB
                var gridQ = barUsesNominal(m, nomTS, nomQPB) ? nomTS.quartersPerBeat : nomQPB
                if downbeats.count < 2, let nominal = pickupUsesNominal,
                   nomTS.numerator == ts0.numerator && nomTS.denominator == ts0.denominator {
                    gridQ = nominal ? nomTS.quartersPerBeat : nomQPB
                }
                if let lengths, lengths[m] != nil, m < downbeats.count, abs(nomQPB - nomTS.quartersPerBeat) > 1e-4,
                   pyRoundInt(nomTS.quartersPerBar / pyMax(0.0625, nomQPB)) != nomTS.beatsPerBar {
                    let dbBeats = downbeats[m] - downbeats[m - 1]
                    if dbBeats > 0 {
                        let errNominal = abs(mLen - divs(Double(dbBeats) * nomTS.quartersPerBeat))
                        let errQPB = abs(mLen - divs(Double(dbBeats) * nomQPB))
                        if errNominal < errQPB {
                            gridQ = nomTS.quartersPerBeat
                        } else if errQPB < errNominal {
                            gridQ = nomQPB
                        }
                    }
                }
                gridQPBMap[m] = gridQ
                let qpbM: Double
                if effTS.numerator != nomTS.numerator || effTS.denominator != nomTS.denominator {
                    let compoundOrShort = nomTS.isCompound || nomTS.denominator == 8 || nomTS.denominator == 16
                    if compoundOrShort && effTS.denominator == 8 && mLen % 36 == 0 {
                        qpbM = 1.5
                    } else if compoundOrShort && effTS.denominator == 16 && mLen % 18 == 0 {
                        qpbM = 0.75
                    } else {
                        qpbM = effTS.quartersPerBeat
                    }
                } else {
                    qpbM = nomQPB
                }
                beatDivsMap[m] = max(1, divs(qpbM))
                cur += mLen
                if cur >= maxEnd { break }
                m += 1
            }
            // v0.4.2: OSMD 3.0.0 never draws a local <time> on bar 1 right after an implicit pickup with its
            // own <time>, so bars 0 and 1 share one time signature.
            if firstMeasure == 0, let t1 = sigs[1], let t0 = sigs[0], (t1.numerator, t1.denominator) != (t0.numerator, t0.denominator) {
                let t2 = sigs[2].map { ($0.numerator, $0.denominator) } ?? (t0.numerator, t0.denominator)
                let ts0NomLen = max(1, divs(t0.quartersPerBar))
                if t2 == (t0.numerator, t0.denominator) && ends[1]! - starts[1]! < ts0NomLen {
                    sigs[1] = t0
                    beatDivsMap[1] = max(1, divs(tempoQPBMap[1]!))
                } else {
                    sigs[0] = t1
                }
            }
            return MeasureLayout(firstMeasure: firstMeasure, lastMeasure: m, starts: starts, ends: ends, timeSignatures: sigs,
                                 totalDivs: cur, beatDivs: beatDivsMap, tempoQPB: tempoQPBMap, gridQPB: gridQPBMap,
                                 pickupPhaseDiv: pickupTrim)
        }

        // Per bar between downbeats: its length in the display pulse (metre QPB) and in the nominal pulse
        // of its time signature. Where they differ, choose per run of like bars the pulse that places the
        // notes in their measures.
        var candQPB: [Int: Int] = [:], candNominal: [Int: Int] = [:]
        var nomByBar: [Int: Bool] = [:], nomByRegime: [Regime: Bool] = [:]
        if downbeats.count >= 2 {
            var barSignature: [Int: BarSignature] = [:]
            var barNominalLen: [Int: Int] = [:]
            var hasOverride = false
            for mIdx in 1..<downbeats.count {
                let bar0 = mIdx - 1
                let dbBeats = downbeats[mIdx] - downbeats[mIdx - 1]
                if dbBeats <= 0 { continue }
                let ts = timeSignature(forBar: bar0, segments: segments, fallback: fallback)
                let qpb = quartersPerBeat(forBar: bar0, defaultQPB: ts.quartersPerBeat, segments: qpbSegments)
                barSignature[mIdx] = BarSignature(regime: Regime(numerator: ts.numerator, denominator: ts.denominator,
                                                                 qpb: pyRound4(qpb)), downbeatBeats: dbBeats)
                barNominalLen[mIdx] = divs(ts.quartersPerBar)
                candQPB[mIdx] = max(1, divs(Double(dbBeats) * qpb))
                if abs(qpb - ts.quartersPerBeat) > 1e-4 && pyRoundInt(ts.quartersPerBar / pyMax(0.0625, qpb)) != ts.beatsPerBar {
                    candNominal[mIdx] = max(1, divs(Double(dbBeats) * ts.quartersPerBeat))
                    hasOverride = true
                } else {
                    candNominal[mIdx] = candQPB[mIdx]
                }
            }

            if !candQPB.isEmpty && hasOverride {
                var runs: [(signature: BarSignature, bars: [Int])] = []
                var curSig: BarSignature?
                var curBars: [Int] = []
                for mIdx in candQPB.keys.sorted() {
                    if candNominal[mIdx] == candQPB[mIdx] {
                        if !curBars.isEmpty, let s = curSig {
                            runs.append((s, curBars))
                            curSig = nil
                            curBars = []
                        }
                        continue
                    }
                    let sig = barSignature[mIdx]!
                    if curSig == sig {
                        curBars.append(mIdx)
                    } else {
                        if !curBars.isEmpty, let s = curSig { runs.append((s, curBars)) }
                        curSig = sig
                        curBars = [mIdx]
                    }
                }
                if !curBars.isEmpty, let s = curSig { runs.append((s, curBars)) }

                // No explicit bar starts, so every run is free.
                var best = [Bool](repeating: false, count: runs.count)
                if !runs.isEmpty {
                    var noteSpans: [(on: Int, end: Int, measure: Int)] = []
                    for nt in result.notes where nt.measure >= 0 {
                        let on = max(0, divs(nt.onsetQuarter))
                        noteSpans.append((on, on + max(1, divs(nt.durationQuarter)), nt.measure))
                    }
                    let hasOpenFinalBar = downbeats.count >= 2 && downbeats[downbeats.count - 1] < nBeats - 1
                    let maxDeclaredMeasure = candQPB.keys.max()! + (hasOpenFinalBar ? 1 : 0)

                    func score(_ choices: [Bool]) -> (Int, Int, Int, Int) {
                        var barMap: [Int: Bool] = [:], regimeMap: [Regime: Bool] = [:]
                        for (r, run) in runs.enumerated() {
                            regimeMap[run.signature.regime] = choices[r]
                            for b in run.bars { barMap[b] = choices[r] }
                        }
                        var lengths: [Int: Int] = [:]
                        for (mI, q) in candQPB { lengths[mI] = barMap[mI] ?? false ? candNominal[mI]! : q }
                        let barHits = lengths.filter { abs($0.value - barNominalLen[$0.key]!) <= 1 }.count
                        let lay = build(lengths, nomByBar: barMap, nomByRegime: regimeMap)
                        let validBounds = barHits > 0 || (maxEnd > 0 && maxEnd == lengths.values.reduce(0, +))
                        let noOverflow = lay.lastMeasure <= maxDeclaredMeasure && validBounds ? 1 : 0
                        var fullHits = 0, noteHits = 0
                        for span in noteSpans where lay.measureAndOffset(span.on).measure == span.measure {
                            noteHits += 1
                            if span.measure >= 1 && span.end <= lay.ends[span.measure]! { fullHits += 1 }
                        }
                        return (noteHits, noOverflow, barHits, fullHits)
                    }

                    if runs.count <= 6 {
                        var bestScore: (Int, Int, Int, Int)?
                        for mask in 0..<(1 << runs.count) {
                            let trial = (0..<runs.count).map { (mask >> $0) & 1 == 1 }
                            let sc = score(trial)
                            if bestScore == nil || sc > bestScore! {
                                bestScore = sc
                                best = trial
                            }
                        }
                    } else {
                        for (r, run) in runs.enumerated() {
                            let nomHits = run.bars.filter { abs(candNominal[$0]! - barNominalLen[$0]!) <= 1 }.count
                            let qpbHits = run.bars.filter { abs(candQPB[$0]! - barNominalLen[$0]!) <= 1 }.count
                            best[r] = nomHits > qpbHits
                        }
                        var bestScore = score(best)
                        for _ in 0..<2 {
                            var improved = false
                            for r in 0..<runs.count {
                                var trial = best
                                trial[r].toggle()
                                let sc = score(trial)
                                if sc > bestScore || (sc == bestScore && !trial[r] && best[r]) {
                                    bestScore = sc
                                    best = trial
                                    improved = true
                                }
                            }
                            if !improved { break }
                        }
                    }
                }
                for (r, run) in runs.enumerated() {
                    nomByRegime[run.signature.regime] = best[r]
                    for b in run.bars { nomByBar[b] = best[r] }
                }
            }
        }

        // Bars between the grid's downbeats ("Priority 3").
        if downbeats.count >= 2 && !candQPB.isEmpty {
            var lengths: [Int: Int] = [:]
            for (mI, q) in candQPB { lengths[mI] = nomByBar[mI] ?? false ? candNominal[mI]! : q }
            let explicit = build(lengths, nomByBar: nomByBar, nomByRegime: nomByRegime)
            let nominal = build(nil, nomByBar: nomByBar, nomByRegime: nomByRegime)
            if explicit == nominal { return explicit }
            let mixedMetre = Set(segments.map { [$0.timeSignature.numerator, $0.timeSignature.denominator] }).count > 1
            if !mixedMetre { return explicit }

            // Mixed metre: keep the downbeats unless the notes' measures agree better with nominal bars.
            var explicitMatches = 0, nominalMatches = 0
            for nt in result.notes where nt.measure >= 0 {
                let on = max(0, divs(nt.onsetQuarter))
                if explicit.measureAndOffset(on).measure == nt.measure { explicitMatches += 1 }
                if nominal.measureAndOffset(on).measure == nt.measure { nominalMatches += 1 }
            }
            if nominalMatches > explicitMatches { return nominal }
            if explicitMatches > nominalMatches { return explicit }
            let steps = Set((1..<downbeats.count).map { downbeats[$0] - downbeats[$0 - 1] })
            let segmentBeats = Set(segments.map(\.timeSignature.beatsPerBar))
            if steps == [fallback.beatsPerBar] && segmentBeats.count > 1 { return nominal }
            return explicit
        }
        return build(nil)
    }

    /// `_resolve_same_onset_voice_lanes`: each note's voice lane. Notes of one (staff, voice, onset)
    /// with unequal durations split into free lanes of the staff (1...4, then 5, 6, ...); notes of
    /// equal duration stay together as a chord.
    static func voiceLanes(_ notes: [QuantizedNote]) -> [Int] {
        struct SV: Hashable { var staff: Int, voice: Int }
        struct Bucket: Hashable, Comparable {
            var staff: Int, voice: Int, onset: Int
            static func < (a: Bucket, b: Bucket) -> Bool { (a.staff, a.voice, a.onset) < (b.staff, b.voice, b.onset) }
        }
        var lanes = notes.map { max(1, $0.voice) }
        if notes.count < 2 { return lanes }
        let onsets = notes.map { max(0, divs($0.onsetQuarter)) }
        let durations = notes.map { max(1, divs($0.durationQuarter)) }

        var buckets: [Bucket: [Int]] = [:]
        var voiceOnsets: [SV: Set<Int>] = [:]
        for (i, nt) in notes.enumerated() where !nt.isGrace {
            buckets[Bucket(staff: nt.staff, voice: lanes[i], onset: onsets[i]), default: []].append(i)
            voiceOnsets[SV(staff: nt.staff, voice: lanes[i]), default: []].insert(onsets[i])
        }
        let conflicts = buckets.filter { Set($0.value.map { durations[$0] }).count > 1 }.keys.sorted()
        if conflicts.isEmpty { return lanes }

        let sortedOnsets = voiceOnsets.mapValues { $0.sorted() }
        // (staff, lane) -> note index -> [start, end)
        var occupied: [SV: [Int: (Int, Int)]] = [:]
        for (i, nt) in notes.enumerated() where !nt.isGrace {
            occupied[SV(staff: nt.staff, voice: lanes[i]), default: [:]][i] = (onsets[i], onsets[i] + durations[i])
        }
        func laneFree(_ staff: Int, _ lane: Int, _ s: Int, _ e: Int) -> Bool {
            !(occupied[SV(staff: staff, voice: lane)] ?? [:]).values.contains { $0.0 < e && $0.1 > s }
        }

        for key in conflicts {
            var groups: [Int: [Int]] = [:]
            for i in buckets[key]! { groups[durations[i], default: []].append(i) }
            if groups.count <= 1 { continue }
            let nextOnset = sortedOnsets[SV(staff: key.staff, voice: key.voice)]?.first { $0 > key.onset } ?? 1_000_000_000_000
            let fitting = groups.keys.filter { key.onset + $0 <= nextOnset }
            let keep = fitting.max() ?? groups.keys.min()!
            for d in groups.keys.sorted(by: >) where d != keep {
                let end = key.onset + d
                var lane = [1, 2, 3, 4].first { $0 != key.voice && laneFree(key.staff, $0, key.onset, end) }
                if lane == nil {
                    var v = 5
                    while !laneFree(key.staff, v, key.onset, end) { v += 1 }
                    lane = v
                }
                for i in groups[d]! {
                    occupied[SV(staff: key.staff, voice: key.voice)]?[i] = nil
                    lanes[i] = lane!
                    occupied[SV(staff: key.staff, voice: lane!), default: [:]][i] = (key.onset, end)
                }
            }
        }
        return lanes
    }

    /// `_extract_grace_notes`: grace notes by (measure, staff, voice), then onset in the measure.
    static func graceNotes(_ result: ScoreResult, layout: MeasureLayout) -> [MSV: GraceOnsets] {
        var out: [MSV: GraceOnsets] = [:]
        for (order, nt) in result.notes.enumerated() where nt.isGrace {
            let spelling = resolveSpelling(pitch: nt.pitch, step: nt.step, alter: nt.alter, octave: nt.octave)
            let (m, rel) = layout.measureAndOffset(max(0, divs(nt.onsetQuarter)))
            let voice = max(1, nt.voice)
            out[MSV(measure: m, staff: nt.staff, voice: voice), default: [:]][rel, default: []]
                .append(GraceNote(note: nt, voice: voice, spelling: spelling, orderIndex: order))
        }
        return out
    }

    /// `_split_notes_into_measures`: non-grace notes as measure-aligned, metre-aware segments on their voice lanes.
    static func splitNotes(_ result: ScoreResult, layout: MeasureLayout, arpeggiateByIndex: [Int: String]? = nil,
                           arpeggiateGroupByIndex: [Int: Int]? = nil) -> [Int: [Segment]] {
        var byMeasure: [Int: [Segment]] = [:]
        if result.notes.isEmpty { return byMeasure }
        let lanes = voiceLanes(result.notes)
        for (groupID, nt) in result.notes.enumerated() where !nt.isGrace {
            let spelling = resolveSpelling(pitch: nt.pitch, step: nt.step, alter: nt.alter, octave: nt.octave)
            let on = max(0, divs(nt.onsetQuarter))
            let end = on + max(1, divs(nt.durationQuarter))
            let arpDir = arpeggiateByIndex?[groupID]
            let arpGID = arpeggiateGroupByIndex?[groupID]
            var firstSegment = true
            var curD = on
            while curD < end {
                let (m, _) = layout.measureAndOffset(curD)
                let (mStart, mEnd) = layout.bounds(m)
                if curD < mStart { curD = mStart }
                let segEnd = min(end, mEnd)
                if segEnd <= curD { break }
                let parts = decomposeSpanForMetre(curD - mStart, segEnd - mStart, ts: layout.timeSignatures[m]!,
                                                  beatDivs: layout.beatDivs(for: m), mLen: mEnd - mStart, isPickup: m == 0,
                                                  phaseOffset: layout.phaseOffset(for: m))
                for (pOn, pDur) in parts {
                    let seg = Segment(measure: m, onsetDiv: pOn, globalOnsetDiv: mStart + pOn, durDiv: pDur,
                                      note: nt, voice: lanes[groupID], spelling: spelling, tieGroupID: groupID)
                    if firstSegment {
                        seg.arpeggiateDir = arpDir
                        seg.arpeggiateGroupID = arpGID
                    }
                    byMeasure[m, default: []].append(seg)
                    firstSegment = false
                }
                curD = segEnd
            }
        }
        return byMeasure
    }

    /// `_lane_interval_free`.
    private static func laneIntervalFree(_ intervals: [(Int, Int)], _ start: Int, _ end: Int) -> Bool {
        !intervals.contains { $0.0 < end && $0.1 > start }
    }

    /// `_build_reconciled_chord_records`: non-overlapping chord records per (measure, staff, voice lane), with
    /// ties only between contiguous segments of one note. Colliding attacks move to free (overflow) lanes of
    /// the staff; a re-attack supersedes a tied tail of the same pitch; clamped durations are re-decomposed
    /// for the metre.
    static func chordRecords(_ segsByMeasure: [Int: [Segment]], layout: MeasureLayout) -> [MSV: [ChordRecord]] {
        struct GP: Hashable { var group: Int, pitch: Int }
        struct GPS: Hashable { var group: Int, pitch: Int, staff: Int }
        struct Slot: Hashable { var lane: Int, onset: Int, duration: Int }
        struct ChainKey: Hashable { var group: Int, pitch: Int, voice: Int }
        func gp(_ s: Segment) -> GP { GP(group: s.tieGroupID, pitch: s.pitch) }

        var records: [MSV: [ChordRecord]] = [:]
        var emittedByGroup: [TieKey: [Segment]] = [:]

        var firstOnsetByGroup: [Int: Int] = [:]
        var maxEndByGroup: [Int: Int] = [:]
        var originalSpans: [MSV: [(Int, Int, Int)]] = [:]
        var reservedSpans: [MSV: [(Int, Int, Int)]] = [:]
        for (mk, segs) in segsByMeasure {
            for seg in segs {
                let gid = seg.tieGroupID
                if let prev = firstOnsetByGroup[gid] {
                    if seg.globalOnsetDiv < prev { firstOnsetByGroup[gid] = seg.globalOnsetDiv }
                } else {
                    firstOnsetByGroup[gid] = seg.globalOnsetDiv
                }
                let gEnd = seg.globalOnsetDiv + seg.durDiv
                if gEnd > maxEndByGroup[gid] ?? 0 { maxEndByGroup[gid] = gEnd }
                originalSpans[MSV(measure: mk, staff: seg.staff, voice: max(1, seg.voice)), default: []]
                    .append((seg.onsetDiv, seg.onsetDiv + seg.durDiv, gid))
            }
        }

        func futureLaneFree(_ staff: Int, _ lane: Int, from m: Int, until gEnd: Int, excluding: Set<Int>) -> Bool {
            var mk = m + 1
            while mk <= layout.lastMeasure {
                let (s, e) = layout.bounds(mk)
                if s >= gEnd { break }
                let relEnd = min(e - s, gEnd - s)
                if relEnd > 0 {
                    let key = MSV(measure: mk, staff: staff, voice: lane)
                    for (os, oe, gid) in originalSpans[key] ?? [] where !excluding.contains(gid) && os < relEnd && oe > 0 { return false }
                    for (os, oe, gid) in reservedSpans[key] ?? [] where !excluding.contains(gid) && os < relEnd && oe > 0 { return false }
                }
                mk += 1
            }
            return true
        }
        func reserveFutureLane(_ staff: Int, _ lane: Int, from m: Int, until gEnd: Int, group: Int) {
            var mk = m + 1
            while mk <= layout.lastMeasure {
                let (s, e) = layout.bounds(mk)
                if s >= gEnd { break }
                let relEnd = min(e - s, gEnd - s)
                if relEnd > 0 { reservedSpans[MSV(measure: mk, staff: staff, voice: lane), default: []].append((0, relEnd, group)) }
                mk += 1
            }
        }
        func isFresh(_ s: Segment) -> Bool { s.globalOnsetDiv == (firstOnsetByGroup[s.tieGroupID] ?? s.globalOnsetDiv) }

        // The lane each (note, pitch, staff) ended the previous bar in, so a tie across the bar line stays in it.
        var lastBarEndVoice: [GPS: Int] = [:]

        for m in layout.firstMeasure...layout.lastMeasure {
            let (mStart, mEnd) = layout.bounds(m)
            let mLen = mEnd - mStart
            if mLen <= 0 { continue }
            let ts = layout.timeSignatures[m]!
            let beatDivs = layout.beatDivs(for: m)
            let phase = layout.phaseOffset(for: m)
            func metreParts(_ start: Int, _ end: Int) -> [(Int, Int)] {
                decomposeSpanForMetre(start, end, ts: ts, beatDivs: beatDivs, mLen: mLen, isPickup: m == 0, phaseOffset: phase)
            }

            var byStaff: [Int: [Segment]] = [:]
            for seg in segsByMeasure[m] ?? [] { byStaff[seg.staff, default: []].append(seg) }
            var newBarEndVoice: [GPS: Int] = [:]

            for staff in byStaff.keys.sorted() {
                let staffSegs = byStaff[staff]!
                let freshInBar = Set(staffSegs.filter(isFresh).map(gp))
                var liveEntryVoice: [GP: Int] = [:]
                for seg in staffSegs {
                    if seg.onsetDiv < 0 {
                        seg.onsetDiv = 0
                        seg.globalOnsetDiv = mStart
                    } else if seg.onsetDiv >= mLen {
                        seg.onsetDiv = max(0, mLen - 1)
                        seg.durDiv = min(seg.durDiv, mLen - seg.onsetDiv)
                        seg.globalOnsetDiv = mStart + seg.onsetDiv
                    }
                    if !isFresh(seg) && seg.onsetDiv == 0,
                       let prev = lastBarEndVoice[GPS(group: seg.tieGroupID, pitch: seg.pitch, staff: staff)] {
                        liveEntryVoice[gp(seg)] = prev
                    }
                }
                var liveSegs: [Segment] = []
                for seg in staffSegs {
                    if !isFresh(seg) && !freshInBar.contains(gp(seg)) {
                        // A continuation severed in the previous bar is dropped.
                        guard let entry = liveEntryVoice[gp(seg)] else { continue }
                        seg.voice = entry
                    }
                    liveSegs.append(seg)
                }
                var byVoice: [Int: [Segment]] = [:]
                for seg in liveSegs { byVoice[max(1, seg.voice), default: []].append(seg) }

                var laneRecords: [Int: [ChordRecord]] = [:]
                var laneIntervals: [Int: [(Int, Int)]] = [:]
                var overflow: [Segment] = []

                // Stage A: each lane's own notes in onset order, without moving onsets.
                for lane in byVoice.keys.sorted() {
                    var byOnset: [Int: [Segment]] = [:]
                    for s in byVoice[lane]! { byOnset[s.onsetDiv, default: []].append(s) }
                    let onsets = byOnset.keys.sorted()
                    var rerouted = Set<GP>()
                    var liveEnd: [GP: Int] = [:]
                    for (g, v) in liveEntryVoice where v == lane && !freshInBar.contains(g) { liveEnd[g] = 0 }
                    var cursor = 0

                    for (idx, onD) in onsets.enumerated() {
                        var raw: [Segment] = []
                        for s in byOnset[onD]! {
                            let g = gp(s)
                            if rerouted.contains(g) {
                                if isFresh(s) || s.onsetDiv > 0 { overflow.append(s) }
                            } else if !isFresh(s) && liveEnd[g] != onD {
                                continue  // clamped or superseded earlier in this bar
                            } else {
                                raw.append(s)
                            }
                        }
                        if raw.isEmpty { continue }

                        if onD < cursor {
                            for s in raw {
                                let g = gp(s)
                                if !isFresh(s) && liveEnd[g] != nil {
                                    liveEnd[g] = nil
                                    continue
                                }
                                rerouted.insert(g)
                                overflow.append(s)
                            }
                            continue
                        }

                        raw = stableSorted(raw) { a, b in
                            (isFresh(a) ? 0 : 1, a.pitch, a.durDiv, a.tieGroupID) < (isFresh(b) ? 0 : 1, b.pitch, b.durDiv, b.tieGroupID)
                        }
                        // One segment per pitch; a fresh attack supersedes a tied tail.
                        var deduped: [Segment] = []
                        var seenByPitch: [Int: Segment] = [:]
                        for seg in raw {
                            if let prev = seenByPitch[seg.pitch] {
                                if isFresh(prev) && !isFresh(seg) {
                                    liveEnd[gp(seg)] = nil
                                    continue
                                }
                                rerouted.insert(gp(seg))
                                overflow.append(seg)
                            } else {
                                seenByPitch[seg.pitch] = seg
                                deduped.append(seg)
                            }
                        }

                        // The next onset with live, non-rerouted segments.
                        var nextOn = mLen
                        for k in (idx + 1)..<onsets.count {
                            let cand = onsets[k]
                            if byOnset[cand]!.contains(where: { !rerouted.contains(gp($0)) && (isFresh($0) || liveEnd[gp($0)] != nil) }) {
                                nextOn = cand
                                break
                            }
                        }
                        let maxAvail = min(mLen - onD, max(1, nextOn - onD))
                        let distinct = Set(deduped.map(\.durDiv)).sorted()
                        var stay: [Segment]
                        if distinct.count > 1 {
                            let contDurs = Set(deduped.filter { !isFresh($0) }.map(\.durDiv)).sorted()
                            let keep: Int
                            if !contDurs.isEmpty {
                                keep = contDurs.filter { $0 <= maxAvail }.max() ?? contDurs.min()!
                            } else {
                                keep = distinct.filter { $0 <= maxAvail }.max() ?? distinct[0]
                            }
                            stay = []
                            for seg in deduped {
                                if seg.durDiv == keep {
                                    stay.append(seg)
                                } else if !isFresh(seg) {
                                    liveEnd[gp(seg)] = nil
                                } else {
                                    rerouted.insert(gp(seg))
                                    overflow.append(seg)
                                }
                            }
                        } else {
                            stay = deduped
                        }

                        if stay.count > 1, let keepEnd = stay.first(where: { !isFresh($0) }).map({ maxEndByGroup[$0.tieGroupID] ?? mEnd }) {
                            var filtered: [Segment] = []
                            for seg in stay {
                                if isFresh(seg) && (maxEndByGroup[seg.tieGroupID] ?? mEnd) != keepEnd {
                                    rerouted.insert(gp(seg))
                                    overflow.append(seg)
                                } else {
                                    filtered.append(seg)
                                }
                            }
                            stay = filtered
                        }
                        if stay.isEmpty { continue }

                        let rawDur = stay[0].durDiv
                        let effDur = max(1, min(rawDur, maxAvail))
                        let parts = effDur == rawDur && divToSymbol[rawDur] != nil ? [(onD, rawDur)] : metreParts(onD, onD + effDur)
                        for (pOn, pDur) in parts {
                            var partSegs: [Segment] = []
                            for c in stay {
                                let cl = c.clone(onsetDiv: pOn, globalOnsetDiv: mStart + pOn, durDiv: pDur, voice: lane,
                                                 tieStart: false, tieStop: false)
                                partSegs.append(cl)
                                emittedByGroup[TieKey(group: cl.tieGroupID, pitch: cl.pitch, staff: staff, voice: lane), default: []].append(cl)
                                if pOn + pDur == mLen { newBarEndVoice[GPS(group: cl.tieGroupID, pitch: cl.pitch, staff: staff)] = lane }
                            }
                            laneRecords[lane, default: []].append(ChordRecord(onset: pOn, duration: pDur, notes: partSegs))
                            laneIntervals[lane, default: []].append((pOn, pOn + pDur))
                        }
                        cursor = onD + effDur
                        for c in stay { liveEnd[gp(c)] = effDur == rawDur ? cursor : nil }
                    }
                }

                // Stage B: overflowing and duplicate-pitch chains into free lanes of the staff.
                if !overflow.isEmpty {
                    var chainOrder: [ChainKey] = []
                    var chainMap: [ChainKey: [Segment]] = [:]
                    for s in overflow {
                        let k = ChainKey(group: s.tieGroupID, pitch: s.pitch, voice: max(1, s.voice))
                        if chainMap[k] == nil { chainOrder.append(k) }
                        chainMap[k, default: []].append(s)
                    }
                    let chains = stableSorted(chainOrder.map { chainMap[$0]! }) { a, b in
                        (a.map(\.onsetDiv).min()!, -a.reduce(0) { $0 + $1.durDiv }, a[0].pitch, a[0].tieGroupID)
                            < (b.map(\.onsetDiv).min()!, -b.reduce(0) { $0 + $1.durDiv }, b[0].pitch, b[0].tieGroupID)
                    }
                    // Exact (onset, duration) slots per lane, which a single segment may join as a chord note.
                    var slots: [Slot: Int] = [:]
                    for (lane, recs) in laneRecords {
                        for (i, r) in recs.enumerated() { slots[Slot(lane: lane, onset: r.onset, duration: r.duration)] = i }
                    }

                    for chain in chains {
                        var norm: [Segment] = []
                        for s in stableSorted(chain, by: { $0.onsetDiv < $1.onsetDiv }) {
                            let sEnd = min(mLen, max(s.onsetDiv + 1, s.onsetDiv + s.durDiv))
                            if s.durDiv == sEnd - s.onsetDiv && divToSymbol[s.durDiv] != nil {
                                norm.append(s)
                            } else {
                                for (pOn, pDur) in metreParts(s.onsetDiv, sEnd) {
                                    norm.append(s.clone(onsetDiv: pOn, globalOnsetDiv: mStart + pOn, durDiv: pDur))
                                }
                            }
                        }
                        if norm.isEmpty { continue }

                        let cOn = norm[0].onsetDiv
                        let cEnd = norm.map { $0.onsetDiv + $0.durDiv }.max()!
                        let origLane = max(1, norm[0].voice)
                        let predLane = lastBarEndVoice[GPS(group: norm[0].tieGroupID, pitch: norm[0].pitch, staff: staff)]
                        var prefs = [1, 2, 3, 4].filter { $0 != origLane } + [origLane]
                        if let p = predLane { prefs = [p] + prefs.filter { $0 != p } }

                        var joined = false
                        if norm.count == 1 {
                            let seg0 = norm[0]
                            let seg0BarEnd = seg0.onsetDiv + seg0.durDiv == mLen
                            let seg0GEnd = maxEndByGroup[seg0.tieGroupID] ?? mEnd
                            let seg0RemAfter = max(0, seg0GEnd - mEnd)
                            var joinLanes = laneRecords.keys.sorted().filter { $0 > 1 }
                            if let p = predLane, joinLanes.contains(p) { joinLanes = [p] + joinLanes.filter { $0 != p } }
                            for lane in joinLanes {
                                guard let idx = slots[Slot(lane: lane, onset: seg0.onsetDiv, duration: seg0.durDiv)] else { continue }
                                let slot = laneRecords[lane]![idx].notes
                                guard slot.allSatisfy({ $0.pitch != seg0.pitch }) else { continue }
                                if seg0BarEnd {
                                    let sameRemainder = slot.allSatisfy { max(0, (maxEndByGroup[$0.tieGroupID] ?? mEnd) - mEnd) == seg0RemAfter }
                                    guard sameRemainder && (seg0RemAfter == 0
                                        || futureLaneFree(staff, lane, from: m, until: seg0GEnd,
                                                          excluding: Set([seg0.tieGroupID] + slot.map(\.tieGroupID)))) else { continue }
                                }
                                let placed = seg0.clone(voice: lane, tieStart: false, tieStop: false)
                                laneRecords[lane]![idx].notes = stableSorted(slot + [placed]) { $0.pitch < $1.pitch }
                                emittedByGroup[TieKey(group: placed.tieGroupID, pitch: placed.pitch, staff: staff, voice: lane), default: []].append(placed)
                                if placed.onsetDiv + placed.durDiv == mLen {
                                    newBarEndVoice[GPS(group: placed.tieGroupID, pitch: placed.pitch, staff: staff)] = lane
                                    if seg0RemAfter > 0 { reserveFutureLane(staff, lane, from: m, until: seg0GEnd, group: placed.tieGroupID) }
                                }
                                joined = true
                                break
                            }
                        }
                        if joined { continue }

                        let tailEnd = maxEndByGroup[norm[0].tieGroupID] ?? mEnd
                        let crossesOut = cEnd == mLen && tailEnd > mEnd
                        let own: Set<Int> = [norm[0].tieGroupID]
                        func laneOK(_ lane: Int) -> Bool {
                            laneIntervalFree(laneIntervals[lane] ?? [], cOn, cEnd)
                                && (!crossesOut || futureLaneFree(staff, lane, from: m, until: tailEnd, excluding: own))
                        }
                        var chosen: Int
                        if let p = prefs.first(where: laneOK) {
                            chosen = p
                        } else {
                            chosen = 5
                            while !laneOK(chosen) { chosen += 1 }
                        }
                        if crossesOut { reserveFutureLane(staff, chosen, from: m, until: tailEnd, group: norm[0].tieGroupID) }

                        for seg in norm {
                            let placed = seg.clone(voice: chosen, tieStart: false, tieStop: false)
                            laneRecords[chosen, default: []].append(ChordRecord(onset: placed.onsetDiv, duration: placed.durDiv, notes: [placed]))
                            slots[Slot(lane: chosen, onset: placed.onsetDiv, duration: placed.durDiv)] = laneRecords[chosen]!.count - 1
                            laneIntervals[chosen, default: []].append((placed.onsetDiv, placed.onsetDiv + placed.durDiv))
                            emittedByGroup[TieKey(group: placed.tieGroupID, pitch: placed.pitch, staff: staff, voice: chosen), default: []].append(placed)
                            if placed.onsetDiv + placed.durDiv == mLen {
                                newBarEndVoice[GPS(group: placed.tieGroupID, pitch: placed.pitch, staff: staff)] = chosen
                            }
                        }
                    }
                }

                for (lane, recs) in laneRecords where !recs.isEmpty {
                    records[MSV(measure: m, staff: staff, voice: lane)] = stableSorted(recs) { $0.onset < $1.onset }
                }
            }
            lastBarEndVoice = newBarEndVoice
        }

        // Ties only between contiguous realised segments; a continuation without its attack, or after a
        // gap, is dropped so it never becomes a re-attack.
        var dropped = Set<ObjectIdentifier>()
        for (_, list) in emittedByGroup where !list.isEmpty {
            let sorted = stableSorted(list) { $0.globalOnsetDiv < $1.globalOnsetDiv }
            if !isFresh(sorted[0]) {
                for s in sorted { dropped.insert(ObjectIdentifier(s)) }
                continue
            }
            if sorted.count < 2 { continue }
            var broken = false
            for i in 0..<(sorted.count - 1) {
                let a = sorted[i], b = sorted[i + 1]
                if !broken && a.globalOnsetDiv + a.durDiv == b.globalOnsetDiv {
                    a.tieStart = true
                    b.tieStop = true
                } else {
                    broken = true
                    dropped.insert(ObjectIdentifier(b))
                }
            }
        }
        if !dropped.isEmpty {
            for (key, recs) in records {
                let cleaned: [ChordRecord] = recs.compactMap { r in
                    let kept = r.notes.filter { !dropped.contains(ObjectIdentifier($0)) }
                    return kept.isEmpty ? nil : ChordRecord(onset: r.onset, duration: r.duration, notes: kept)
                }
                records[key] = cleaned.isEmpty ? nil : cleaned
            }
        }
        return records
    }

    /// `_tidy_micro_rests`: grace notes 1-3 divisions before a chord, beat or bar line
    /// move onto it; a short gap after a note (at most `min(6, max(3, beat / 4))` divisions) is absorbed
    /// into a longer, simpler value, marked staccato when the note sounded under 55% of it.
    static func tidyMicroRests(_ records: inout [MSV: [ChordRecord]], _ graces: inout [MSV: GraceOnsets], layout: MeasureLayout,
                               pedalDivs: [(Int, Int)] = [], blockedCrossBar: Set<Int> = []) {
        // Phase 1: snap grace notes.
        for m in layout.firstMeasure...layout.lastMeasure {
            let mLen = layout.length(m)
            if mLen <= 0 { continue }
            let beatDivs = layout.beatDivs(for: m)
            let phase = layout.phaseOffset(for: m)
            for key in graces.keys.sorted() where key.measure == m && !(graces[key]!.isEmpty) {
                let spans = (records[key] ?? []).map { ($0.onset, $0.onset + $0.duration) }
                for gOn in graces[key]!.keys.sorted() {
                    if spans.contains(where: { $0.0 <= gOn && gOn < $0.1 }) { continue }
                    func move(to target: Int) {
                        let moved = graces[key]!.removeValue(forKey: gOn)!
                        graces[key]![target, default: []] += moved
                    }
                    if let nextOn = spans.map(\.0).filter({ $0 > gOn }).min() {
                        if 0 < nextOn - gOn && nextOn - gOn <= 3 { move(to: nextOn) }
                    } else {
                        let nextKey = MSV(measure: m + 1, staff: key.staff, voice: key.voice)
                        if !blockedCrossBar.contains(m), 0 < mLen - gOn && mLen - gOn <= 2 && m < layout.lastMeasure,
                           let nextRecs = records[nextKey], !nextRecs.isEmpty, nextRecs[0].onset == 0 {
                            let moved = graces[key]!.removeValue(forKey: gOn)!
                            graces[nextKey, default: [:]][0, default: []] += moved
                        } else {
                            let beatNext = min(mLen, (floorDiv(gOn + phase, beatDivs) + 1) * beatDivs - phase)
                            if 0 < beatNext - gOn && beatNext - gOn <= 3 { move(to: beatNext) }
                        }
                    }
                }
            }
        }

        // Phase 2: absorb micro-gaps and short detached tails within each (measure, staff, voice).
        for (key, recs) in records where !recs.isEmpty {
            let m = key.measure
            let mStart = layout.starts[m]!
            let mLen = layout.length(m)
            if mLen <= 0 { continue }
            let ts = layout.timeSignatures[m]!
            let beatDivs = layout.beatDivs(for: m)
            let phase = layout.phaseOffset(for: m)
            let isSecondary = key.voice > 1
            let maxDetachGap = min(6, max(3, beatDivs / 4))
            let graceOnsets = (graces[key] ?? [:]).keys.sorted()
            func restCount(_ start: Int, _ end: Int) -> Int {
                restSpans(from: start, to: end, beatDivs: beatDivs, ts: ts, mLen: mLen, isPickup: m == 0, phaseOffset: phase).count
            }

            // Contiguous tied chains inside this measure and voice.
            var chains: [[ChordRecord]] = []
            for rec in recs {
                if let prev = chains.last?.last, prev.onset + prev.duration == rec.onset, prev.notes.count == rec.notes.count,
                   prev.notes.allSatisfy(\.tieStart), rec.notes.allSatisfy(\.tieStop),
                   Set(prev.notes.map { [$0.tieGroupID, $0.pitch] }) == Set(rec.notes.map { [$0.tieGroupID, $0.pitch] }) {
                    chains[chains.count - 1].append(rec)
                    continue
                }
                chains.append([rec])
            }

            var newRecs: [ChordRecord] = []
            for (c, chain) in chains.enumerated() {
                let cOn = chain[0].onset
                let cEnd = chain[chain.count - 1].onset + chain[chain.count - 1].duration
                let origTotal = cEnd - cOn
                let tieIn = chain[0].notes.contains(where: \.tieStop)
                let tieOut = chain[chain.count - 1].notes.contains(where: \.tieStart)
                if tieOut {
                    newRecs += chain
                    continue
                }
                let nextChainOn = c + 1 < chains.count ? chains[c + 1][0].onset : mLen
                let graceBarrier = graceOnsets.first { cEnd <= $0 && $0 < nextChainOn } ?? mLen
                let nextLimit = min(nextChainOn, graceBarrier, mLen)
                if nextLimit <= cEnd {
                    newRecs += chain
                    continue
                }

                let absEnd = cEnd + phase
                let onBeat = floorMod(absEnd, beatDivs) == 0
                let beatEnd = onBeat ? min(mLen, cEnd + beatDivs) : min(mLen, (floorDiv(absEnd, beatDivs) + 1) * beatDivs - phase)
                var candidates: [Int] = []
                if nextLimit - cEnd <= maxDetachGap
                    && (floorDiv(cEnd - 1 + phase, beatDivs) == floorDiv(nextLimit - 1 + phase, beatDivs) || nextLimit - cEnd <= 3) {
                    candidates.append(nextLimit)
                }
                if !onBeat && beatEnd <= nextLimit && beatEnd - cEnd <= maxDetachGap && !candidates.contains(beatEnd) {
                    candidates.append(beatEnd)
                }
                if !isSecondary && !onBeat && (beatDivs == 24 || beatDivs == 36) {
                    let subNext = (floorDiv(absEnd, 12) + 1) * 12 - phase
                    if subNext < beatEnd && subNext <= nextLimit && subNext - cEnd <= maxDetachGap && !candidates.contains(subNext) {
                        candidates.append(subNext)
                    }
                }

                var chosenParts: [(Int, Int)]?
                var chosenEnd = cEnd
                let oldMinDur = chain.map(\.duration).min()!
                for candEnd in candidates {
                    let gap = candEnd - cEnd
                    if !(1 <= gap && gap <= maxDetachGap) { continue }
                    if isSecondary && candEnd != nextLimit { continue }
                    if candEnd < nextLimit && !isSecondary {
                        let horizon = min(nextLimit, beatEnd)
                        if restCount(candEnd, horizon) >= restCount(cEnd, horizon) { continue }
                    }
                    let newParts = decomposeSpanForMetre(cOn, candEnd, ts: ts, beatDivs: beatDivs, mLen: mLen, isPickup: m == 0,
                                                         phaseOffset: phase)
                    let newMinDur = newParts.map(\.1).min()!
                    let simplifies = newParts.count < chain.count || (newParts.count == chain.count && newMinDur >= oldMinDur)
                    let closesBeat = gap <= 3 && candEnd == min(nextLimit, beatEnd)
                        && floorDiv(cOn + phase, beatDivs) == floorDiv(candEnd - 1 + phase, beatDivs) && newMinDur >= 6
                    if simplifies || closesBeat {
                        chosenParts = newParts
                        chosenEnd = candEnd
                        break
                    }
                }
                guard let parts = chosenParts else {
                    newRecs += chain
                    continue
                }
                // A staccato only for a clearly detached primary-voice note whose shortened gap no
                // pedal covers (v0.4.2).
                let chosenTotal = chosenEnd - cOn
                let gapStart = mStart + cEnd, gapEnd = mStart + chosenEnd
                let gapUnderPedal = pedalDivs.contains { $0.0 <= gapStart && gapEnd <= $0.1 }
                let staccato = !isSecondary && !tieIn && !tieOut && parts.count == 1 && chosenTotal >= 12 && !gapUnderPedal
                    && Double(origTotal) < 0.55 * Double(chosenTotal)
                let template = chain[0].notes
                for (p, (pOn, pDur)) in parts.enumerated() {
                    let partSegs = template.map { s in
                        s.clone(onsetDiv: pOn, globalOnsetDiv: mStart + pOn, durDiv: pDur, tieStart: p < parts.count - 1,
                                tieStop: p == 0 ? s.tieStop : true, staccato: staccato && p == 0)
                    }
                    newRecs.append(ChordRecord(onset: pOn, duration: pDur, notes: partSegs))
                }
            }
            records[key] = newRecs
        }
    }

    /// `_fix_chord_augmented_unisons_in_records`: respell a same-voice augmented unison in a chord (E5 + E#5
    /// as E5 + F5) along the whole tie chain, and in grace chords.
    static func fixChordAugmentedUnisons(_ records: [MSV: [ChordRecord]], keyByMeasure: [Int: (fifths: Int, mode: String)],
                                         graces: [MSV: GraceOnsets]) {
        var chains: [TieKey: [Segment]] = [:]
        for (key, recs) in records {
            for r in recs {
                for seg in r.notes {
                    chains[TieKey(group: seg.tieGroupID, pitch: seg.pitch, staff: key.staff, voice: key.voice), default: []].append(seg)
                }
            }
        }
        for key in records.keys.sorted() {
            let kf = keyByMeasure[key.measure]?.fifths ?? 0
            let km = keyByMeasure[key.measure]?.mode ?? "major"
            for r in records[key]! where r.notes.count >= 2 {
                let mask = r.notes.map { !$0.tieStop }
                if !mask.contains(true) { continue }
                let old = r.notes.map { PitchSpelling(step: $0.step, alter: $0.alter, octave: $0.octave) }
                let resolved = PitchSpeller.resolveChordAugmentedUnisons(pitches: r.notes.map(\.pitch), spellings: old,
                                                                         keyFifths: kf, keyMode: km, mutableMask: mask)
                for (i, seg) in r.notes.enumerated() where resolved[i] != old[i] {
                    for linked in chains[TieKey(group: seg.tieGroupID, pitch: seg.pitch, staff: key.staff, voice: key.voice)] ?? [seg] {
                        linked.step = resolved[i].step
                        linked.alter = resolved[i].alter
                        linked.octave = resolved[i].octave
                    }
                }
            }
        }
        for key in graces.keys.sorted() {
            let kf = keyByMeasure[key.measure]?.fifths ?? 0
            let km = keyByMeasure[key.measure]?.mode ?? "major"
            for (_, list) in graces[key]! where list.count >= 2 {
                for cluster in clusterGraceNotes(list) where cluster.count >= 2 {
                    let old = cluster.map { PitchSpelling(step: $0.step, alter: $0.alter, octave: $0.octave) }
                    let resolved = PitchSpeller.resolveChordAugmentedUnisons(pitches: cluster.map(\.pitch), spellings: old, keyFifths: kf,
                                                                             keyMode: km)
                    for (i, g) in cluster.enumerated() where resolved[i] != old[i] {
                        g.step = resolved[i].step
                        g.alter = resolved[i].alter
                        g.octave = resolved[i].octave
                    }
                }
            }
        }
    }

    /// Voice lanes per (measure, staff) with chord records or grace notes.
    static func lanesByMeasureStaff(_ records: [MSV: [ChordRecord]], _ graces: [MSV: GraceOnsets] = [:]) -> [Int: [Int: [Int]]] {
        var sets: [Int: [Int: Set<Int>]] = [:]
        for k in records.keys { sets[k.measure, default: [:]][k.staff, default: []].insert(k.voice) }
        for k in graces.keys { sets[k.measure, default: [:]][k.staff, default: []].insert(k.voice) }
        return sets.mapValues { $0.mapValues { $0.sorted() } }
    }

    // MARK: - Per-bar key, tempo, metre pulse

    /// `_key_for_bar`.
    static func key(forBar bar: Int, defaultFifths: Int, defaultMode: String, segments: [KeySegment]) -> (fifths: Int, mode: String) {
        func validMode(_ m: String) -> String { m == "major" || m == "minor" ? m : "major" }
        if segments.isEmpty { return (max(-7, min(7, defaultFifths)), defaultMode.isEmpty ? "major" : defaultMode) }
        for s in segments where s.startBar <= bar && bar < s.endBar {
            return (max(-7, min(7, s.fifths)), validMode(s.mode))
        }
        let last = segments[segments.count - 1]
        return (max(-7, min(7, last.fifths)), validMode(last.mode))
    }

    /// `_tempo_for_bar`.
    private static func tempo(forBar bar: Int, defaultBPM: Double, segments: [TempoSegment]) -> Double {
        if segments.isEmpty { return clamp(defaultBPM, 20, 300) }
        for s in segments where s.startBar <= bar && bar < s.endBar { return clamp(s.bpm, 20, 300) }
        return clamp(segments[segments.count - 1].bpm, 20, 300)
    }

    /// The legacy `BeatGrid.beat_to_sec` (`_beat_to_sec_for_grid` on the grid `score_piece_m2` returns).
    static func legacyBeatToSec(_ grid: BeatGrid, _ beatPos: Double) -> Double {
        let beats = grid.beatsSec
        let n = beats.count
        if n == 0 { return beatPos * (60.0 / pyMax(grid.tempoBPMMedian, 1e-3)) }
        if n == 1 { return beats[0] + beatPos * (60.0 / pyMax(grid.tempoBPMMedian, 1e-3)) }
        if beatPos <= 0.0 { return beats[0] + beatPos * pyMax(beats[1] - beats[0], 1e-3) }
        if beatPos >= Double(n - 1) { return beats[n - 1] + (beatPos - Double(n - 1)) * pyMax(beats[n - 1] - beats[n - 2], 1e-3) }
        let idx = Int(beatPos)
        let frac = beatPos - Double(idx)
        return beats[idx] + frac * (beats[idx + 1] - beats[idx])
    }

    /// `_resolve_tempo_by_measure` without repeat folding: the metronome BPM (in the display beat) per measure.
    /// With tempo segments, each bar's segment; without, the grid's tempo, or per-section tempi measured from
    /// the grid where the display pulse differs from the grid's or the piece is long enough to have sections.
    static func resolveTempoByMeasure(_ result: ScoreResult, layout: MeasureLayout) -> [Int: Double] {
        let allMeasures = Array(layout.firstMeasure...layout.lastMeasure)
        var rawDefault = result.grid.tempoBPMMedian
        if !rawDefault.isFinite { rawDefault = 120.0 }
        if !result.tempoSegments.isEmpty {
            return Dictionary(uniqueKeysWithValues: allMeasures.map {
                ($0, tempo(forBar: max(0, $0 - 1), defaultBPM: rawDefault, segments: result.tempoSegments))
            })
        }
        let baseBPM = clamp(rawDefault, 20, 300)
        func constant(_ bpm: Double) -> [Int: Double] { Dictionary(uniqueKeysWithValues: allMeasures.map { ($0, bpm) }) }
        let uFirst = layout.firstMeasure, uLast = layout.lastMeasure
        let barMeasures = allMeasures.filter { $0 >= 1 }
        func mismatched(_ m: Int) -> Bool { abs(layout.gridQPB(for: m) - layout.tempoQPB(for: m)) > 1e-4 }
        let hasPulseMismatch = allMeasures.contains(where: mismatched)
        if !hasPulseMismatch && barMeasures.count < 8 { return constant(baseBPM) }

        let beats = result.grid.beatsSec
        let ibis = beats.count >= 2 ? (1..<beats.count).map { beats[$0] - beats[$0 - 1] } : []
        let goodIBIs = ibis.filter { $0.isFinite && $0 > 1e-3 }
        let medIBIBPM: Double? = goodIBIs.isEmpty ? nil : 60.0 / numpyMedian(goodIBIs)

        var barGridBPM: [Int: Double] = [:]
        if let _ = medIBIBPM {
            var beatPos: [Int: Double] = [:]
            let q0 = pyMax(0.0625, layout.gridQPB(for: uFirst == 1 ? 0 : uFirst))
            var curB = (Double(layout.starts[uFirst]!) / Double(divisionsPerQuarter)) / q0
            beatPos[uFirst] = curB
            for m in allMeasures {
                curB += (Double(layout.length(m)) / Double(divisionsPerQuarter)) / pyMax(0.0625, layout.gridQPB(for: m))
                beatPos[m + 1] = curB
            }
            for m in barMeasures {
                let dBeats = beatPos[m + 1]! - beatPos[m]!
                let dSec = legacyBeatToSec(result.grid, beatPos[m + 1]!) - legacyBeatToSec(result.grid, beatPos[m]!)
                if dBeats > 1e-4 && dSec > 1e-3 && dSec.isFinite { barGridBPM[m] = clamp((60.0 * dBeats) / dSec, 5.0, 1200.0) }
            }
        }

        let rawBaseBPM = clamp(rawDefault, 5.0, 1200.0)
        let refM = barMeasures.first(where: mismatched) ?? (barMeasures.first ?? uFirst)
        let refRatio = layout.gridQPB(for: refM) / pyMax(0.0625, layout.tempoQPB(for: refM))
        let refGridBPM = barGridBPM[refM] ?? medIBIBPM
        var baseIsDisplayUnit = false
        if medIBIBPM != nil, let refGrid = refGridBPM, abs(refRatio - 1.0) > 1e-4 {
            if abs(rawBaseBPM - refGrid) > 0.15 * pyMax(rawBaseBPM, refGrid)
                && abs(rawBaseBPM - refGrid * refRatio) <= 0.10 * pyMax(1.0, rawBaseBPM) {
                baseIsDisplayUnit = true
            }
        }
        var gridMatchesIBI = false
        if let med = medIBIBPM {
            gridMatchesIBI = abs(rawBaseBPM - med) <= 0.15 * pyMax(rawBaseBPM, med)
                || barGridBPM.values.contains { abs($0 - rawBaseBPM) <= 0.15 * pyMax($0, rawBaseBPM) }
        }

        var gridBPMOut: [Int: Double] = [:]
        if !barMeasures.isEmpty && barMeasures.allSatisfy({ barGridBPM[$0] != nil }) {
            let qbpm = barMeasures.map { barGridBPM[$0]! * layout.gridQPB(for: $0) }
            let runs = segmentLogTempoRuns(qbpm, minRelJump: 0.30, requireSmoothEdge: true)
            let multiSegment = runs.count > 1
            if !hasPulseMismatch && !(gridMatchesIBI && multiSegment) { return constant(baseBPM) }
            for (s, e) in runs {
                var subS = s
                while subS < e {
                    let regime = { (m: Int) in [pyRound4(layout.gridQPB(for: m)), pyRound4(layout.tempoQPB(for: m))] }
                    let rk = regime(barMeasures[subS])
                    var subE = subS + 1
                    while subE < e && regime(barMeasures[subE]) == rk { subE += 1 }
                    let segMedian = numpyMedian((subS..<subE).map { barGridBPM[barMeasures[$0]]! })
                    let bpm: Double
                    if baseIsDisplayUnit || (gridMatchesIBI && multiSegment) {
                        bpm = segMedian
                    } else if gridMatchesIBI && abs(segMedian - rawBaseBPM) > 0.15 * pyMax(segMedian, rawBaseBPM) {
                        bpm = segMedian
                    } else {
                        bpm = rawBaseBPM
                    }
                    for k in subS..<subE { gridBPMOut[barMeasures[k]] = bpm }
                    subS = subE
                }
            }
        } else {
            if !hasPulseMismatch { return constant(baseBPM) }
            for m in barMeasures { gridBPMOut[m] = rawBaseBPM }
        }

        var out: [Int: Double] = [:]
        for m in allMeasures {
            if baseIsDisplayUnit && barGridBPM[m] == nil && (m == 0 && barGridBPM[1] == nil) {
                out[m] = rawBaseBPM
            } else {
                let refU = m == 0 && gridBPMOut[1] != nil ? 1 : m
                let g = gridBPMOut[refU] ?? rawBaseBPM
                out[m] = (g * layout.gridQPB(for: refU)) / pyMax(0.0625, layout.tempoQPB(for: m))
            }
        }
        return out
    }

    /// `_lookup_bar_qpb`.
    static func quartersPerBeat(forBar bar: Int, defaultQPB: Double,
                                segments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)]) -> Double {
        if segments.isEmpty { return pyMax(0.0625, defaultQPB) }
        for s in segments where s.startBar <= bar && bar < s.endBar { return pyMax(0.0625, s.quartersPerBeat) }
        return pyMax(0.0625, segments[segments.count - 1].quartersPerBeat)
    }

    /// `_metronome_beat_unit`.
    static func metronomeBeatUnit(_ ts: TimeSignature, qpb: Double?) -> (unit: String, dotted: Bool) {
        let q: Double
        if let qpb, qpb > 0 { q = qpb } else { q = ts.quartersPerBeat }
        let candidates: [(Double, String, Bool)] = [
            (4.0, "whole", false), (3.0, "half", true), (2.0, "half", false), (1.5, "quarter", true),
            (1.0, "quarter", false), (0.75, "eighth", true), (0.5, "eighth", false), (0.375, "16th", true),
            (0.25, "16th", false),
        ]
        for (ref, unit, dotted) in candidates where abs(q - ref) <= 1e-3 { return (unit, dotted) }
        if ts.isCompound { return ts.denominator == 16 ? ("eighth", true) : ("quarter", true) }
        switch ts.denominator {
        case 2: return ("half", false)
        case 8: return ("eighth", false)
        case 16: return ("16th", false)
        default: return ("quarter", false)
        }
    }

    /// Python `round(x, 2)` (correctly rounded decimal).
    private static func pyRound2(_ x: Double) -> Double { Double(String(format: "%.2f", x))! }

    /// `_format_sound_tempo`: `<sound tempo>` in quarter notes per minute.
    static func formatSoundTempo(beatBPM: Double, qpb: Double) -> String {
        let val = pyRound2(clamp(beatBPM * qpb, 5.0, 1200.0))
        if abs(val - roundHalfEven(val)) < 1e-6 { return String(pyRoundInt(val)) }
        var s = String(format: "%.2f", val)
        while s.hasSuffix("0") { s.removeLast() }
        while s.hasSuffix(".") { s.removeLast() }
        return s
    }

    /// `_emit_tempo_direction`.
    static func emitTempoDirection(_ parent: XMLNode, unit: String, dotted: Bool, bpm: Int, soundTempo: String) {
        let direction = parent.add("direction", [("placement", "above")])
        let met = direction.add("direction-type").add("metronome")
        met.add("beat-unit", text: unit)
        if dotted { met.add("beat-unit-dot") }
        met.add("per-minute", text: String(bpm))
        direction.add("staff", text: "1")
        direction.add("sound", [("tempo", soundTempo)])
    }

    /// `_cluster_grace_notes`: grace notes at one onset as chronological clusters (chords within 30 ms).
    static func clusterGraceNotes(_ graces: [GraceNote]) -> [[GraceNote]] {
        let ordered = stableSorted(graces) { a, b in
            (a.onsetSec, a.orderIndex, a.pitch) < (b.onsetSec, b.orderIndex, b.pitch)
        }
        var clusters: [[GraceNote]] = []
        for g in ordered {
            if let cur = clusters.last, abs(g.onsetSec - cur[0].onsetSec) <= 0.030, cur.allSatisfy({ $0.pitch != g.pitch }) {
                clusters[clusters.count - 1].append(g)
                continue
            }
            clusters.append([g])
        }
        return clusters.map { stableSorted($0) { $0.pitch < $1.pitch } }
    }

    /// `_assign_measure_accidentals`: printed accidentals per (measure, staff) against the measure's key,
    /// in onset order with grace notes just before the notes at their onset.
    static func assignAccidentals(_ records: [MSV: [ChordRecord]], layout: MeasureLayout,
                                  keyByMeasure: [Int: (fifths: Int, mode: String)], graces: [MSV: GraceOnsets],
                                  ottavaSpans: [ScoreOttava.Span] = []) {
        struct Position: Hashable { var step: String, octave: Int }
        struct Batch: Hashable, Comparable {
            var onset: Int, phase: Int, order: Int
            static func < (a: Batch, b: Batch) -> Bool { (a.onset, a.phase, a.order) < (b.onset, b.phase, b.order) }
        }
        /// A segment or a grace note, as the Python loop treats both.
        struct Item {
            var segment: Segment?
            var grace: GraceNote?
            var step: String { segment?.step ?? grace!.step }
            var octave: Int { segment?.octave ?? grace!.octave }
            var alter: Int { segment?.alter ?? grace!.alter }
            var voice: Int { segment?.voice ?? grace!.voice }
            var pitch: Int { segment?.pitch ?? grace!.pitch }
            var order: Int { segment?.tieGroupID ?? grace!.orderIndex }
            var tieStop: Bool { segment?.tieStop ?? false }
            func setAccidental(_ a: String?) {
                if let segment { segment.accidental = a } else { grace!.accidental = a }
            }
        }
        let lanes = lanesByMeasureStaff(records, graces)
        // Written positions: inside an 8va (8vb) bracket a note is written an octave lower (higher).
        var ottavaByStaff: [Int: [(Int, Int, Int)]] = [:]
        for sp in ottavaSpans {
            let st = sp.staff == 1 || sp.staff == 2 ? sp.staff : 1
            guard (layout.firstMeasure...layout.lastMeasure).contains(sp.startMeasure),
                  (layout.firstMeasure...layout.lastMeasure).contains(sp.endMeasure) else { continue }
            let gStart = layout.starts[sp.startMeasure]! + sp.startDiv
            let gEnd = layout.starts[sp.endMeasure]! + sp.endDiv
            if gEnd <= gStart { continue }
            let steps = max(1, pyRoundInt(Double(sp.size - 1) / 7.0))
            ottavaByStaff[st, default: []].append((gStart, gEnd, sp.shiftType == "down" ? -steps : steps))
        }
        func writtenOctave(_ staff: Int, _ m: Int, _ onRel: Int, _ octave: Int) -> Int {
            let g = layout.starts[m]! + onRel
            for (gs, ge, d) in ottavaByStaff[staff] ?? [] where gs <= g && g < ge { return octave + d }
            return octave
        }
        for m in layout.firstMeasure...layout.lastMeasure {
            let ksAlters = keySignatureAlters(keyByMeasure[m]!.fifths)
            for staff in [1, 2] {
                var byBatch: [Batch: [Item]] = [:]
                for voice in lanes[m]?[staff] ?? [] {
                    let msv = MSV(measure: m, staff: staff, voice: voice)
                    for rec in records[msv] ?? [] {
                        for seg in rec.notes { byBatch[Batch(onset: seg.onsetDiv, phase: 1, order: 0), default: []].append(Item(segment: seg)) }
                    }
                    for (onset, list) in graces[msv] ?? [:] {
                        for (c, cluster) in clusterGraceNotes(list).enumerated() {
                            for g in cluster { byBatch[Batch(onset: onset, phase: 0, order: c), default: []].append(Item(grace: g)) }
                        }
                    }
                }
                // nil = ambiguous after a simultaneous cross-relation.
                var activeAlter: [Position: Int?] = [:]
                for batch in byBatch.keys.sorted() {
                    let snapshot = activeAlter
                    var freshByPos: [Position: [Item]] = [:]
                    for item in byBatch[batch]! {
                        item.setAccidental(nil)
                        if !item.tieStop {
                            let w = writtenOctave(staff, m, batch.onset, item.octave)
                            freshByPos[Position(step: item.step, octave: w), default: []].append(item)
                        }
                    }
                    for (pos, items) in freshByPos {
                        let group = stableSorted(items) { a, b in (a.voice, a.pitch, a.order) < (b.voice, b.pitch, b.order) }
                        let distinct = Set(group.map(\.alter))
                        if distinct.count == 1 {
                            let a = group[0].alter
                            let expected: Int?
                            if let entry = snapshot[pos] { expected = entry } else { expected = ksAlters[pos.step] ?? 0 }
                            if expected == nil || a != expected! { group[0].setAccidental(alterToAccidental[a]) }
                            activeAlter[pos] = .some(a)
                        } else {
                            var seenAlter = Set<Int>()
                            for s in group where seenAlter.insert(s.alter).inserted {
                                s.setAccidental(alterToAccidental[s.alter])
                            }
                            activeAlter[pos] = .some(nil)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Beams and tuplets

    /// `_beam_depth_for_div`.
    private static func beamDepth(_ dur: Int) -> Int { typeToBeamDepth[symbol(dur).type] ?? 0 }

    /// `_compute_beam_levels`: `<beam number="k">` states per chord record, for beam groups of
    /// contiguous eighth-or-shorter records within one beat.
    static func beamLevels(_ recs: [ChordRecord], beatDivs: Int, phaseOffset ph: Int = 0) -> [[(Int, String)]] {
        let n = recs.count
        var beams = [[(Int, String)]](repeating: [], count: n)
        if n < 2 { return beams }
        let depths = recs.map { beamDepth($0.duration) }
        let subUnit = max(1, floorDiv(beatDivs, 2))
        var i = 0
        while i < n {
            if depths[i] == 0 {
                i += 1
                continue
            }
            let beat = floorDiv(recs[i].onset + ph, beatDivs)
            var j = i
            while j + 1 < n && depths[j + 1] > 0 && floorDiv(recs[j + 1].onset + ph, beatDivs) == beat
                    && recs[j + 1].onset == recs[j].onset + recs[j].duration {
                j += 1
            }
            if j > i {
                for idx in i...j {
                    let dCur = depths[idx]
                    let dPrev = idx > i ? depths[idx - 1] : 0
                    let dNext = idx < j ? depths[idx + 1] : 0
                    var noteBeams: [(Int, String)] = []
                    for k in stride(from: 1, through: dCur, by: 1) {
                        let state: String
                        if dPrev >= k && dNext >= k {
                            state = "continue"
                        } else if dPrev < k && dNext >= k {
                            state = "begin"
                        } else if dPrev >= k && dNext < k {
                            state = "end"
                        } else if idx == i {
                            state = "forward hook"
                        } else if idx == j {
                            state = "backward hook"
                        } else {
                            state = floorMod(recs[idx].onset + ph, subUnit) == 0 ? "forward hook" : "backward hook"
                        }
                        noteBeams.append((k, state))
                    }
                    beams[idx] = noteBeams
                }
            }
            i = j + 1
        }
        return beams
    }

    /// `_tuplet_span_for_record`: the `(start, end)` bracket span a triplet record at `i` belongs to
    /// (spans counted from the untrimmed bar start, `phaseOffset` before the first record of a trimmed
    /// pickup), or nil for a non-triplet value. `spans` are (onset, duration) records.
    static func tupletSpan(_ spans: [(Int, Int)], _ i: Int, phaseOffset ph: Int = 0) -> (Int, Int)? {
        let n = spans.count
        // Every time modification in `_DIV_TO_SYMBOL` is (3, 2), so equal means "both are triplets".
        func triplet(_ d: Int) -> Bool { symbol(d).timeModification != nil }
        let (onI, durI) = spans[i]
        if !triplet(durI) { return nil }
        let absOnI = onI + ph
        let span: Int
        switch durI {
        case 16:
            span = i + 1 < n && triplet(spans[i + 1].1) && spans[i + 1].1 == 8 && spans[i + 1].0 == onI + 16
                && floorMod(absOnI, 24) == 0 ? 24 : 48
        case 8:
            span = 24
        case 4:
            let beat = floorDiv(absOnI, 24)
            let has8 = (max(0, i - 3)..<min(n, i + 6)).contains { k in
                triplet(spans[k].1) && spans[k].1 == 8 && floorDiv(spans[k].0 + ph, 24) == beat
            }
            span = has8 ? 24 : 12
        case 2:
            span = 6
        default:
            span = 3
        }
        let absStart = durI == 16 && span == 48 && floorMod(absOnI, 24) == 0 ? absOnI : floorDiv(absOnI, span) * span
        var absEnd = absStart + span
        if absOnI + durI > absEnd { absEnd = absOnI + span }
        return (absStart - ph, absEnd - ph)
    }

    /// `_collect_tuplet_spans`: the triplet spans of a voice's records, clipped to the measure and merged
    /// where they overlap (spans that only touch stay apart).
    static func collectTupletSpans(_ spans: [(Int, Int)], phaseOffset ph: Int, mLen: Int) -> [(Int, Int)] {
        var raw: [(Int, Int)] = []
        for i in spans.indices {
            guard let sp = tupletSpan(spans, i, phaseOffset: ph) else { continue }
            let sa = max(0, min(mLen, sp.0)), sb = max(0, min(mLen, sp.1))
            if sb > sa { raw.append((sa, sb)) }
        }
        if raw.isEmpty { return [] }
        raw.sort { $0 < $1 }
        var merged = [raw[0]]
        for (sa, sb) in raw.dropFirst() {
            if sa < merged[merged.count - 1].1 {
                merged[merged.count - 1].1 = max(merged[merged.count - 1].1, sb)
            } else {
                merged.append((sa, sb))
            }
        }
        return merged
    }

    /// `_compute_tuplet_brackets`: (start, stop) flags of complete triplet groups. With `isRestFlags`, a
    /// group of rests alone gets no bracket.
    static func tupletBrackets(_ spans: [(Int, Int)], phaseOffset ph: Int = 0,
                               isRestFlags: [Bool]? = nil) -> (starts: [Bool], stops: [Bool]) {
        let n = spans.count
        var starts = [Bool](repeating: false, count: n)
        var stops = [Bool](repeating: false, count: n)
        if n < 2 { return (starts, stops) }
        let triplet = spans.map { symbol($0.1).timeModification != nil }
        var i = 0
        while i < n {
            guard let (spanStart, spanEnd) = tupletSpan(spans, i, phaseOffset: ph) else {
                i += 1
                continue
            }
            let onI = spans[i].0
            var j = i
            while j + 1 < n && triplet[j + 1] {
                let next = spans[j + 1]
                if next.0 + next.1 > spanEnd { break }
                let gap = next.0 - (spans[j].0 + spans[j].1)
                if gap > 0 && symbol(gap).timeModification == nil { break }
                j += 1
            }
            let coveredEnd = spans[j].0 + spans[j].1
            let hasRealNote = isRestFlags.map { flags in (i...j).contains { !flags[$0] } } ?? true
            if j > i && hasRealNote && onI == spanStart && coveredEnd == spanEnd {
                starts[i] = true
                stops[j] = true
            }
            i = j + 1
        }
        return (starts, stops)
    }

    static func tupletBrackets(_ recs: [ChordRecord], phaseOffset ph: Int = 0) -> (starts: [Bool], stops: [Bool]) {
        tupletBrackets(recs.map { ($0.onset, $0.duration) }, phaseOffset: ph)
    }

    // MARK: - Note emission

    /// `_xml_voice_number`: staff 1 lanes 1...4 → 1...4, staff 2 → 5...8; overflow lanes 9, 11, ... / 10, 12, ...
    static func xmlVoice(staff: Int, voice: Int) -> Int {
        let v = max(1, voice)
        if v <= 4 { return staff == 1 ? v : 4 + v }
        return 8 + 2 * (v - 5) + (staff == 1 ? 1 : 2)
    }

    /// `_append_note_element`.
    static func appendNote(_ parent: XMLNode, isRest: Bool, dur: Int, staff: Int, xmlVoice: Int,
                                   step: String = "C", alter: Int = 0, octave: Int = 4, isChord: Bool = false,
                                   tieStart: Bool = false, tieStop: Bool = false, accidental: String? = nil,
                                   beams: [(Int, String)] = [], tupletStart: Bool = false, tupletStop: Bool = false,
                                   staccato: Bool = false, arpeggiateDir: String? = nil, arpeggiateNumber: Int? = nil,
                                   printObject: Bool = true) {
        let note = parent.add("note", printObject ? [] : [("print-object", "no")])
        if isChord { note.add("chord") }
        if isRest {
            note.add("rest")
        } else {
            let pitch = note.add("pitch")
            pitch.add("step", text: step)
            if alter != 0 { pitch.add("alter", text: String(alter)) }
            pitch.add("octave", text: String(octave))
        }
        note.add("duration", text: String(dur))
        if tieStop { note.add("tie", [("type", "stop")]) }
        if tieStart { note.add("tie", [("type", "start")]) }
        note.add("voice", text: String(xmlVoice))
        let sym = symbol(dur)
        note.add("type", text: sym.type)
        for _ in 0..<sym.dots { note.add("dot") }
        if !isRest, let accidental { note.add("accidental", text: accidental) }
        if let tm = sym.timeModification {
            let el = note.add("time-modification")
            el.add("actual-notes", text: String(tm.0))
            el.add("normal-notes", text: String(tm.1))
        }
        note.add("staff", text: String(staff))
        if !isRest, !beams.isEmpty, let maxDepth = typeToBeamDepth[sym.type] {
            for (number, state) in beams where 1 <= number && number <= maxDepth {
                note.add("beam", [("number", String(number))], text: state)
            }
        }
        let emitStaccato = staccato && !isRest && !isChord
        let emitArpeggiate = (arpeggiateDir == "up" || arpeggiateDir == "down") && !isRest && !tieStop
        if tieStart || tieStop || tupletStart || tupletStop || emitStaccato || emitArpeggiate {
            let notations = note.add("notations")
            if tieStop { notations.add("tied", [("type", "stop")]) }
            if tieStart { notations.add("tied", [("type", "start")]) }
            if tupletStart { notations.add("tuplet", [("type", "start")]) }
            if tupletStop { notations.add("tuplet", [("type", "stop")]) }
            if emitStaccato { notations.add("articulations").add("staccato") }
            if emitArpeggiate, let arpeggiateDir {
                var attrs = [("direction", arpeggiateDir)]
                if let arpeggiateNumber { attrs.append(("number", String(arpeggiateNumber))) }
                notations.add("arpeggiate", attrs)
            }
        }
    }

    /// `_append_grace_note_element`: a `<grace/>` note without `<duration>`.
    private static func appendGraceNote(_ parent: XMLNode, _ g: GraceNote, staff: Int, xmlVoice: Int, type: String,
                                        slash: Bool, isChord: Bool, beam: String?) {
        let note = parent.add("note")
        note.add("grace", slash ? [("slash", "yes")] : [])
        if isChord { note.add("chord") }
        let pitch = note.add("pitch")
        pitch.add("step", text: g.step)
        if g.alter != 0 { pitch.add("alter", text: String(g.alter)) }
        pitch.add("octave", text: String(g.octave))
        note.add("voice", text: String(xmlVoice))
        note.add("type", text: type)
        if let accidental = g.accidental { note.add("accidental", text: accidental) }
        note.add("staff", text: String(staff))
        if let beam, let depth = typeToBeamDepth[type] {
            for number in 1...depth { note.add("beam", [("number", String(number))], text: beam) }
        }
    }

    /// `_emit_grace_at_onset`: a single slashed grace note or chord, or a beamed run of 16ths.
    static func emitGraces(_ parent: XMLNode, _ graces: [GraceNote], staff: Int, xmlVoice: Int) {
        let clusters = clusterGraceNotes(graces)
        let n = clusters.count
        for (e, cluster) in clusters.enumerated() {
            let beam: String? = n == 1 ? nil : e == 0 ? "begin" : e == n - 1 ? "end" : "continue"
            for (c, g) in cluster.enumerated() {
                appendGraceNote(parent, g, staff: staff, xmlVoice: xmlVoice, type: n == 1 ? "eighth" : "16th",
                                slash: n == 1, isChord: c > 0, beam: c == 0 ? beam : nil)
            }
        }
    }

    /// `_emit_pedal_direction`.
    static func emitPedal(_ parent: XMLNode, _ type: String, offset: Int = 0) {
        let d = parent.add("direction", [("placement", "below")])
        d.add("direction-type").add("pedal", [("type", type), ("line", "yes")])
        if offset != 0 { d.add("offset", [("sound", "yes")], text: String(offset)) }
        d.add("staff", text: "2")
    }

    /// `_decompose_rest_span` (with the measure's metre): `[start, end)` as beat- and metre-respecting
    /// `(onset, duration)` rests.
    static func restSpans(from start: Int, to end: Int, beatDivs: Int, ts: TimeSignature, mLen: Int,
                                  isPickup: Bool, phaseOffset: Int) -> [(Int, Int)] {
        decomposeSpanForMetre(start, end, ts: ts, beatDivs: beatDivs, mLen: mLen, isRest: true, isPickup: isPickup,
                              phaseOffset: phaseOffset)
    }

    static func appendClef(_ attributes: XMLNode, staff: Int, clef: Clef) {
        let el = attributes.add("clef", [("number", String(staff))])
        el.add("sign", text: clef.sign)
        el.add("line", text: clef.line)
    }

    // MARK: - Tree

    /// What `build_musicxml_tree` prints before clefs, spelling fixes and accidentals: the result with
    /// rolled chords snapped (`_apply_arpeggio_detection`), its layout, the split, reconciled and (with
    /// `tidy`) tidied chord records, and the grace notes (relocated out of held notes).
    struct PrintedRecords {
        var result: ScoreResult
        var layout: MeasureLayout
        var records: [MSV: [ChordRecord]]
        var graces: [MSV: GraceOnsets]
        /// Merged sustain-pedal intervals in layout divisions.
        var pedals: [(Int, Int)]
        /// The repeats found (`detect_repeats=True`), `.none` when not asked for or none found.
        var repeats: ScoreRepeats.Map = .none
    }

    /// `detectRepeats` finds repeated sections (`detect_repeats=True`): the records are tidied
    /// without moving grace notes across the bar lines where a repeat or ending starts or ends.
    /// `keepRepeat` (the app's, not upstream's) can refuse a repeat found, before anything is laid out by it.
    static func printedRecords(_ result: ScoreResult, tidy: Bool = true, detectArpeggios: Bool = true,
                               simplify: ScoreSimplify.Config? = nil, detectRepeats: Bool = false,
                               keepRepeat: (@Sendable (ScoreRepeats.Section) -> Bool)? = nil) -> PrintedRecords {
        let (work, dirs, gids) = arpeggioWork(result, detectArpeggios: detectArpeggios, simplify: simplify)
        let layout = buildLayout(work)
        var records = chordRecords(splitNotes(work, layout: layout, arpeggiateByIndex: dirs, arpeggiateGroupByIndex: gids),
                                   layout: layout)
        var graces = graceNotes(work, layout: layout)
        let total = layout.totalDivs
        let totalStart = layout.starts[layout.firstMeasure]!
        // Pedal intervals in divisions (clipped to the printed measures), merged where they touch or overlap.
        var pedalDivs: [(Int, Int)] = []
        for pl in work.pedalLines {
            let on = max(totalStart, min(total, divs(pl.onsetQuarter)))
            let off = max(totalStart, min(total, divs(pl.offsetQuarter)))
            if off > on { pedalDivs.append((on, off)) }
        }
        pedalDivs.sort { $0 < $1 }
        var merged: [(Int, Int)] = []
        for (on, off) in pedalDivs {
            if let last = merged.last, on <= last.1 {
                merged[merged.count - 1] = (last.0, max(last.1, off))
            } else {
                merged.append((on, off))
            }
        }
        var repeats = ScoreRepeats.Map.none
        var blockedCrossBar: Set<Int> = []
        if detectRepeats {
            repeats = ScoreRepeats.detect(work, layout: layout, arpeggiateByIndex: dirs, keep: keepRepeat)
            for rep in repeats.repeats {
                let s = rep.section
                blockedCrossBar.formUnion([s.pass1.lowerBound - 1, s.pass1.upperBound, s.pass2.lowerBound - 1, s.pass2.upperBound])
                for v in [s.volta1, s.volta2].compactMap({ $0 }) { blockedCrossBar.formUnion([v.lowerBound - 1, v.upperBound]) }
            }
        }
        if tidy { tidyMicroRests(&records, &graces, layout: layout, pedalDivs: merged, blockedCrossBar: blockedCrossBar) }
        relocateGraceNotesInsideHeldNotes(records, &graces, layout: layout)
        return PrintedRecords(result: work, layout: layout, records: records, graces: graces, pedals: merged, repeats: repeats)
    }

    /// The score `build_musicxml_tree` lays out before accidentals and emission: printed records,
    /// clefs, keys (with same-chord augmented unisons respelled), dynamics, hairpins and octave brackets.
    /// With repeats folded, the measures printed (`layout`, `records`, `graces`, numbered 1... as
    /// printed) are the kept ones of `printed` (the unfolded score).
    struct ScorePlan {
        var printed: PrintedRecords
        /// The printed measures: `printed`'s, or the folded ones.
        var layout: MeasureLayout
        var records: [MSV: [ChordRecord]]
        var graces: [MSV: GraceOnsets]
        var keyByMeasure: [Int: (fifths: Int, mode: String)]
        var clefByMeasure: [Int: (Clef, Clef)]
        var tempoByMeasure: [Int: Double]
        /// Sustain pedal marks per printed measure (offset in the measure, "start" / "stop").
        var pedalEvents: [Int: [(Int, String)]]
        var dynamics: [ScoreDynamics.DynamicEvent]
        var wedges: [ScoreDynamics.WedgeEvent]
        var ottava: [ScoreOttava.Span]
        /// "arp." cues (measure, onset, staff) for rolls across voices, whose `<arpeggiate>` marks
        /// `reconcileArpeggios` has taken off the records.
        var arpeggioText: [(Int, Int, Int)]
        /// Repeat and ending bar lines by printed measure (empty unless folded).
        var leftBarlines: [Int: Barline] = [:]
        var rightBarlines: [Int: Barline] = [:]
        /// `repeat_clef_reset_src`: a measure the music returns to (a repeat's start, a second
        /// ending) and the measure played before it, whose clefs it restates if they differ.
        var clefResetSource: [Int: Int] = [:]
        /// The unfolded measure each printed measure shows (identity unless folded).
        var unfoldedMeasure: [Int: Int] = [:]
    }

    /// A `<barline>`: bar style, ending (number, type) and repeat direction.
    struct Barline: Equatable {
        var style: String?
        var ending: (number: String, type: String)?
        var repeatDirection: String?

        static func == (a: Barline, b: Barline) -> Bool {
            a.style == b.style && a.ending?.number == b.ending?.number && a.ending?.type == b.ending?.type
                && a.repeatDirection == b.repeatDirection
        }
    }

    static func plan(_ input: ScoreResult, clefSegments explicitClefs: [Int: [ClefSegment]] = [:], autoClefs: Bool = true,
                     tidyMicroRests tidy: Bool = true, simplify: ScoreSimplify.Config? = nil, detectRepeats: Bool = false) -> ScorePlan {
        plan(printedRecords(input, tidy: tidy, simplify: simplify, detectRepeats: detectRepeats), clefSegments: explicitClefs,
             autoClefs: autoClefs)
    }

    static func plan(_ printed: PrintedRecords, clefSegments explicitClefs: [Int: [ClefSegment]], autoClefs: Bool) -> ScorePlan {
        if printed.repeats.isFolded { return foldedPlan(printed, clefSegments: explicitClefs, autoClefs: autoClefs) }
        let result = printed.result
        let layout = printed.layout
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure

        var autoClefSegments: [Int: [ClefSegment]]?
        if autoClefs && explicitClefs.count < 2 {
            autoClefSegments = estimateClefSegments(layout: layout, records: printed.records)
        }
        var resolvedClefs: [Int: [ClefSegment]] = [:]
        for staff in [1, 2] {
            if let explicit = explicitClefs[staff] {
                resolvedClefs[staff] = explicit
            } else if let auto = autoClefSegments {
                resolvedClefs[staff] = auto[staff]!
            } else {
                resolvedClefs[staff] = [ClefSegment(startBar: 0, endBar: lastM, clef: Clef.defaultClef(staff: staff))]
            }
        }
        var keyByMeasure: [Int: (fifths: Int, mode: String)] = [:]
        var clefByMeasure: [Int: (Clef, Clef)] = [:]
        for m in firstM...lastM {
            let bar = max(0, m - 1)
            keyByMeasure[m] = key(forBar: bar, defaultFifths: result.keyFifths, defaultMode: result.keyMode, segments: result.keySegments)
            clefByMeasure[m] = (Clef.forBar(bar, default: .treble, segments: resolvedClefs[1]!),
                                Clef.forBar(bar, default: .bass, segments: resolvedClefs[2]!))
        }
        fixChordAugmentedUnisons(printed.records, keyByMeasure: keyByMeasure, graces: printed.graces)
        var pedalEvents: [Int: [(Int, String)]] = [:]
        for (on, off) in printed.pedals {
            let (mOn, relOn) = layout.measureAndOffset(on)
            let (mOff, relOff) = layout.measureAndOffset(off)
            pedalEvents[mOn, default: []].append((relOn, "start"))
            pedalEvents[mOff, default: []].append((relOff, "stop"))
        }
        let (dynamics, wedges) = ScoreDynamics.estimate(result.notes, layout: layout)
        let ottava = ScoreOttava.estimate(reconciledQNotes(printed.records, printed.graces, layout: layout),
                                          clefSegments: resolvedClefs, layout: layout)
        // The last changes to the records (classes, shared with the plan): after this the plan is final
        // and `buildTree(_:)` only reads it, so a plan can be written more than once.
        assignAccidentals(printed.records, layout: layout, keyByMeasure: keyByMeasure, graces: printed.graces, ottavaSpans: ottava)
        let arpeggioText = reconcileArpeggios(printed.records)
        return ScorePlan(printed: printed, layout: layout, records: printed.records, graces: printed.graces,
                         keyByMeasure: keyByMeasure, clefByMeasure: clefByMeasure,
                         tempoByMeasure: resolveTempoByMeasure(result, layout: layout), pedalEvents: pedalEvents,
                         dynamics: dynamics, wedges: wedges, ottava: ottava, arpeggioText: arpeggioText,
                         unfoldedMeasure: Dictionary(uniqueKeysWithValues: (firstM...lastM).map { ($0, $0) }))
    }

    /// `_split_intervals_at_boundaries`.
    static func splitIntervals(_ intervals: [(Int, Int)], at boundaries: [Int]) -> [(Int, Int)] {
        if intervals.isEmpty || boundaries.isEmpty { return intervals }
        var out: [(Int, Int)] = []
        for (s, e) in intervals {
            var cur = s
            for b in boundaries {
                if b <= cur { continue }
                if b >= e { break }
                out.append((cur, b))
                cur = b
            }
            if cur < e { out.append((cur, e)) }
        }
        return out
    }

    /// `_clef_segments_from_by_measure`.
    static func clefSegments(byMeasure: [Int: (Clef, Clef)], firstMeasure: Int, lastMeasure: Int) -> [Int: [ClefSegment]] {
        let nBars = max(1, lastMeasure)
        var out: [Int: [ClefSegment]] = [:]
        for staff in [1, 2] {
            let fallback = Clef.defaultClef(staff: staff)
            func pick(_ c: (Clef, Clef)) -> Clef { staff == 1 ? c.0 : c.1 }
            let barClefs: [Clef] = (0..<nBars).map { b in
                if let c = byMeasure[b + 1] { return pick(c) }
                if b == 0, let c = byMeasure[0] { return pick(c) }
                return fallback
            }
            var segments: [ClefSegment] = []
            var runStart = 0
            var runClef = barClefs[0]
            for b in 1..<max(1, nBars) where barClefs[b] != runClef {
                segments.append(ClefSegment(startBar: runStart, endBar: b, clef: runClef))
                runStart = b
                runClef = barClefs[b]
            }
            segments.append(ClefSegment(startBar: runStart, endBar: nBars, clef: runClef))
            out[staff] = segments
        }
        return out
    }

    /// The `is_folded` branch of `build_musicxml_tree`: each repeat's first pass and its endings
    /// are printed once, between repeat signs, and its second pass is left out. Ties across a seam
    /// are cut, pedal marks split at every repeat and ending boundary, dynamics estimated on the
    /// unfolded score (not across those boundaries) and restated where the printed order differs
    /// from the played one, hairpins kept only within contiguous measures, and octave brackets
    /// kept inside one printed run.
    static func foldedPlan(_ printed: PrintedRecords, clefSegments explicitClefs: [Int: [ClefSegment]], autoClefs: Bool) -> ScorePlan {
        let result = printed.result
        let unfolded = printed.layout
        let uFirst = unfolded.firstMeasure, uLast = unfolded.lastMeasure
        let totalPieceDivs = unfolded.totalDivs
        let reps = printed.repeats.repeats.sorted { $0.section.pass1.lowerBound < $1.section.pass1.lowerBound }
        var repByStart: [Int: ScoreRepeats.Section] = [:]
        for r in reps { repByStart[r.section.pass1.lowerBound] = r.section }

        var keptPairs: [(v: Int, u: Int)] = []
        var uToV: [Int: Int] = [:]
        var dropped: Set<Int> = []
        var boundaryDivs: Set<Int> = []
        var visualSpecs: [(body: ClosedRange<Int>, v1: ClosedRange<Int>?, v2: ClosedRange<Int>?)] = []
        if uFirst == 0 {
            keptPairs.append((0, 0))
            uToV[0] = 0
        }
        var nextVisual = 1
        var um = 1
        while um <= uLast {
            guard let rep = repByStart[um] else {
                keptPairs.append((nextVisual, um))
                uToV[um] = nextVisual
                nextVisual += 1
                um += 1
                continue
            }
            for d in rep.pass2 { dropped.insert(d) }
            boundaryDivs.formUnion([unfolded.starts[rep.pass1.lowerBound]!, unfolded.ends[rep.pass1.upperBound]!,
                                    unfolded.starts[rep.pass2.lowerBound]!, unfolded.ends[rep.pass2.upperBound]!])
            for v in [rep.volta1, rep.volta2].compactMap({ $0 }) {
                boundaryDivs.formUnion([unfolded.starts[v.lowerBound]!, unfolded.ends[v.upperBound]!])
            }
            func keep(_ range: ClosedRange<Int>) -> ClosedRange<Int> {
                let first = nextVisual
                for k in range {
                    keptPairs.append((nextVisual, k))
                    uToV[k] = nextVisual
                    nextVisual += 1
                }
                return first...(nextVisual - 1)
            }
            let body = keep(rep.pass1)
            let v1 = rep.volta1.map(keep)
            let v2 = rep.volta2.map(keep)
            visualSpecs.append((body, v1, v2))
            um = (rep.volta2?.upperBound ?? rep.pass2.upperBound) + 1
        }

        // The printed measures, end to end.
        var layout = MeasureLayout(firstMeasure: keptPairs[0].v, lastMeasure: keptPairs[keptPairs.count - 1].v, starts: [:], ends: [:],
                                   timeSignatures: [:], totalDivs: 0, pickupPhaseDiv: unfolded.pickupPhaseDiv)
        var cur = 0
        for (v, u) in keptPairs {
            let len = unfolded.length(u)
            layout.starts[v] = cur
            layout.ends[v] = cur + len
            layout.timeSignatures[v] = unfolded.timeSignatures[u]!
            layout.beatDivs[v] = unfolded.beatDivs(for: u)
            layout.tempoQPB[v] = unfolded.tempoQPB(for: u)
            layout.gridQPB[v] = unfolded.gridQPB(for: u)
            cur += len
        }
        layout.totalDivs = cur
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure

        var left: [Int: Barline] = [:], right: [Int: Barline] = [:]
        var resetSource: [Int: Int] = [:]
        for spec in visualSpecs {
            left[spec.body.lowerBound] = Barline(style: "heavy-light", ending: nil, repeatDirection: "forward")
            if let v1 = spec.v1 {
                left[v1.lowerBound] = Barline(style: nil, ending: ("1", "start"), repeatDirection: nil)
                right[v1.upperBound] = Barline(style: "light-heavy", ending: ("1", "stop"), repeatDirection: "backward")
                resetSource[spec.body.lowerBound] = v1.upperBound
                if let v2 = spec.v2 {
                    left[v2.lowerBound] = Barline(style: nil, ending: ("2", "start"), repeatDirection: nil)
                    right[v2.upperBound] = v2.upperBound == lastM
                        ? Barline(style: "light-heavy", ending: ("2", "stop"), repeatDirection: nil)
                        : Barline(style: nil, ending: ("2", "discontinue"), repeatDirection: nil)
                    resetSource[v2.lowerBound] = spec.body.upperBound
                }
            } else {
                right[spec.body.upperBound] = Barline(style: "light-heavy", ending: nil, repeatDirection: "backward")
                resetSource[spec.body.lowerBound] = spec.body.upperBound
            }
        }

        // Records and grace notes of the kept measures; no tie across a seam.
        var prevU: [Int: Int?] = [:], nextU: [Int: Int?] = [:]
        for (i, pair) in keptPairs.enumerated() {
            prevU[pair.v] = i > 0 ? keptPairs[i - 1].u : nil
            nextU[pair.v] = i + 1 < keptPairs.count ? keptPairs[i + 1].u : nil
        }
        var records: [MSV: [ChordRecord]] = [:]
        for (key, recs) in printed.records {
            guard let v = uToV[key.measure] else { continue }
            let mLen = layout.length(v)
            let before = prevU[v]! == nil || prevU[v]! != key.measure - 1
            let after = nextU[v]! == nil || nextU[v]! != key.measure + 1
            if before || after {
                for r in recs {
                    if before && r.onset == 0 {
                        for seg in r.notes where seg.tieStop {
                            seg.tieStop = false
                            seg.arpeggiateDir = nil
                            seg.arpeggiateGroupID = nil
                        }
                    }
                    if after && r.onset + r.duration == mLen {
                        for seg in r.notes { seg.tieStart = false }
                    }
                }
            }
            records[MSV(measure: v, staff: key.staff, voice: key.voice)] = recs
        }
        var graces: [MSV: GraceOnsets] = [:]
        for (key, gmap) in printed.graces {
            if let v = uToV[key.measure] { graces[MSV(measure: v, staff: key.staff, voice: key.voice)] = gmap }
        }

        var autoClefSegments: [Int: [ClefSegment]]?
        if autoClefs && explicitClefs.count < 2 {
            autoClefSegments = estimateClefSegments(layout: layout, records: records)
        }
        let unfoldedTempo = resolveTempoByMeasure(result, layout: unfolded)
        var tempoByMeasure: [Int: Double] = [:]
        var keyByMeasure: [Int: (fifths: Int, mode: String)] = [:]
        var clefByMeasure: [Int: (Clef, Clef)] = [:]
        var unfoldedMeasure: [Int: Int] = [:]
        for (v, u) in keptPairs {
            let uBar = max(0, u - 1), vBar = max(0, v - 1)
            tempoByMeasure[v] = unfoldedTempo[u]!
            keyByMeasure[v] = key(forBar: uBar, defaultFifths: result.keyFifths, defaultMode: result.keyMode, segments: result.keySegments)
            func clef(_ staff: Int) -> Clef {
                if let explicit = explicitClefs[staff] { return Clef.forBar(uBar, default: Clef.defaultClef(staff: staff), segments: explicit) }
                if let auto = autoClefSegments { return Clef.forBar(vBar, default: Clef.defaultClef(staff: staff), segments: auto[staff]!) }
                return Clef.defaultClef(staff: staff)
            }
            clefByMeasure[v] = (clef(1), clef(2))
            unfoldedMeasure[v] = u
        }
        fixChordAugmentedUnisons(records, keyByMeasure: keyByMeasure, graces: graces)

        // Pedal marks split at every repeat and ending boundary; none in a dropped pass.
        let sortedBoundaries = boundaryDivs.filter { 0 < $0 && $0 < totalPieceDivs }.sorted()
        var pedalEvents: [Int: [(Int, String)]] = [:]
        for (on, off) in splitIntervals(printed.pedals, at: sortedBoundaries) where off > on {
            let (uOn, relOn) = unfolded.measureAndOffset(on)
            if dropped.contains(uOn) { continue }
            let (uOff, relOffMinus1) = unfolded.measureAndOffset(off - 1)
            if dropped.contains(uOff) { continue }
            guard let vOn = uToV[uOn], let vOff = uToV[uOff] else { continue }
            pedalEvents[vOn, default: []].append((relOn, "start"))
            pedalEvents[vOff, default: []].append((relOffMinus1 + 1, "stop"))
        }

        var visualBlocked: Set<Int> = []
        for v in left.keys where layout.starts[v]! > layout.starts[firstM]! { visualBlocked.insert(layout.starts[v]!) }
        for v in right.keys where layout.ends[v]! < layout.totalDivs { visualBlocked.insert(layout.ends[v]!) }
        for (v, u) in keptPairs {
            if let p = prevU[v], let p, p != u - 1 { visualBlocked.insert(layout.starts[v]!) }
        }
        let ottavaClefs = clefSegments(byMeasure: clefByMeasure, firstMeasure: firstM, lastMeasure: lastM)

        // Dynamics on the unfolded score, then on the printed measures.
        let (unfoldedDynamics, unfoldedWedges) = ScoreDynamics.estimate(result.notes, layout: unfolded, blockedBoundaryDivs: sortedBoundaries)
        var dynamicsByMeasure: [Int: [ScoreDynamics.DynamicEvent]] = [:]
        for d in unfoldedDynamics { dynamicsByMeasure[d.measure, default: []].append(d) }
        var entryMarking: [Int: String?] = [:], exitMarking: [Int: String?] = [:]
        var marking: String?
        for u in uFirst...uLast {
            entryMarking[u] = marking
            for d in stableSorted(dynamicsByMeasure[u] ?? [], by: { $0.onsetDiv < $1.onsetDiv }) { marking = d.marking }
            exitMarking[u] = marking
        }
        var keptU: [Int: Int] = [:]
        for (v, u) in keptPairs { keptU[v] = u }
        var dynamics: [ScoreDynamics.DynamicEvent] = []
        for d in unfoldedDynamics {
            if let v = uToV[d.measure] {
                dynamics.append(ScoreDynamics.DynamicEvent(measure: v, onsetDiv: d.onsetDiv, staff: d.staff, marking: d.marking))
            }
        }
        var keptDynamics: [Int: [ScoreDynamics.DynamicEvent]] = [:]
        for d in dynamics { keptDynamics[d.measure, default: []].append(d) }
        var activeMarking: String?
        for (v, u) in keptPairs {
            let p = prevU[v]!
            let seamBefore = (p == nil && u > uFirst) || (p != nil && p! != u - 1)
            var events = stableSorted(keptDynamics[v] ?? [], by: { $0.onsetDiv < $1.onsetDiv })
            let hasStart = events.contains { $0.onsetDiv == 0 }
            let desired = entryMarking[u] ?? nil
            var restate = false
            if !hasStart, let desired {
                if seamBefore && activeMarking != desired {
                    restate = true
                } else if let src = resetSource[v], let uSrc = keptU[src], let exit = exitMarking[uSrc] ?? nil, desired != exit {
                    restate = true
                }
            }
            if restate, let desired {
                let event = ScoreDynamics.DynamicEvent(measure: v, onsetDiv: 0, staff: 1, marking: desired)
                dynamics.append(event)
                events.insert(event, at: 0)
            }
            for e in events { activeMarking = e.marking }
        }
        var wedges: [ScoreDynamics.WedgeEvent] = []
        for w in unfoldedWedges {
            guard let vs = uToV[w.startMeasure], let ve = uToV[w.endMeasure], vs <= ve else { continue }
            if (vs..<ve).allSatisfy({ keptU[$0 + 1] == (keptU[$0] ?? -999) + 1 }) {
                wedges.append(ScoreDynamics.WedgeEvent(startMeasure: vs, startDiv: w.startDiv, endMeasure: ve, endDiv: w.endDiv, kind: w.kind))
            }
        }

        let blockedList = visualBlocked.sorted()
        let ottava = ScoreOttava.estimate(reconciledQNotes(records, graces, layout: layout, blockedBoundaryDivs: visualBlocked),
                                          clefSegments: ottavaClefs, layout: layout, blockedBoundaryDivs: blockedList)
        assignAccidentals(records, layout: layout, keyByMeasure: keyByMeasure, graces: graces, ottavaSpans: ottava)
        let arpeggioText = reconcileArpeggios(records)
        return ScorePlan(printed: printed, layout: layout, records: records, graces: graces, keyByMeasure: keyByMeasure,
                         clefByMeasure: clefByMeasure, tempoByMeasure: tempoByMeasure, pedalEvents: pedalEvents,
                         dynamics: dynamics, wedges: wedges, ottava: ottava, arpeggioText: arpeggioText,
                         leftBarlines: left, rightBarlines: right, clefResetSource: resetSource, unfoldedMeasure: unfoldedMeasure)
    }

    /// `build_musicxml_tree(result, auto_clefs, detect_repeats=False, tidy_micro_rests)` with dynamics,
    /// octave brackets and rolled chords. `clefSegments` plays the part of `metadata["clef_segments"]`
    /// (already validated); staves without an explicit entry get estimated (or default) clefs.
    static func buildTree(_ input: ScoreResult, clefSegments explicitClefs: [Int: [ClefSegment]] = [:],
                          autoClefs: Bool = true, tidyMicroRests tidy: Bool = true, simplify: ScoreSimplify.Mode? = nil,
                          detectRepeats: Bool = false) -> XMLNode {
        buildTree(plan(input, clefSegments: explicitClefs, autoClefs: autoClefs, tidyMicroRests: tidy,
                       simplify: simplify.map(ScoreSimplify.Config.preset), detectRepeats: detectRepeats))
    }

    static func buildTree(_ plan: ScorePlan) -> XMLNode {
        let result = plan.printed.result
        let layout = plan.layout
        let records = plan.records
        let graces = plan.graces
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let keyByMeasure = plan.keyByMeasure
        let clefByMeasure = plan.clefByMeasure
        let (dynamics, wedges, ottava) = (plan.dynamics, plan.wedges, plan.ottava)
        let tempoByMeasure = plan.tempoByMeasure
        var qpbByMeasure: [Int: Double] = [:]
        for m in firstM...lastM { qpbByMeasure[m] = layout.tempoQPB(for: m) }
        let pedalEvents = plan.pedalEvents

        let arpeggioText = plan.arpeggioText
        let schedule = scheduleDirections(layout: layout, records: records, graces: graces,
                                          pedalEvents: pedalEvents.sorted { $0.key < $1.key }.map { ($0.key, $0.value) },
                                          dynamics: dynamics, wedges: wedges, ottava: ottava, arpeggioText: arpeggioText)

        // Distinct `<arpeggiate number>` where two or more roll groups share a measure and onset.
        struct MOn: Hashable { var m: Int, on: Int }
        struct StaffGroup: Hashable, Comparable {
            var staff: Int, group: Int
            static func < (a: StaffGroup, b: StaffGroup) -> Bool { (a.staff, a.group) < (b.staff, b.group) }
        }
        struct ArpNumberKey: Hashable { var m: Int, on: Int, group: Int }
        var groupsAtOnset: [MOn: Set<StaffGroup>] = [:]
        for (key, recs) in records {
            for r in recs {
                for seg in r.notes where (seg.arpeggiateDir == "up" || seg.arpeggiateDir == "down") && !seg.tieStop {
                    guard let gid = seg.arpeggiateGroupID else { continue }
                    groupsAtOnset[MOn(m: key.measure, on: r.onset), default: []].insert(StaffGroup(staff: seg.staff, group: gid))
                }
            }
        }
        var arpNumber: [ArpNumberKey: Int] = [:]
        for (k, pairs) in groupsAtOnset where pairs.count >= 2 {
            for (i, pair) in pairs.sorted().enumerated() where i + 1 <= 6 {
                arpNumber[ArpNumberKey(m: k.m, on: k.on, group: pair.group)] = i + 1
            }
        }

        let root = XMLNode("score-partwise", [("version", "3.1")])
        root.add("work").add("work-title", text: result.title.isEmpty ? "Untitled Transcription" : result.title)
        let ident = root.add("identification")
        if !result.composer.isEmpty { ident.add("creator", [("type", "composer")], text: result.composer) }
        ident.add("encoding").add("software", text: "audio-to-midi symbolic scorer")
        root.add("part-list").add("score-part", [("id", "P1")]).add("part-name", text: "Piano")
        let part = root.add("part", [("id", "P1")])

        var prevTS: TimeSignature?
        var prevFifths: Int?
        var prevMode: String?
        var prevTempoSig: (String, Bool, Int, String)?
        var prevClefs: (Clef, Clef)?
        for m in firstM...lastM {
            let mLen = layout.length(m)
            let ts = layout.timeSignatures[m]!
            let qpb = qpbByMeasure[m]!
            let (fifths, mode) = keyByMeasure[m]!
            let (clef1, clef2) = clefByMeasure[m]!
            let rawTempo = clamp(tempoByMeasure[m]!, 5, 1200)
            let bpm = pyRoundInt(rawTempo)
            let (unit, dotted) = metronomeBeatUnit(ts, qpb: qpb)
            let soundTempo = formatSoundTempo(beatBPM: rawTempo, qpb: qpb)
            let tempoSig = (unit, dotted, bpm, soundTempo)

            var attrs = [("number", String(m))]
            if m == 0 || mLen != max(1, divs(ts.quartersPerBar)) { attrs.append(("implicit", "yes")) }
            let mEl = part.add("measure", attrs)
            if let barline = plan.leftBarlines[m] { appendBarline(mEl, location: "left", barline) }

            if m == firstM {
                let a = mEl.add("attributes")
                a.add("divisions", text: String(divisionsPerQuarter))
                let key = a.add("key")
                key.add("fifths", text: String(fifths))
                key.add("mode", text: mode)
                let time = a.add("time")
                time.add("beats", text: String(ts.numerator))
                time.add("beat-type", text: String(ts.denominator))
                a.add("staves", text: "2")
                appendClef(a, staff: 1, clef: clef1)
                appendClef(a, staff: 2, clef: clef2)
                emitTempoDirection(mEl, unit: unit, dotted: dotted, bpm: bpm, soundTempo: soundTempo)
            } else {
                // A change of mode alone is written only at the edge of a pinned key, so the
                // automatic score is unchanged.
                // (Bars of the recording: with repeats folded, of the measures shown here and before.)
                func isPinned(_ bar: Int) -> Bool { result.pinnedKeys.contains { $0.startBar <= bar && bar < $0.endBar } }
                let shown = plan.unfoldedMeasure[m] ?? m, before = plan.unfoldedMeasure[m - 1] ?? (m - 1)
                let modeChanged = prevMode != nil && mode != prevMode! && (isPinned(max(0, shown - 1)) || isPinned(max(0, before - 1)))
                let keyChanged = prevFifths != nil && fifths != prevFifths! || modeChanged
                let tsChanged = prevTS != nil && (ts.numerator != prevTS!.numerator || ts.denominator != prevTS!.denominator)
                // A measure the music returns to restates the clefs it is played with after the jump.
                let resetClefs = plan.clefResetSource[m].flatMap { clefByMeasure[$0] }
                var changedClefs: [(Int, Clef)] = []
                if let prevClefs, clef1 != prevClefs.0 { changedClefs.append((1, clef1)) }
                else if let resetClefs, clef1 != resetClefs.0 { changedClefs.append((1, clef1)) }
                if let prevClefs, clef2 != prevClefs.1 { changedClefs.append((2, clef2)) }
                else if let resetClefs, clef2 != resetClefs.1 { changedClefs.append((2, clef2)) }
                if keyChanged || tsChanged || !changedClefs.isEmpty {
                    let a = mEl.add("attributes")
                    if keyChanged {
                        let key = a.add("key")
                        key.add("fifths", text: String(fifths))
                        key.add("mode", text: mode)
                    }
                    if tsChanged {
                        let time = a.add("time")
                        time.add("beats", text: String(ts.numerator))
                        time.add("beat-type", text: String(ts.denominator))
                    }
                    for (staff, clef) in changedClefs { appendClef(a, staff: staff, clef: clef) }
                }
                if let p = prevTempoSig, p != tempoSig {
                    emitTempoDirection(mEl, unit: unit, dotted: dotted, bpm: bpm, soundTempo: soundTempo)
                }
            }
            prevTS = ts
            prevFifths = fifths
            prevMode = mode
            prevTempoSig = tempoSig
            prevClefs = (clef1, clef2)

            let ctx = restContext(layout, m)
            for (svIndex, sv) in schedule.svOrder[m]!.enumerated() {
                let staff = sv.staff, voice = sv.voice
                if svIndex > 0 { mEl.add("backup").add("duration", text: String(mLen)) }
                let xv = xmlVoice(staff: staff, voice: voice)
                let msv = MSV(measure: m, staff: staff, voice: voice)
                let recs = records[msv] ?? []
                let graceByOnset = graces[msv] ?? [:]
                let graceOnsets = graceByOnset.keys.sorted()
                var g = 0
                // Chronological, stop before start at one division.
                let events = stableSorted(schedule.events[msv] ?? []) { ($0.div, $0.rank) < ($1.div, $1.rank) }
                var p = 0
                let beams = beamLevels(recs, beatDivs: ctx.beatDivs, phaseOffset: ctx.phase)
                let secondary = voice > 1

                func flush(_ pred: (DirectionEvent) -> Bool) {
                    while p < events.count && pred(events[p]) {
                        emitDirection(mEl, events[p])
                        p += 1
                    }
                }
                func inside(_ cur: Int, _ dur: Int) {
                    while p < events.count && cur < events[p].div && events[p].div < cur + dur {
                        emitDirection(mEl, events[p], offset: events[p].div - cur)
                        p += 1
                    }
                }
                func emitChord(_ rec: ChordRecord, beams b: [(Int, String)], tupletStart: Bool, tupletStop: Bool) {
                    for (c, seg) in rec.notes.enumerated() {
                        let number = seg.arpeggiateGroupID.flatMap { arpNumber[ArpNumberKey(m: m, on: rec.onset, group: $0)] }
                        appendNote(mEl, isRest: false, dur: rec.duration, staff: staff, xmlVoice: xv,
                                   step: seg.step, alter: seg.alter, octave: seg.octave, isChord: c > 0,
                                   tieStart: seg.tieStart, tieStop: seg.tieStop, accidental: seg.accidental,
                                   beams: c == 0 ? b : [], tupletStart: c == 0 && tupletStart, tupletStop: c == 0 && tupletStop,
                                   staccato: c == 0 && seg.staccato, arpeggiateDir: seg.arpeggiateDir, arpeggiateNumber: number)
                    }
                }

                if secondary, let plan = schedule.secondaryPlans[msv] {
                    var cur = 0
                    for (e, ev) in plan.events.enumerated() {
                        while g < graceOnsets.count && graceOnsets[g] <= ev.onset {
                            flush { $0.div < cur || ($0.div == cur && $0.rank < 7) }
                            emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                            g += 1
                        }
                        flush { $0.div <= ev.onset }
                        switch ev.kind {
                        case .forward:
                            p = emitForwardWithDirections(mEl, from: cur, to: cur + ev.duration, staff: staff, xmlVoice: xv,
                                                          events: events, pointer: p)
                        case .hiddenRest:
                            let ti = plan.timedIndex[e]!
                            inside(cur, ev.duration)
                            appendNote(mEl, isRest: true, dur: ev.duration, staff: staff, xmlVoice: xv,
                                       tupletStart: plan.tupletStarts[ti], tupletStop: plan.tupletStops[ti], printObject: false)
                        case .chord:
                            let ti = plan.timedIndex[e]!
                            inside(cur, ev.duration)
                            emitChord(recs[ev.recordIndex], beams: beams[ev.recordIndex], tupletStart: plan.tupletStarts[ti],
                                      tupletStop: plan.tupletStops[ti])
                        }
                        cur = ev.onset + ev.duration
                    }
                    while g < graceOnsets.count {
                        flush { $0.div < cur || ($0.div == cur && $0.rank < 7) }
                        emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                        g += 1
                        flush { $0.div <= cur }
                    }
                    flush { _ in true }
                    continue
                }

                let (tupletStarts, tupletStops) = tupletBrackets(recs, phaseOffset: ctx.phase)
                func rests(to end: Int, from cur: Int) {
                    p = emitRestsWithDirections(mEl, from: cur, to: end, staff: staff, xmlVoice: xv, context: ctx, events: events,
                                                pointer: p, useForward: secondary)
                }
                var cur = 0
                for (r, rec) in recs.enumerated() {
                    while g < graceOnsets.count && graceOnsets[g] < rec.onset {
                        let gOn = graceOnsets[g]
                        if gOn > cur {
                            rests(to: gOn, from: cur)
                            cur = gOn
                        }
                        flush { $0.div < cur || ($0.div == cur && $0.rank < 7) }
                        emitGraces(mEl, graceByOnset[gOn]!, staff: staff, xmlVoice: xv)
                        g += 1
                        flush { $0.div <= cur }
                    }
                    if rec.onset > cur {
                        rests(to: rec.onset, from: cur)
                        cur = rec.onset
                    }
                    flush { $0.div <= cur }
                    while g < graceOnsets.count && graceOnsets[g] <= rec.onset {
                        emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                        g += 1
                    }
                    // Directions inside the sounding chord, placed by <offset>.
                    inside(cur, rec.duration)
                    emitChord(rec, beams: beams[r], tupletStart: tupletStarts[r], tupletStop: tupletStops[r])
                    cur += rec.duration
                }
                while g < graceOnsets.count {
                    let gOn = min(mLen, graceOnsets[g])
                    if gOn > cur {
                        rests(to: gOn, from: cur)
                        cur = gOn
                    }
                    flush { $0.div < cur || ($0.div == cur && $0.rank < 7) }
                    emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                    g += 1
                    flush { $0.div <= cur }
                }
                if cur < mLen {
                    rests(to: mLen, from: cur)
                    cur = mLen
                }
                flush { _ in true }
            }
            if let barline = plan.rightBarlines[m] { appendBarline(mEl, location: "right", barline) }
        }
        return root
    }

    /// `_emit_barline`: `<bar-style>`, `<ending>`, `<repeat>` in that order.
    static func appendBarline(_ parent: XMLNode, location: String, _ barline: Barline) {
        let bl = parent.add("barline", [("location", location)])
        if let style = barline.style { bl.add("bar-style", text: style) }
        if let ending = barline.ending { bl.add("ending", [("number", ending.number), ("type", ending.type)]) }
        if let direction = barline.repeatDirection { bl.add("repeat", [("direction", direction)]) }
    }

    static let header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        + "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 3.1 Partwise//EN\" "
        + "\"http://www.musicxml.org/dtds/partwise.dtd\">\n"

    /// The complete `.musicxml` document (declaration, DOCTYPE, body, trailing newline), clefs estimated.
    static func document(for result: ScoreResult, simplify: ScoreSimplify.Mode? = nil, detectRepeats: Bool = false) -> String {
        header + buildTree(result, simplify: simplify, detectRepeats: detectRepeats).serialized() + "\n"
    }

    /// The document with explicit per-staff clefs (`metadata["clef_segments"]`, e.g. from a correction UI).
    /// Staves missing from `clefSegments` get estimated clefs (or the default treble/bass with
    /// `autoClefs: false`). Throws `ClefSegmentError` if a staff's segments are invalid.
    static func document(for result: ScoreResult, clefSegments: [Int: [ClefSegment]]?, autoClefs: Bool = true,
                         simplify: ScoreSimplify.Mode? = nil, detectRepeats: Bool = false) throws -> String {
        // Validated against the printed (rolled-chord-snapped, simplified) layout, as `build_musicxml_tree` does.
        try document(printed: printedRecords(result, simplify: simplify.map(ScoreSimplify.Config.preset), detectRepeats: detectRepeats),
                     clefSegments: clefSegments, autoClefs: autoClefs)
    }

    /// The document from records `printedRecords` prepared, for a caller that also estimates clefs or
    /// counts the drawn bars from them (one rolled-chord detection instead of one per use). This call
    /// finishes the records (spelling, roll marks): prepare them again for another document.
    static func document(printed: PrintedRecords, clefSegments: [Int: [ClefSegment]]?, autoClefs: Bool = true) throws -> String {
        let explicit = try validatedClefSegments(clefSegments, numBars: printed.layout.lastMeasure)
        return header + buildTree(plan(printed, clefSegments: explicit, autoClefs: autoClefs)).serialized() + "\n"
    }
}

extension MusicXMLWriter {
    /// The printed measures of a score, laid out as `buildLayout` lays them out: a pickup of
    /// `pickupQuarters`, then one measure per bar of the grid (downbeat to downbeat, in the bar's
    /// quarters per beat), then whole measures of the written time signature. Measure m is grid
    /// bar m - 1. Usable before the notes exist (Pass-2 features, key pins). It differs from
    /// `buildLayout` only in a mixed-metre piece whose notes' measures agree better with
    /// nominal measures than with the downbeats (`buildLayout` then prints nominal measures).
    struct PrintedMeasures {
        private let pickupDivs: Int
        /// Where measure m (from 1) starts, in divisions: `starts[m - 1]`.
        private let starts: [Int]

        /// Measures up to `lastQuarter`, for a grid whose metre-QPB segments are its metre segments'.
        init(grid: BeatGrid, pickupQuarters: Double, lastQuarter: Double) {
            let qpbSegments = grid.metreSegments.map { ($0.startBar, $0.endBar, $0.quartersPerBeat) }
            let lengths = MusicXMLWriter.downbeatBarLengths(grid, qpbSegments: qpbSegments) ?? [:]
            let segments = grid.measureTimeSignatures
            pickupDivs = max(0, MusicXMLWriter.divs(pickupQuarters))
            let end = max(0, MusicXMLWriter.divs(lastQuarter))
            var starts: [Int] = []
            var cur = pickupDivs
            var m = 1
            repeat {
                starts.append(cur)
                let ts = MusicXMLWriter.timeSignature(forBar: m - 1, segments: segments, fallback: grid.timeSignature)
                cur += lengths[m] ?? max(1, MusicXMLWriter.divs(ts.quartersPerBar))
                m += 1
            } while cur <= end
            self.starts = starts
        }

        /// The 0-based bar (measure - 1) whose printed measure holds `quarter`; a pickup counts as bar 0.
        func bar(atQuarter quarter: Double) -> Int {
            let d = max(0, MusicXMLWriter.divs(quarter))
            if d < pickupDivs { return 0 }
            var lo = 0, hi = starts.count - 1
            while lo < hi {
                let mid = (lo + hi + 1) / 2
                if starts[mid] <= d { lo = mid } else { hi = mid - 1 }
            }
            return lo
        }
    }
}
