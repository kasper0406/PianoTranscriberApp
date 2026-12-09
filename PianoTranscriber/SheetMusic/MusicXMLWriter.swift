//
//  MusicXMLWriter.swift
//  PianoTranscriber
//
//  Grand-staff MusicXML 3.1 export, ported from midi-to-score v0.3.0 `scorer/musicxml.py`
//  (`build_musicxml_tree(result, auto_clefs=True, detect_repeats=False)` + `export_musicxml`) for the
//  result `score_piece_m2` returns: a legacy `BeatGrid` (downbeats, no metre segments) plus the
//  metre, metre-QPB, pickup, key and tempo segments as metadata. Repeat folding (opt-in upstream)
//  is not ported. The output is byte-identical to Python's `ElementTree` serialisation after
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
        96: ("whole", 0, nil), 72: ("half", 1, nil), 48: ("half", 0, nil), 36: ("quarter", 1, nil),
        24: ("quarter", 0, nil), 18: ("eighth", 1, nil), 16: ("quarter", 0, (3, 2)), 12: ("eighth", 0, nil),
        9: ("16th", 1, nil), 8: ("eighth", 0, (3, 2)), 6: ("16th", 0, nil), 4: ("16th", 0, (3, 2)),
        3: ("32nd", 0, nil), 2: ("32nd", 0, (3, 2)), 1: ("64th", 0, (3, 2)),
    ]
    private static func symbol(_ dur: Int) -> (type: String, dots: Int, timeModification: (Int, Int)?) {
        divToSymbol[dur] ?? ("quarter", 0, nil)
    }
    static let decomposeOrder = [96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1]
    /// `_TYPE_TO_BEAM_DEPTH`.
    private static let typeToBeamDepth = ["eighth": 1, "16th": 2, "32nd": 3, "64th": 4]

    private static let sharpOrder = ["F", "C", "G", "D", "A", "E", "B"]
    private static let flatOrder = ["B", "E", "A", "D", "G", "C", "F"]
    private static let alterToAccidental = [-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"]
    static let stepToDiatonic = ["C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6]
    private static let stepToPC = ["C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11]
    private static let pcToDefaultSpelling: [(String, Int)] = [
        ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
        ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
    ]

    /// `_decompose_divs`: any positive duration (divisions = 24) as legal note/rest values.
    static func decompose(_ total: Int) -> [Int] {
        var rem = total
        var out: [Int] = []
        while rem > 0 {
            for d in decomposeOrder where d <= rem {
                out.append(d)
                rem -= d
                break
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
    private static func keySignatureAlters(_ fifths: Int) -> [String: Int] {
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

    /// `_MeasureNoteSeg`; `voice` is the note's voice lane (`_resolve_same_onset_voice_lanes`).
    final class Segment {
        var measure: Int
        var onsetDiv: Int
        var globalOnsetDiv: Int
        var durDiv: Int
        let pitch: Int
        let step: String
        let alter: Int
        let octave: Int
        let staff: Int
        let voice: Int
        let tieGroupID: Int
        var tieStart = false
        var tieStop = false
        var accidental: String?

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
    }

    /// `_MeasureGraceNote`.
    final class GraceNote {
        let onsetSec: Double
        let pitch: Int
        let step: String
        let alter: Int
        let octave: Int
        let voice: Int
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

    /// `_MeasureLayout`: measure m spans divisions `[starts[m], ends[m])`; measure 0 is a pickup.
    struct MeasureLayout: Equatable {
        var firstMeasure: Int
        var lastMeasure: Int
        var starts: [Int: Int]
        var ends: [Int: Int]
        var timeSignatures: [Int: TimeSignature]
        var totalDivs: Int

        func bounds(_ m: Int) -> (Int, Int) { (starts[m]!, ends[m]!) }
        func length(_ m: Int) -> Int { ends[m]! - starts[m]! }

        /// `div_to_measure_rel`.
        func measureAndOffset(_ d: Int) -> (measure: Int, offset: Int) {
            let dc = max(0, min(totalDivs, d))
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
    struct MSV: Hashable { var measure: Int, staff: Int, voice: Int }
    private struct TieKey: Hashable { var group: Int, pitch: Int, staff: Int, voice: Int }
    /// Grace notes of one (measure, staff, voice) by onset in the measure.
    typealias GraceOnsets = [Int: [GraceNote]]

    /// `_time_sig_for_bar`.
    private static func timeSignature(forBar bar: Int, segments: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)],
                                      fallback: TimeSignature) -> TimeSignature {
        if segments.isEmpty { return fallback }
        for s in segments where s.startBar <= bar && bar < s.endBar { return s.timeSignature }
        return segments[segments.count - 1].timeSignature
    }

    /// `_build_with_lens` inside `_build_measure_layout`: a pickup of `pickupDivs`, then measure m
    /// of `lengths[m]` divisions (default: the nominal length of bar m - 1's time signature) until
    /// `maxEnd` is covered.
    private static func layout(pickupDivs: Int, lengths: [Int: Int]?, maxEnd: Int, ts0: TimeSignature,
                               segments: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)],
                               fallback: TimeSignature) -> MeasureLayout {
        var starts: [Int: Int] = [:], ends: [Int: Int] = [:], sigs: [Int: TimeSignature] = [:]
        var cur = 0
        let firstMeasure: Int
        if pickupDivs > 0 {
            starts[0] = 0
            ends[0] = pickupDivs
            sigs[0] = ts0
            cur = pickupDivs
            firstMeasure = 0
        } else {
            firstMeasure = 1
        }
        var m = 1
        while true {
            let ts = timeSignature(forBar: m - 1, segments: segments, fallback: fallback)
            let nominal = max(1, divs(ts.quartersPerBar))
            let len = lengths?[m] ?? nominal
            starts[m] = cur
            ends[m] = cur + len
            sigs[m] = ts
            cur += len
            if cur >= maxEnd { break }
            m += 1
        }
        return MeasureLayout(firstMeasure: firstMeasure, lastMeasure: m, starts: starts, ends: ends,
                             timeSignatures: sigs, totalDivs: cur)
    }

    /// The bar lengths `_build_measure_layout` reads from a legacy grid's downbeats (its "Priority 3"):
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

    /// `_build_measure_layout` for the result `score_piece_m2` returns (`metadata["metre_segments"]` is
    /// `grid.measureTimeSignatures`, `metadata["metre_qpb_segments"]` is `metreQPBSegments`,
    /// `metadata["pickup_quarters"]` is `pickupQuarters`, the beat grid a legacy `BeatGrid`): a pickup,
    /// then bars between the grid's downbeats, then nominal bars to the end of the last note.
    static func buildLayout(_ result: ScoreResult) -> MeasureLayout {
        let segments = result.grid.measureTimeSignatures
        let fallback = result.grid.timeSignature
        let ts0 = timeSignature(forBar: 0, segments: segments, fallback: fallback)
        let pickupDivs = divs(result.pickupQuarters)
        let hasPickup = pickupDivs > 0 && (!result.notes.isEmpty || !result.pedalLines.isEmpty)
        let effPickup = hasPickup ? pickupDivs : 0

        var maxEnd = 0
        for nt in result.notes {
            let on = max(0, divs(nt.onsetQuarter))
            // A grace note takes no time; +1 makes the bar it lands on at a downbeat exist.
            maxEnd = max(maxEnd, nt.isGrace ? on + 1 : on + max(1, divs(nt.durationQuarter)))
        }
        func build(_ lengths: [Int: Int]?) -> MeasureLayout {
            layout(pickupDivs: effPickup, lengths: lengths, maxEnd: maxEnd, ts0: ts0, segments: segments, fallback: fallback)
        }

        guard let lengths = downbeatBarLengths(result.grid, qpbSegments: result.metreQPBSegments) else { return build(nil) }
        let explicit = build(lengths)
        let nominal = build(nil)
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
        let n = result.grid.beatsSec.count
        let downbeats = Array(Set(result.grid.downbeatIndices.filter { $0 >= 0 && $0 < n })).sorted()
        let steps = Set((1..<downbeats.count).map { downbeats[$0] - downbeats[$0 - 1] })
        let segmentBeats = Set(segments.map(\.timeSignature.beatsPerBar))
        if steps == [fallback.beatsPerBar] && segmentBeats.count > 1 { return nominal }
        return explicit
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

    /// `_split_notes_into_measures`: non-grace notes as measure-aligned segments on their voice lanes.
    static func splitNotes(_ result: ScoreResult, layout: MeasureLayout) -> [Int: [Segment]] {
        var byMeasure: [Int: [Segment]] = [:]
        if result.notes.isEmpty { return byMeasure }
        let lanes = voiceLanes(result.notes)
        for (groupID, nt) in result.notes.enumerated() where !nt.isGrace {
            let spelling = resolveSpelling(pitch: nt.pitch, step: nt.step, alter: nt.alter, octave: nt.octave)
            let on = max(0, divs(nt.onsetQuarter))
            let end = on + max(1, divs(nt.durationQuarter))
            var curD = on
            while curD < end {
                let (m, _) = layout.measureAndOffset(curD)
                let (mStart, mEnd) = layout.bounds(m)
                let segEnd = min(end, mEnd)
                let segDur = segEnd - curD
                if segDur <= 0 { break }
                var pCur = curD - mStart
                var gCur = curD
                for p in decompose(segDur) {
                    byMeasure[m, default: []].append(Segment(measure: m, onsetDiv: pCur, globalOnsetDiv: gCur, durDiv: p,
                                                             note: nt, voice: lanes[groupID], spelling: spelling,
                                                             tieGroupID: groupID))
                    pCur += p
                    gCur += p
                }
                curD = segEnd
            }
        }
        return byMeasure
    }

    /// `_build_reconciled_chord_records`.
    static func chordRecords(_ segsByMeasure: [Int: [Segment]], layout: MeasureLayout) -> [MSV: [ChordRecord]] {
        var records: [MSV: [ChordRecord]] = [:]
        var emittedByGroup: [TieKey: [Segment]] = [:]
        for m in layout.firstMeasure...layout.lastMeasure {
            let (mStart, mEnd) = layout.bounds(m)
            let mLen = mEnd - mStart
            var bySV: [MSV: [Segment]] = [:]
            for seg in segsByMeasure[m] ?? [] {
                bySV[MSV(measure: m, staff: seg.staff, voice: seg.voice), default: []].append(seg)
            }
            for (key, segs) in bySV {
                var byOn: [Int: [Segment]] = [:]
                for s in segs { byOn[s.onsetDiv, default: []].append(s) }
                let onsets = byOn.keys.sorted()
                var out: [ChordRecord] = []
                var cursor = 0
                for (idx, rawOn) in onsets.enumerated() {
                    let on = max(rawOn, cursor)
                    if on >= mLen { break }
                    let chord = stableSorted(byOn[on] ?? []) { $0.pitch < $1.pitch }
                    var seen = Set<Int>()
                    let uniq = chord.filter { seen.insert($0.pitch).inserted }
                    // Unreachable in practice (onsets are distinct and records never overrun the next onset).
                    guard !uniq.isEmpty else { continue }
                    let nextOn = idx + 1 < onsets.count ? onsets[idx + 1] : mLen
                    let maxAvail = min(mLen - on, max(1, nextOn - on))
                    let effDur = min(uniq.map(\.durDiv).min()!, maxAvail)
                    let legal = decomposeOrder.first { $0 <= effDur } ?? 1
                    for c in uniq {
                        c.onsetDiv = on
                        c.globalOnsetDiv = mStart + on
                        c.durDiv = legal
                        c.tieStart = false
                        c.tieStop = false
                        emittedByGroup[TieKey(group: c.tieGroupID, pitch: c.pitch, staff: c.staff, voice: c.voice), default: []].append(c)
                    }
                    out.append(ChordRecord(onset: on, duration: legal, notes: uniq))
                    cursor = on + legal
                }
                records[key] = out
            }
        }
        var dropped = Set<ObjectIdentifier>()
        for (_, list) in emittedByGroup where list.count >= 2 {
            let sorted = stableSorted(list) { $0.globalOnsetDiv < $1.globalOnsetDiv }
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
                records[key] = recs.compactMap { r in
                    let kept = r.notes.filter { !dropped.contains(ObjectIdentifier($0)) }
                    return kept.isEmpty ? nil : ChordRecord(onset: r.onset, duration: r.duration, notes: kept)
                }
            }
        }
        return records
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
    private static func key(forBar bar: Int, defaultFifths: Int, defaultMode: String, segments: [KeySegment]) -> (fifths: Int, mode: String) {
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

    /// `_lookup_bar_qpb`.
    static func quartersPerBeat(forBar bar: Int, defaultQPB: Double,
                                segments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)]) -> Double {
        if segments.isEmpty { return pyMax(0.0625, defaultQPB) }
        for s in segments where s.startBar <= bar && bar < s.endBar { return pyMax(0.0625, s.quartersPerBeat) }
        return pyMax(0.0625, segments[segments.count - 1].quartersPerBeat)
    }

    /// `_metronome_beat_unit`.
    private static func metronomeBeatUnit(_ ts: TimeSignature, qpb: Double?) -> (unit: String, dotted: Bool) {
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
    private static func emitTempoDirection(_ parent: XMLNode, unit: String, dotted: Bool, bpm: Int, soundTempo: String) {
        let direction = parent.add("direction", [("placement", "above")])
        let met = direction.add("direction-type").add("metronome")
        met.add("beat-unit", text: unit)
        if dotted { met.add("beat-unit-dot") }
        met.add("per-minute", text: String(bpm))
        direction.add("staff", text: "1")
        direction.add("sound", [("tempo", soundTempo)])
    }

    /// `_cluster_grace_notes`: grace notes at one onset as chronological clusters (chords within 30 ms).
    private static func clusterGraceNotes(_ graces: [GraceNote]) -> [[GraceNote]] {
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
    private static func assignAccidentals(_ records: [MSV: [ChordRecord]], layout: MeasureLayout,
                                          keyByMeasure: [Int: (fifths: Int, mode: String)], graces: [MSV: GraceOnsets]) {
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
                        if !item.tieStop { freshByPos[Position(step: item.step, octave: item.octave), default: []].append(item) }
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
    private static func beamLevels(_ recs: [ChordRecord], beatDivs: Int) -> [[(Int, String)]] {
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
            let beat = floorDiv(recs[i].onset, beatDivs)
            var j = i
            while j + 1 < n && depths[j + 1] > 0 && floorDiv(recs[j + 1].onset, beatDivs) == beat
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
                            state = floorMod(recs[idx].onset, subUnit) == 0 ? "forward hook" : "backward hook"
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

    /// `_compute_tuplet_brackets`: (start, stop) flags of complete triplet groups.
    private static func tupletBrackets(_ recs: [ChordRecord]) -> (starts: [Bool], stops: [Bool]) {
        let n = recs.count
        var starts = [Bool](repeating: false, count: n)
        var stops = [Bool](repeating: false, count: n)
        if n < 2 { return (starts, stops) }
        // Every time modification in `_DIV_TO_SYMBOL` is (3, 2), so equal means "both are triplets".
        let triplet = recs.map { symbol($0.duration).timeModification != nil }
        var i = 0
        while i < n {
            if !triplet[i] {
                i += 1
                continue
            }
            let onI = recs[i].onset, durI = recs[i].duration
            let span: Int
            switch durI {
            case 16:
                span = i + 1 < n && triplet[i + 1] && recs[i + 1].duration == 8 && recs[i + 1].onset == onI + 16
                    && floorMod(onI, 24) == 0 ? 24 : 48
            case 8:
                span = 24
            case 4:
                let beat = floorDiv(onI, 24)
                let has8 = (max(0, i - 3)..<min(n, i + 6)).contains { k in
                    triplet[k] && recs[k].duration == 8 && floorDiv(recs[k].onset, 24) == beat
                }
                span = has8 ? 24 : 12
            case 2:
                span = 6
            default:
                span = 3
            }
            let spanStart = floorDiv(onI, span) * span
            var spanEnd = spanStart + span
            if onI + durI > spanEnd { spanEnd = onI + span }

            var j = i
            while j + 1 < n && triplet[j + 1] {
                let next = recs[j + 1]
                if next.onset + next.duration > spanEnd { break }
                let gap = next.onset - (recs[j].onset + recs[j].duration)
                if gap > 0 && symbol(gap).timeModification == nil { break }
                j += 1
            }
            let coveredEnd = recs[j].onset + recs[j].duration
            if j > i && onI == spanStart && coveredEnd == spanEnd {
                starts[i] = true
                stops[j] = true
            }
            i = j + 1
        }
        return (starts, stops)
    }

    // MARK: - Note emission

    /// `_xml_voice_number`: staff 1 lanes 1...4 → 1...4, staff 2 → 5...8; overflow lanes 9, 11, ... / 10, 12, ...
    private static func xmlVoice(staff: Int, voice: Int) -> Int {
        let v = max(1, voice)
        if v <= 4 { return staff == 1 ? v : 4 + v }
        return 8 + 2 * (v - 5) + (staff == 1 ? 1 : 2)
    }

    /// `_append_note_element`.
    private static func appendNote(_ parent: XMLNode, isRest: Bool, dur: Int, staff: Int, xmlVoice: Int,
                                   step: String = "C", alter: Int = 0, octave: Int = 4, isChord: Bool = false,
                                   tieStart: Bool = false, tieStop: Bool = false, accidental: String? = nil,
                                   beams: [(Int, String)] = [], tupletStart: Bool = false, tupletStop: Bool = false) {
        let note = parent.add("note")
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
        if tieStart || tieStop || tupletStart || tupletStop {
            let notations = note.add("notations")
            if tieStop { notations.add("tied", [("type", "stop")]) }
            if tieStart { notations.add("tied", [("type", "start")]) }
            if tupletStart { notations.add("tuplet", [("type", "start")]) }
            if tupletStop { notations.add("tuplet", [("type", "stop")]) }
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
    private static func emitGraces(_ parent: XMLNode, _ graces: [GraceNote], staff: Int, xmlVoice: Int) {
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
    private static func emitPedal(_ parent: XMLNode, _ type: String, offset: Int = 0) {
        let d = parent.add("direction", [("placement", "below")])
        d.add("direction-type").add("pedal", [("type", type), ("line", "yes")])
        if offset != 0 { d.add("offset", [("sound", "yes")], text: String(offset)) }
        d.add("staff", text: "2")
    }

    /// `_decompose_rest_span`: `[start, end)` as beat-respecting `(onset, duration)` rests.
    private static func restSpans(from start: Int, to end: Int, beatDivs: Int) -> [(Int, Int)] {
        var out: [(Int, Int)] = []
        var pos = start, rem = end - start
        while rem > 0 {
            let into = floorMod(pos, beatDivs)
            for d in decompose(into != 0 ? min(rem, beatDivs - into) : rem) {
                out.append((pos, d))
                pos += d
                rem -= d
            }
        }
        return out
    }

    /// `_emit_rests_with_pedals`: silent time over `[start, end)` — a `<forward>` in a secondary voice,
    /// else rests with the pedal changes inside them placed by `<offset>`. Returns the pedal pointer.
    private static func emitRestsWithPedals(_ parent: XMLNode, from start: Int, to end: Int, staff: Int, xmlVoice: Int,
                                            beatDivs: Int, events: [(Int, String)], pointer: Int, useForward: Bool) -> Int {
        if useForward {
            if end - start > 0 {
                let fw = parent.add("forward")
                fw.add("duration", text: String(end - start))
                fw.add("voice", text: String(xmlVoice))
                fw.add("staff", text: String(staff))
            }
            return pointer
        }
        var p = pointer
        while p < events.count && events[p].0 <= start {
            emitPedal(parent, events[p].1)
            p += 1
        }
        for (rStart, rDur) in restSpans(from: start, to: end, beatDivs: beatDivs) {
            while p < events.count && events[p].0 <= rStart {
                emitPedal(parent, events[p].1)
                p += 1
            }
            while p < events.count && rStart < events[p].0 && events[p].0 < rStart + rDur {
                emitPedal(parent, events[p].1, offset: events[p].0 - rStart)
                p += 1
            }
            appendNote(parent, isRest: true, dur: rDur, staff: staff, xmlVoice: xmlVoice)
        }
        return p
    }

    private static func appendClef(_ attributes: XMLNode, staff: Int, clef: Clef) {
        let el = attributes.add("clef", [("number", String(staff))])
        el.add("sign", text: clef.sign)
        el.add("line", text: clef.line)
    }

    // MARK: - Tree

    /// `build_musicxml_tree(result, auto_clefs, detect_repeats=False)`. `clefSegments` plays the part of
    /// `metadata["clef_segments"]` (already validated); staves without an explicit entry get estimated
    /// (or default) clefs.
    static func buildTree(_ result: ScoreResult, clefSegments explicitClefs: [Int: [ClefSegment]] = [:],
                          autoClefs: Bool = true) -> XMLNode {
        let layout = buildLayout(result)
        let records = chordRecords(splitNotes(result, layout: layout), layout: layout)
        let graces = graceNotes(result, layout: layout)
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let total = layout.totalDivs

        // Pedal intervals in divisions, merged where they touch or overlap.
        var pedalDivs: [(Int, Int)] = []
        for pl in result.pedalLines {
            let on = max(0, min(total, divs(pl.onsetQuarter)))
            let off = max(0, min(total, divs(pl.offsetQuarter)))
            if off > on { pedalDivs.append((on, off)) }
        }
        pedalDivs.sort { $0 < $1 }
        var mergedPedals: [(Int, Int)] = []
        for (on, off) in pedalDivs {
            if let last = mergedPedals.last, on <= last.1 {
                mergedPedals[mergedPedals.count - 1] = (last.0, max(last.1, off))
            } else {
                mergedPedals.append((on, off))
            }
        }

        var autoClefSegments: [Int: [ClefSegment]]?
        if autoClefs && explicitClefs.count < 2 {
            autoClefSegments = estimateClefSegments(layout: layout, records: records)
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
        var tempoByMeasure: [Int: Double] = [:]
        var qpbByMeasure: [Int: Double] = [:]
        var clefByMeasure: [Int: (Clef, Clef)] = [:]
        for m in firstM...lastM {
            let bar = max(0, m - 1)
            let ts = layout.timeSignatures[m]!
            keyByMeasure[m] = key(forBar: bar, defaultFifths: result.keyFifths, defaultMode: result.keyMode, segments: result.keySegments)
            tempoByMeasure[m] = tempo(forBar: bar, defaultBPM: result.grid.tempoBPMMedian, segments: result.tempoSegments)
            qpbByMeasure[m] = quartersPerBeat(forBar: bar, defaultQPB: ts.quartersPerBeat, segments: result.metreQPBSegments)
            clefByMeasure[m] = (Clef.forBar(bar, default: .treble, segments: resolvedClefs[1]!),
                                Clef.forBar(bar, default: .bass, segments: resolvedClefs[2]!))
        }

        assignAccidentals(records, layout: layout, keyByMeasure: keyByMeasure, graces: graces)

        var pedalEvents: [Int: [(Int, String)]] = [:]
        for (on, off) in mergedPedals {
            let (mOn, relOn) = layout.measureAndOffset(on)
            let (mOff, relOff) = layout.measureAndOffset(off)
            pedalEvents[mOn, default: []].append((relOn, "start"))
            pedalEvents[mOff, default: []].append((relOff, "stop"))
        }
        let lanes = lanesByMeasureStaff(records.filter { !$0.value.isEmpty }, graces.filter { !$0.value.isEmpty })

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
            let rawTempo = clamp(tempoByMeasure[m]!, 20, 300)
            let bpm = pyRoundInt(rawTempo)
            let (unit, dotted) = metronomeBeatUnit(ts, qpb: qpb)
            let soundTempo = formatSoundTempo(beatBPM: rawTempo, qpb: qpb)
            let tempoSig = (unit, dotted, bpm, soundTempo)

            let beatDivs = max(1, divs(qpb))
            var attrs = [("number", String(m))]
            if m == 0 { attrs.append(("implicit", "yes")) }
            let mEl = part.add("measure", attrs)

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
                func isPinned(_ bar: Int) -> Bool { result.pinnedKeys.contains { $0.startBar <= bar && bar < $0.endBar } }
                let modeChanged = prevMode != nil && mode != prevMode! && (isPinned(max(0, m - 1)) || isPinned(max(0, m - 2)))
                let keyChanged = prevFifths != nil && fifths != prevFifths! || modeChanged
                let tsChanged = prevTS != nil && (ts.numerator != prevTS!.numerator || ts.denominator != prevTS!.denominator)
                var changedClefs: [(Int, Clef)] = []
                if let prevClefs, clef1 != prevClefs.0 { changedClefs.append((1, clef1)) }
                if let prevClefs, clef2 != prevClefs.1 { changedClefs.append((2, clef2)) }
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

            // Voice 1 of each staff, then its other lanes with notes or grace notes.
            var svOrder = [(1, 1)]
            svOrder += (lanes[m]?[1] ?? []).filter { $0 > 1 }.map { (1, $0) }
            svOrder.append((2, 1))
            svOrder += (lanes[m]?[2] ?? []).filter { $0 > 1 }.map { (2, $0) }

            for (svIndex, (staff, voice)) in svOrder.enumerated() {
                if svIndex > 0 { mEl.add("backup").add("duration", text: String(mLen)) }
                let xv = xmlVoice(staff: staff, voice: voice)
                let msv = MSV(measure: m, staff: staff, voice: voice)
                let recs = records[msv] ?? []
                let graceByOnset = graces[msv] ?? [:]
                let graceOnsets = graceByOnset.keys.sorted()
                var g = 0
                // Stop before start at the same offset so re-pedals close before reopening.
                var events: [(Int, String)] = []
                if staff == 2 && voice == 1, let evs = pedalEvents[m], !evs.isEmpty {
                    events = stableSorted(evs) { a, b in
                        (a.0, a.1 == "stop" ? 0 : 1) < (b.0, b.1 == "stop" ? 0 : 1)
                    }
                }
                var p = 0
                let beams = beamLevels(recs, beatDivs: beatDivs)
                let (tupletStarts, tupletStops) = tupletBrackets(recs)
                let secondary = voice > 1
                func rests(to end: Int, from cur: Int) {
                    p = emitRestsWithPedals(mEl, from: cur, to: end, staff: staff, xmlVoice: xv, beatDivs: beatDivs,
                                            events: events, pointer: p, useForward: secondary)
                }
                func pedalsUpTo(_ cur: Int) {
                    while p < events.count && events[p].0 <= cur {
                        emitPedal(mEl, events[p].1)
                        p += 1
                    }
                }

                var cur = 0
                for (r, rec) in recs.enumerated() {
                    while g < graceOnsets.count && graceOnsets[g] < rec.onset {
                        let gOn = graceOnsets[g]
                        if gOn > cur {
                            rests(to: gOn, from: cur)
                            cur = gOn
                        }
                        pedalsUpTo(cur)
                        emitGraces(mEl, graceByOnset[gOn]!, staff: staff, xmlVoice: xv)
                        g += 1
                    }
                    if rec.onset > cur {
                        rests(to: rec.onset, from: cur)
                        cur = rec.onset
                    }
                    pedalsUpTo(cur)
                    while g < graceOnsets.count && graceOnsets[g] <= rec.onset {
                        emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                        g += 1
                    }
                    // Pedal changes inside the sounding chord, placed by <offset>.
                    while p < events.count && cur < events[p].0 && events[p].0 < cur + rec.duration {
                        emitPedal(mEl, events[p].1, offset: events[p].0 - cur)
                        p += 1
                    }
                    for (c, seg) in rec.notes.enumerated() {
                        appendNote(mEl, isRest: false, dur: rec.duration, staff: staff, xmlVoice: xv,
                                   step: seg.step, alter: seg.alter, octave: seg.octave, isChord: c > 0,
                                   tieStart: seg.tieStart, tieStop: seg.tieStop, accidental: seg.accidental,
                                   beams: c == 0 ? beams[r] : [], tupletStart: c == 0 && tupletStarts[r],
                                   tupletStop: c == 0 && tupletStops[r])
                    }
                    cur += rec.duration
                }
                while g < graceOnsets.count {
                    let gOn = min(mLen, graceOnsets[g])
                    if gOn > cur {
                        rests(to: gOn, from: cur)
                        cur = gOn
                    }
                    pedalsUpTo(cur)
                    emitGraces(mEl, graceByOnset[graceOnsets[g]]!, staff: staff, xmlVoice: xv)
                    g += 1
                }
                if cur < mLen {
                    rests(to: mLen, from: cur)
                    cur = mLen
                }
                while p < events.count {
                    emitPedal(mEl, events[p].1)
                    p += 1
                }
            }
        }
        return root
    }

    static let header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        + "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 3.1 Partwise//EN\" "
        + "\"http://www.musicxml.org/dtds/partwise.dtd\">\n"

    /// The complete `.musicxml` document (declaration, DOCTYPE, body, trailing newline), clefs estimated.
    static func document(for result: ScoreResult) -> String {
        header + buildTree(result).serialized() + "\n"
    }

    /// The document with explicit per-staff clefs (`metadata["clef_segments"]`, e.g. from a correction UI).
    /// Staves missing from `clefSegments` get estimated clefs (or the default treble/bass with
    /// `autoClefs: false`). Throws `ClefSegmentError` if a staff's segments are invalid.
    static func document(for result: ScoreResult, clefSegments: [Int: [ClefSegment]]?, autoClefs: Bool = true) throws -> String {
        let explicit = try validatedClefSegments(clefSegments, numBars: buildLayout(result).lastMeasure)
        return header + buildTree(result, clefSegments: explicit, autoClefs: autoClefs).serialized() + "\n"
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
