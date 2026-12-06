//
//  MusicXMLWriter.swift
//  PianoTranscriber
//
//  Grand-staff MusicXML 3.1 export, ported from midi-to-score v0.1.0 `scorer/musicxml.py`
//  (`build_musicxml_tree(result, auto_clefs=True)` + `export_musicxml`). The output is
//  byte-identical to Python's `ElementTree` serialisation after `ET.indent(space="  ")`.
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

    private static let divToSymbol: [Int: (type: String, dots: Int, timeModification: (Int, Int)?)] = [
        96: ("whole", 0, nil), 72: ("half", 1, nil), 48: ("half", 0, nil), 36: ("quarter", 1, nil),
        24: ("quarter", 0, nil), 18: ("eighth", 1, nil), 16: ("quarter", 0, (3, 2)), 12: ("eighth", 0, nil),
        9: ("16th", 1, nil), 8: ("eighth", 0, (3, 2)), 6: ("16th", 0, nil), 4: ("16th", 0, (3, 2)),
        3: ("32nd", 0, nil), 2: ("32nd", 0, (3, 2)), 1: ("64th", 0, (3, 2)),
    ]
    static let decomposeOrder = [96, 72, 48, 36, 24, 18, 12, 9, 8, 6, 4, 3, 2, 1]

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

    /// Python `int(round(x))`.
    @inline(__always) static func pyRoundInt(_ x: Double) -> Int { Int(roundHalfEven(x)) }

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

    /// `_MeasureNoteSeg`.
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

        init(measure: Int, onsetDiv: Int, globalOnsetDiv: Int, durDiv: Int, note: QuantizedNote,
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
            voice = note.voice
            self.tieGroupID = tieGroupID
        }
    }

    struct ChordRecord {
        var onset: Int
        var duration: Int
        var notes: [Segment]
    }

    /// `_MeasureLayout`.
    struct MeasureLayout {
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
                let mid = Int((Double(lo + hi) / 2).rounded(.down))
                if dc < ends[mid]! { hi = mid } else { lo = mid + 1 }
            }
            return (lo, max(0, min(length(lo), dc - starts[lo]!)))
        }
    }

    struct MSV: Hashable { var measure: Int, staff: Int, voice: Int }
    private struct TieKey: Hashable { var group: Int, pitch: Int, staff: Int, voice: Int }

    /// `_time_sig_for_bar`.
    private static func timeSignature(forBar bar: Int, segments: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)],
                                      fallback: TimeSignature) -> TimeSignature {
        if segments.isEmpty { return fallback }
        for s in segments where s.startBar <= bar && bar < s.endBar { return s.timeSignature }
        return segments[segments.count - 1].timeSignature
    }

    /// `_build_measure_layout` (`metadata["metre_segments"]` is `grid.measureTimeSignatures`).
    static func buildLayout(_ result: ScoreResult) -> MeasureLayout {
        let segments = result.grid.measureTimeSignatures
        let fallback = result.grid.timeSignature
        let ts0 = timeSignature(forBar: 0, segments: segments, fallback: fallback)
        let pickupDivs = pyRoundInt(result.pickupQuarters * Double(divisionsPerQuarter))
        let hasPickup = pickupDivs > 0 && (!result.notes.isEmpty || !result.pedalLines.isEmpty)
        let effPickup = hasPickup ? pickupDivs : 0

        var maxEnd = 0
        for nt in result.notes {
            let on = max(0, pyRoundInt(nt.onsetQuarter * Double(divisionsPerQuarter)))
            let dur = max(1, pyRoundInt(nt.durationQuarter * Double(divisionsPerQuarter)))
            maxEnd = max(maxEnd, on + dur)
        }
        var starts: [Int: Int] = [:], ends: [Int: Int] = [:], sigs: [Int: TimeSignature] = [:]
        var cur = 0
        let firstMeasure: Int
        if effPickup > 0 {
            starts[0] = 0
            ends[0] = effPickup
            sigs[0] = ts0
            cur = effPickup
            firstMeasure = 0
        } else {
            firstMeasure = 1
        }
        var m = 1
        while true {
            let ts = timeSignature(forBar: m - 1, segments: segments, fallback: fallback)
            let len = max(1, pyRoundInt(ts.quartersPerBar * Double(divisionsPerQuarter)))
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

    /// `_split_notes_into_measures`.
    static func splitNotes(_ result: ScoreResult, layout: MeasureLayout) -> [Int: [Segment]] {
        var byMeasure: [Int: [Segment]] = [:]
        for (groupID, nt) in result.notes.enumerated() {
            let spelling = resolveSpelling(pitch: nt.pitch, step: nt.step, alter: nt.alter, octave: nt.octave)
            let on = max(0, pyRoundInt(nt.onsetQuarter * Double(divisionsPerQuarter)))
            let dur = max(1, pyRoundInt(nt.durationQuarter * Double(divisionsPerQuarter)))
            let end = on + dur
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
                                                             note: nt, spelling: spelling, tieGroupID: groupID))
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
            // Python dict order: (staff, voice) groups in first-appearance order.
            var svOrder: [(Int, Int)] = []
            var bySV: [Int: [Segment]] = [:]
            for seg in segsByMeasure[m] ?? [] {
                let k = seg.staff * 1000 + seg.voice
                if bySV[k] == nil { svOrder.append((seg.staff, seg.voice)) }
                bySV[k, default: []].append(seg)
            }
            for (staff, voice) in svOrder {
                let segs = bySV[staff * 1000 + voice]!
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
                records[MSV(measure: m, staff: staff, voice: voice)] = out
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

    /// `_assign_measure_accidentals`: printed accidentals per (measure, staff) against the measure's key.
    private static func assignAccidentals(_ records: [MSV: [ChordRecord]], layout: MeasureLayout, keyByMeasure: [Int: (fifths: Int, mode: String)]) {
        struct Position: Hashable { var step: String, octave: Int }
        for m in layout.firstMeasure...layout.lastMeasure {
            let ksAlters = keySignatureAlters(keyByMeasure[m]!.fifths)
            for staff in [1, 2] {
                var byOnset: [Int: [Segment]] = [:]
                for voice in [1, 2] {
                    for rec in records[MSV(measure: m, staff: staff, voice: voice)] ?? [] {
                        for seg in rec.notes { byOnset[seg.onsetDiv, default: []].append(seg) }
                    }
                }
                // nil = ambiguous after a simultaneous cross-relation.
                var activeAlter: [Position: Int?] = [:]
                for onset in byOnset.keys.sorted() {
                    let snapshot = activeAlter
                    var freshByPos: [Position: [Segment]] = [:]
                    var posOrder: [Position] = []
                    for seg in byOnset[onset]! {
                        seg.accidental = nil
                        if !seg.tieStop {
                            let pos = Position(step: seg.step, octave: seg.octave)
                            if freshByPos[pos] == nil { posOrder.append(pos) }
                            freshByPos[pos, default: []].append(seg)
                        }
                    }
                    for pos in posOrder {
                        let group = stableSorted(freshByPos[pos]!) { a, b in
                            (a.voice, a.pitch, a.tieGroupID) < (b.voice, b.pitch, b.tieGroupID)
                        }
                        let distinct = Set(group.map(\.alter))
                        if distinct.count == 1 {
                            let a = group[0].alter
                            let expected: Int?
                            if let entry = snapshot[pos] { expected = entry } else { expected = ksAlters[pos.step] ?? 0 }
                            if expected == nil || a != expected! { group[0].accidental = alterToAccidental[a] }
                            activeAlter[pos] = .some(a)
                        } else {
                            var seenAlter = Set<Int>()
                            for s in group where seenAlter.insert(s.alter).inserted {
                                s.accidental = alterToAccidental[s.alter]
                            }
                            activeAlter[pos] = .some(nil)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Note emission

    private static func xmlVoice(staff: Int, voice: Int) -> Int {
        staff == 1 ? (voice == 1 ? 1 : 2) : (voice == 1 ? 5 : 6)
    }

    /// `_append_note_element`.
    private static func appendNote(_ parent: XMLNode, isRest: Bool, dur: Int, staff: Int, xmlVoice: Int,
                                   step: String = "C", alter: Int = 0, octave: Int = 4, isChord: Bool = false,
                                   tieStart: Bool = false, tieStop: Bool = false, accidental: String? = nil,
                                   beam: String? = nil) {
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
        let sym = divToSymbol[dur] ?? ("quarter", 0, nil)
        note.add("type", text: sym.type)
        for _ in 0..<sym.dots { note.add("dot") }
        if !isRest, let accidental { note.add("accidental", text: accidental) }
        if let tm = sym.timeModification {
            let el = note.add("time-modification")
            el.add("actual-notes", text: String(tm.0))
            el.add("normal-notes", text: String(tm.1))
        }
        note.add("staff", text: String(staff))
        if let beam, ["eighth", "16th", "32nd", "64th"].contains(sym.type) {
            note.add("beam", [("number", "1")], text: beam)
        }
        if tieStart || tieStop {
            let notations = note.add("notations")
            if tieStop { notations.add("tied", [("type", "stop")]) }
            if tieStart { notations.add("tied", [("type", "start")]) }
        }
    }

    private static func emitPedal(_ parent: XMLNode, _ type: String, offset: Int = 0) {
        let d = parent.add("direction", [("placement", "below")])
        d.add("direction-type").add("pedal", [("type", type), ("line", "yes")])
        if offset != 0 { d.add("offset", text: String(offset)) }
        d.add("staff", text: "2")
    }

    private static func emitRests(_ parent: XMLNode, gap: Int, staff: Int, xmlVoice: Int, cursor: Int, beatDivs: Int) {
        var rem = gap, pos = cursor
        while rem > 0 {
            let into = floorMod(pos, beatDivs)
            let chunk = into != 0 ? min(rem, beatDivs - into) : rem
            for d in decompose(chunk) {
                appendNote(parent, isRest: true, dur: d, staff: staff, xmlVoice: xmlVoice)
                pos += d
                rem -= d
            }
        }
    }

    private static func emitRestsWithPedals(_ parent: XMLNode, from start: Int, to end: Int, staff: Int, xmlVoice: Int,
                                            beatDivs: Int, events: [(Int, String)], pointer: Int) -> Int {
        var p = pointer
        var cur = start
        while p < events.count && events[p].0 <= cur {
            emitPedal(parent, events[p].1)
            p += 1
        }
        while cur < end {
            if p < events.count && events[p].0 < end {
                let next = max(cur, events[p].0)
                if next > cur {
                    emitRests(parent, gap: next - cur, staff: staff, xmlVoice: xmlVoice, cursor: cur, beatDivs: beatDivs)
                    cur = next
                }
                while p < events.count && events[p].0 <= cur {
                    emitPedal(parent, events[p].1)
                    p += 1
                }
            } else {
                emitRests(parent, gap: end - cur, staff: staff, xmlVoice: xmlVoice, cursor: cur, beatDivs: beatDivs)
                cur = end
            }
        }
        return p
    }

    private static func appendClef(_ attributes: XMLNode, staff: Int, clef: Clef) {
        let el = attributes.add("clef", [("number", String(staff))])
        el.add("sign", text: clef.sign)
        el.add("line", text: clef.line)
    }

    // MARK: - Tree

    /// `build_musicxml_tree(result, auto_clefs)`. `clefSegments` plays the part of `metadata["clef_segments"]`
    /// (already validated); staves without an explicit entry get estimated (or default) clefs.
    static func buildTree(_ result: ScoreResult, clefSegments explicitClefs: [Int: [ClefSegment]] = [:],
                          autoClefs: Bool = true) -> XMLNode {
        let layout = buildLayout(result)
        let records = chordRecords(splitNotes(result, layout: layout), layout: layout)
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let total = layout.totalDivs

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

        assignAccidentals(records, layout: layout, keyByMeasure: keyByMeasure)

        var pedalEvents: [Int: [(Int, String)]] = [:]
        for pl in result.pedalLines {
            let on = max(0, min(total, pyRoundInt(pl.onsetQuarter * Double(divisionsPerQuarter))))
            let off = max(0, min(total, pyRoundInt(pl.offsetQuarter * Double(divisionsPerQuarter))))
            if off <= on { continue }
            let (mOn, relOn) = layout.measureAndOffset(on)
            let (mOff, relOff) = layout.measureAndOffset(off)
            pedalEvents[mOn, default: []].append((relOn, "start"))
            pedalEvents[mOff, default: []].append((relOff, "stop"))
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
            let rawTempo = clamp(tempoByMeasure[m]!, 20, 300)
            let bpm = pyRoundInt(rawTempo)
            let (unit, dotted) = metronomeBeatUnit(ts, qpb: qpb)
            let soundTempo = formatSoundTempo(beatBPM: rawTempo, qpb: qpb)
            let tempoSig = (unit, dotted, bpm, soundTempo)

            let beatDivs = max(1, pyRoundInt(qpb * Double(divisionsPerQuarter)))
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

            var svOrder = [(1, 1)]
            if !(records[MSV(measure: m, staff: 1, voice: 2)] ?? []).isEmpty { svOrder.append((1, 2)) }
            svOrder.append((2, 1))
            if !(records[MSV(measure: m, staff: 2, voice: 2)] ?? []).isEmpty { svOrder.append((2, 2)) }

            for (svIndex, (staff, voice)) in svOrder.enumerated() {
                if svIndex > 0 { mEl.add("backup").add("duration", text: String(mLen)) }
                let xv = xmlVoice(staff: staff, voice: voice)
                let recs = records[MSV(measure: m, staff: staff, voice: voice)] ?? []
                // Stop before start at the same offset so re-pedals close before reopening.
                var events: [(Int, String)] = []
                if staff == 2 && voice == 1, let evs = pedalEvents[m], !evs.isEmpty {
                    events = stableSorted(evs) { a, b in
                        let ka = (a.0, a.1 == "stop" ? 0 : 1), kb = (b.0, b.1 == "stop" ? 0 : 1)
                        return ka < kb
                    }
                }
                var p = 0

                // Beam consecutive eighth-or-shorter records within one beat.
                var beams = [String?](repeating: nil, count: recs.count)
                var i = 0
                while i < recs.count {
                    if recs[i].duration > 12 {
                        i += 1
                        continue
                    }
                    let beat = recs[i].onset / beatDivs
                    var j = i
                    while j + 1 < recs.count && recs[j + 1].duration <= 12 && recs[j + 1].onset / beatDivs == beat
                            && recs[j + 1].onset == recs[j].onset + recs[j].duration {
                        j += 1
                    }
                    if j > i {
                        beams[i] = "begin"
                        for k in (i + 1)..<j { beams[k] = "continue" }
                        beams[j] = "end"
                    }
                    i = j + 1
                }

                var cur = 0
                for (r, rec) in recs.enumerated() {
                    if rec.onset > cur {
                        p = emitRestsWithPedals(mEl, from: cur, to: rec.onset, staff: staff, xmlVoice: xv,
                                                beatDivs: beatDivs, events: events, pointer: p)
                        cur = rec.onset
                    }
                    while p < events.count && events[p].0 <= cur {
                        emitPedal(mEl, events[p].1)
                        p += 1
                    }
                    while p < events.count && cur < events[p].0 && events[p].0 < cur + rec.duration {
                        emitPedal(mEl, events[p].1, offset: events[p].0 - cur)
                        p += 1
                    }
                    for (c, seg) in rec.notes.enumerated() {
                        appendNote(mEl, isRest: false, dur: rec.duration, staff: staff, xmlVoice: xv,
                                   step: seg.step, alter: seg.alter, octave: seg.octave, isChord: c > 0,
                                   tieStart: seg.tieStart, tieStop: seg.tieStop, accidental: seg.accidental,
                                   beam: c == 0 ? beams[r] : nil)
                    }
                    cur += rec.duration
                }
                if cur < mLen {
                    p = emitRestsWithPedals(mEl, from: cur, to: mLen, staff: staff, xmlVoice: xv,
                                            beatDivs: beatDivs, events: events, pointer: p)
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
    /// `pickupQuarters`, then whole measures of the written time signature of bar m - 1 for
    /// measure m. The grid's bars can differ from these (an irregular first bar after a bar line
    /// correction), so corrections applied note by note (a pinned key) follow the printed
    /// measures, as the measure attributes do.
    struct PrintedMeasures {
        private let pickupDivs: Int
        /// Where measure m (from 1) starts, in divisions: `starts[m - 1]`.
        private let starts: [Int]

        /// Measures up to `lastQuarter`.
        init(grid: BeatGrid, pickupQuarters: Double, lastQuarter: Double) {
            let segments = grid.measureTimeSignatures
            pickupDivs = max(0, pyRoundInt(pickupQuarters * Double(divisionsPerQuarter)))
            let end = max(0, pyRoundInt(lastQuarter * Double(divisionsPerQuarter)))
            var starts: [Int] = []
            var cur = pickupDivs
            var m = 1
            repeat {
                starts.append(cur)
                let ts = MusicXMLWriter.timeSignature(forBar: m - 1, segments: segments, fallback: grid.timeSignature)
                cur += max(1, pyRoundInt(ts.quartersPerBar * Double(divisionsPerQuarter)))
                m += 1
            } while cur <= end
            self.starts = starts
        }

        /// The 0-based bar (measure - 1) whose printed measure holds `quarter`; a pickup counts as bar 0.
        func bar(atQuarter quarter: Double) -> Int {
            let d = max(0, pyRoundInt(quarter * Double(divisionsPerQuarter)))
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
