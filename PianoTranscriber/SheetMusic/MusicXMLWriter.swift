//
//  MusicXMLWriter.swift
//  PianoTranscriber
//
//  Grand-staff MusicXML 3.1 export, ported from midi-to-score `scorer/musicxml.py`. The output is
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

    /// Python `int(round(x))`.
    @inline(__always) static func pyRoundInt(_ x: Double) -> Int { Int(roundHalfEven(x)) }

    private final class Segment {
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

        init(measure: Int, onsetDiv: Int, globalOnsetDiv: Int, durDiv: Int, note: QuantizedNote, tieGroupID: Int) {
            self.measure = measure
            self.onsetDiv = onsetDiv
            self.globalOnsetDiv = globalOnsetDiv
            self.durDiv = durDiv
            pitch = note.pitch
            step = note.step
            alter = note.alter
            octave = note.octave
            staff = note.staff
            voice = note.voice
            self.tieGroupID = tieGroupID
        }
    }

    private struct ChordRecord {
        var onset: Int
        var duration: Int
        var notes: [Segment]
    }

    private struct MeasureLayout {
        var firstMeasure: Int
        var lastMeasure: Int
        var starts: [Int: Int]
        var ends: [Int: Int]
        var timeSignatures: [Int: TimeSignature]
        var totalDivs: Int

        func bounds(_ m: Int) -> (Int, Int) { (starts[m]!, ends[m]!) }
        func length(_ m: Int) -> Int { ends[m]! - starts[m]! }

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

    private static func timeSignature(forBar bar: Int, segments: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)],
                                      fallback: TimeSignature) -> TimeSignature {
        if segments.isEmpty { return fallback }
        for s in segments where s.startBar <= bar && bar < s.endBar { return s.timeSignature }
        return segments[segments.count - 1].timeSignature
    }

    private static func buildLayout(_ result: ScoreResult) -> MeasureLayout {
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

    private static func splitNotes(_ result: ScoreResult, layout: MeasureLayout) -> [Int: [Segment]] {
        var byMeasure: [Int: [Segment]] = [:]
        for (groupID, nt) in result.notes.enumerated() {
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
                                                             note: nt, tieGroupID: groupID))
                    pCur += p
                    gCur += p
                }
                curD = segEnd
            }
        }
        return byMeasure
    }

    private struct MSV: Hashable { var measure: Int, staff: Int, voice: Int }
    private struct TieKey: Hashable { var group: Int, pitch: Int, staff: Int, voice: Int }

    private static func chordRecords(_ segsByMeasure: [Int: [Segment]], layout: MeasureLayout) -> [MSV: [ChordRecord]] {
        var records: [MSV: [ChordRecord]] = [:]
        var emittedByGroup: [TieKey: [Segment]] = [:]
        for m in layout.firstMeasure...layout.lastMeasure {
            let (mStart, mEnd) = layout.bounds(m)
            let mLen = mEnd - mStart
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

    private static func xmlVoice(staff: Int, voice: Int) -> Int {
        staff == 1 ? (voice == 1 ? 1 : 2) : (voice == 1 ? 5 : 6)
    }

    private static func appendNote(_ parent: XMLNode, isRest: Bool, dur: Int, staff: Int, xmlVoice: Int,
                                   step: String = "C", alter: Int = 0, octave: Int = 4, isChord: Bool = false,
                                   tieStart: Bool = false, tieStop: Bool = false, beam: String? = nil) {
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
            let into = pythonModulo(pos, beatDivs)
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

    static func buildTree(_ result: ScoreResult) -> XMLNode {
        let layout = buildLayout(result)
        let records = chordRecords(splitNotes(result, layout: layout), layout: layout)
        let total = layout.totalDivs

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
        for m in layout.firstMeasure...layout.lastMeasure {
            let mLen = layout.length(m)
            let ts = layout.timeSignatures[m]!
            let beatDivs = max(1, pyRoundInt(ts.quartersPerBeat * Double(divisionsPerQuarter)))
            var attrs = [("number", String(m))]
            if m == 0 { attrs.append(("implicit", "yes")) }
            let mEl = part.add("measure", attrs)

            if m == layout.firstMeasure {
                let a = mEl.add("attributes")
                a.add("divisions", text: String(divisionsPerQuarter))
                let key = a.add("key")
                key.add("fifths", text: String(result.keyFifths))
                key.add("mode", text: result.keyMode)
                let time = a.add("time")
                time.add("beats", text: String(ts.numerator))
                time.add("beat-type", text: String(ts.denominator))
                a.add("staves", text: "2")
                let c1 = a.add("clef", [("number", "1")])
                c1.add("sign", text: "G")
                c1.add("line", text: "2")
                let c2 = a.add("clef", [("number", "2")])
                c2.add("sign", text: "F")
                c2.add("line", text: "4")

                let bpm = pyRoundInt(max(20.0, min(300.0, result.grid.tempoBPMMedian)))
                let direction = mEl.add("direction", [("placement", "above")])
                let met = direction.add("direction-type").add("metronome")
                met.add("beat-unit", text: "quarter")
                if ts.isCompound { met.add("beat-unit-dot") }
                met.add("per-minute", text: String(bpm))
                direction.add("staff", text: "1")
                direction.add("sound", [("tempo", String(pyRoundInt(Double(bpm) * ts.quartersPerBeat)))])
            } else if let prevTS, prevTS.numerator != ts.numerator || prevTS.denominator != ts.denominator {
                let time = mEl.add("attributes").add("time")
                time.add("beats", text: String(ts.numerator))
                time.add("beat-type", text: String(ts.denominator))
            }
            prevTS = ts

            var svOrder = [(1, 1)]
            if !(records[MSV(measure: m, staff: 1, voice: 2)] ?? []).isEmpty { svOrder.append((1, 2)) }
            svOrder.append((2, 1))
            if !(records[MSV(measure: m, staff: 2, voice: 2)] ?? []).isEmpty { svOrder.append((2, 2)) }

            for (svIndex, (staff, voice)) in svOrder.enumerated() {
                if svIndex > 0 { mEl.add("backup").add("duration", text: String(mLen)) }
                let xv = xmlVoice(staff: staff, voice: voice)
                let recs = records[MSV(measure: m, staff: staff, voice: voice)] ?? []
                var events: [(Int, String)] = []
                if staff == 2 && voice == 1, let evs = pedalEvents[m], !evs.isEmpty {
                    events = stableSorted(evs) { a, b in
                        let ka = (a.0, a.1 == "stop" ? 0 : 1), kb = (b.0, b.1 == "stop" ? 0 : 1)
                        return ka < kb
                    }
                }
                var p = 0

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
                                   tieStart: seg.tieStart, tieStop: seg.tieStop, beam: c == 0 ? beams[r] : nil)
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

    /// The complete `.musicxml` document (declaration, DOCTYPE, body, trailing newline).
    static func document(for result: ScoreResult) -> String {
        header + buildTree(result).serialized() + "\n"
    }
}
