//
//  ScoreCorrections.swift
//  PianoTranscriber
//
//  The user's corrections to a scored transcription: sections with pinned time signature, key,
//  beat scale and clefs, plus notes that start a bar. They are stored with the transcription and
//  anchored to recording time in seconds, never to bars, because re-scoring moves bars. The score,
//  PDF and MusicXML are always written from the notes plus these corrections.
//

import Foundation

/// A key signature as the scorer writes it.
struct ScoreKey: Codable, Hashable, Sendable {
    var fifths: Int
    /// "major" or "minor".
    var mode: String

    private static let majorTonics = ["C♭", "G♭", "D♭", "A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯"]
    private static let minorTonics = ["A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯", "G♯", "D♯", "A♯"]

    /// "B♭ major", "C♯ minor".
    var name: String {
        let i = max(-7, min(7, fifths)) + 7
        return mode == "minor" ? "\(Self.minorTonics[i]) minor" : "\(Self.majorTonics[i]) major"
    }

    /// Pitch class of the tonic (0 = C).
    var tonicPitchClass: Int {
        let majorTonic = pythonModulo(7 * fifths, 12)
        return mode == "minor" ? (majorTonic + 9) % 12 : majorTonic
    }

    /// Every key signature from seven flats to seven sharps, major and minor.
    static let all: [ScoreKey] = (-7...7).flatMap { [ScoreKey(fifths: $0, mode: "major"), ScoreKey(fifths: $0, mode: "minor")] }
}

/// The time signatures a section can be pinned to, with the pulse grouping the reconciler must use
/// for each (the written time signature is only honoured within a compatible grouping).
enum MetreChoice {
    static let labels = ["2/4", "3/4", "4/4", "2/2", "3/8", "6/8", "9/8", "12/8", "5/4", "6/4", "3/2"]

    /// Pulse grouping id (`ScorerVocab.pulseGroupingNames`) for a time signature label.
    static func grouping(for label: String) -> Int? {
        switch label {
        case "2/4", "2/2": 0
        case "3/4", "3/8", "3/2": 1
        case "4/4": 2
        case "6/8", "6/4": 3
        case "9/8": 4
        case "12/8": 5
        case "5/4": 7
        default: nil
        }
    }

    static func writtenTSID(for label: String) -> Int? {
        guard grouping(for: label) != nil, let id = ScorerVocab.writtenTSNames.firstIndex(of: label) else { return nil }
        return id
    }
}

/// Half-open runs of bars `[start, end)` with one value each.
enum BarRuns {
    /// `base` with every patch written over it; adjacent runs with equal values merge. Patches are
    /// clipped to the bars `base` covers. `base` must be contiguous from its first start.
    static func overlay<V: Equatable>(_ base: [(start: Int, end: Int, value: V)],
                                      _ patches: [(start: Int, end: Int, value: V)]) -> [(start: Int, end: Int, value: V)] {
        guard let first = base.first, let last = base.last, last.end > first.start else { return base }
        let lo = first.start, hi = last.end
        var values: [V] = []
        values.reserveCapacity(hi - lo)
        for run in base { values += Array(repeating: run.value, count: max(0, run.end - run.start)) }
        for patch in patches {
            let s = max(lo, patch.start), e = min(hi, patch.end)
            if e > s { for b in s..<e { values[b - lo] = patch.value } }
        }
        var out: [(start: Int, end: Int, value: V)] = []
        for (i, v) in values.enumerated() {
            if let prev = out.last, prev.value == v {
                out[out.count - 1].end = lo + i + 1
            } else {
                out.append((lo + i, lo + i + 1, v))
            }
        }
        return out
    }
}

extension BeatGrid {
    /// The bar (0-based, bar 0 is measure 1) a section stored at `seconds` starts at: the first bar
    /// whose bar line is no earlier than `seconds - ScoreCorrections.boundaryLeadSec` (0 for
    /// `seconds <= 0`; `downbeatsSec.count` when every bar line is earlier).
    ///
    /// This is the reconciler's own rule for a lock starting at that time (a bar takes a metre lock
    /// when its bar line is at or after the lock's start, see `ScoreCorrections.locks()`), so the
    /// bars shown for a section, the bars its locks govern and the bars its key covers are the same.
    /// The lead absorbs the small shifts of a bar line between one scoring and the next.
    func sectionStartBar(atSeconds seconds: Double) -> Int {
        guard seconds > 0 else { return 0 }
        let lines = downbeatsSec
        let target = seconds - ScoreCorrections.boundaryLeadSec
        var lo = 0, hi = lines.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if lines[mid] < target { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}

/// A key the user fixed for `[timeSec, endTimeSec)` (seconds in the scorer input's time frame; `nil`
/// runs to the end). Applied before Model 2's Pass 2 features and the pitch spelling.
struct KeyOverride: Sendable, Equatable {
    var timeSec: Double
    var endTimeSec: Double?
    var key: ScoreKey
}

/// What the user changed, as stored with a transcription.
struct ScoreCorrections: Codable, Equatable, Sendable {
    static let currentVersion = 1

    /// A section stored at time t covers the bars whose bar line is at or after `t - boundaryLeadSec`
    /// (see `BeatGrid.sectionStartBar(atSeconds:)`): a section start is a bar line of an earlier
    /// scoring, and bar lines move by a few hundredths of a second when the piece is scored again.
    /// Shorter than any bar.
    static let boundaryLeadSec = 0.15

    /// Where a lock for a section stored at `start` begins.
    static func lockTime(forStart start: Double) -> Double { start <= 0 ? 0 : start - boundaryLeadSec }

    enum Clef: String, Codable, Sendable, CaseIterable {
        case treble, bass

        var writerClef: MusicXMLWriter.Clef { self == .treble ? .treble : .bass }
        init(_ clef: MusicXMLWriter.Clef) { self = clef == .treble ? .treble : .bass }
        var name: String { self == .treble ? "Treble" : "Bass" }
    }

    /// Everything a section can pin; `nil` follows the model.
    struct Pins: Codable, Equatable, Sendable {
        var timeSignature: String?
        var key: ScoreKey?
        /// 0.5 halves the number of beats, 2 doubles it.
        var beatScale: Double?
        var rightHandClef: Clef?
        var leftHandClef: Clef?

        var isEmpty: Bool { self == Pins() }

        func clef(staff: Int) -> Clef? { staff == 1 ? rightHandClef : leftHandClef }
        mutating func setClef(_ clef: Clef?, staff: Int) {
            if staff == 1 { rightHandClef = clef } else { leftHandClef = clef }
        }
    }

    struct Section: Codable, Equatable, Sendable {
        /// Recording time in seconds where the section starts (0 for the first).
        var start: Double
        var pins = Pins()
    }

    enum DecodingFailure: Error, Equatable {
        /// Written by a newer version of the app.
        case unsupportedVersion(Int)
    }

    var version = ScoreCorrections.currentVersion
    /// Empty while the sections follow the model; otherwise every section in time order.
    var sections: [Section] = []
    /// Onsets (recording seconds) of notes the user said start a bar.
    var downbeats: [Double] = []

    init() {}

    /// True when nothing changes the score (the sections may still be split by hand).
    var changesScore: Bool { !downbeats.isEmpty || sections.contains { !$0.pins.isEmpty } }

    // MARK: Persistence

    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }

    /// Throws `DecodingFailure.unsupportedVersion` for corrections from a newer app, which this
    /// version must neither apply nor overwrite.
    static func decode(_ data: Data) throws -> ScoreCorrections {
        struct Header: Decodable { var version: Int }
        let header = try JSONDecoder().decode(Header.self, from: data)
        guard header.version <= currentVersion else { throw DecodingFailure.unsupportedVersion(header.version) }
        return try JSONDecoder().decode(ScoreCorrections.self, from: data)
    }

    /// True for corrections stored by a newer version of the app.
    static func isFromNewerVersion(_ data: Data) -> Bool {
        do {
            _ = try decode(data)
            return false
        } catch DecodingFailure.unsupportedVersion {
            return true
        } catch {
            return false
        }
    }

    // MARK: Engine mapping

    private func sectionEnd(_ i: Int) -> Double? { i + 1 < sections.count ? sections[i + 1].start : nil }

    /// Reconciler locks in recording time: a pinned time signature is a written-TS lock plus the
    /// grouping lock it needs over the section, a beat scale a tempo-scale lock, and every
    /// "bar starts here" a downbeat lock. Section locks begin `boundaryLeadSec` before the stored
    /// start, so they govern exactly the bars `ScoreSection.derive` shows for the section.
    func locks() -> [ReconcilerLock] {
        var out: [ReconcilerLock] = []
        for (i, s) in sections.enumerated() {
            let start = Self.lockTime(forStart: s.start)
            let end = sectionEnd(i).map(Self.lockTime(forStart:))
            if let end, end <= start { continue }
            if let label = s.pins.timeSignature, let g = MetreChoice.grouping(for: label), let ts = MetreChoice.writtenTSID(for: label) {
                out.append(ReconcilerLock(kind: .grouping(g), timeSec: start, endTimeSec: end))
                out.append(ReconcilerLock(kind: .writtenTS(ts), timeSec: start, endTimeSec: end))
            }
            if let scale = s.pins.beatScale {
                out.append(ReconcilerLock(kind: .tempoScale(scale), timeSec: start, endTimeSec: end))
            }
        }
        out += downbeats.sorted().map { ReconcilerLock(kind: .downbeat, timeSec: $0, endTimeSec: nil) }
        return out
    }

    /// Pinned keys over their sections' stored times; `keySegments(_:grid:trimOffsetSec:)` turns
    /// them into bars by the same rule as the sections shown.
    func keyOverrides() -> [KeyOverride] {
        sections.enumerated().compactMap { i, s in
            s.pins.key.map { KeyOverride(timeSec: s.start, endTimeSec: sectionEnd(i), key: $0) }
        }
    }

    /// The bars each key override covers on `grid` (whose times are the recording's minus
    /// `trimOffsetSec`). A section that covers no bar (its start and the next one's fall on the same
    /// bar line) gives nothing, as it shows no bars.
    static func keySegments(_ overrides: [KeyOverride], grid: BeatGrid, trimOffsetSec: Double = 0) -> [KeySegment] {
        overrides.compactMap { o in
            let startBar = o.timeSec <= 0 ? 0 : grid.sectionStartBar(atSeconds: o.timeSec - trimOffsetSec)
            let endBar = o.endTimeSec.map { grid.sectionStartBar(atSeconds: $0 - trimOffsetSec) } ?? Int.max
            return endBar > startBar ? KeySegment(startBar: startBar, endBar: endBar, fifths: o.key.fifths, mode: o.key.mode) : nil
        }
    }

    /// Explicit clef segments for each staff with a pinned clef: the estimated clefs, replaced by
    /// the pin over each pinned section (so automatic clef changes inside it go away).
    func clefSegments(sections derived: [ScoreSection],
                      autoClefs: [Int: [MusicXMLWriter.ClefSegment]]) -> [Int: [MusicXMLWriter.ClefSegment]]? {
        var out: [Int: [MusicXMLWriter.ClefSegment]] = [:]
        for staff in [1, 2] {
            let patches = derived.compactMap { s in s.pins.clef(staff: staff).map { (start: s.startBar, end: s.endBar, value: $0.writerClef) } }
            guard !patches.isEmpty, let auto = autoClefs[staff], !auto.isEmpty else { continue }
            let merged = BarRuns.overlay(auto.map { (start: $0.startBar, end: $0.endBar, value: $0.clef) }, patches)
            out[staff] = merged.map { MusicXMLWriter.ClefSegment(startBar: $0.start, endBar: $0.end, clef: $0.value) }
        }
        return out.isEmpty ? nil : out
    }

    // MARK: Edits

    /// Fixes the current sections in place, so later edits are anchored to them.
    private mutating func materialize(_ derived: [ScoreSection]) {
        guard sections.isEmpty else { return }
        sections = derived.map { Section(start: $0.index == 0 ? 0 : $0.startSec, pins: $0.pins) }
        if sections.isEmpty { sections = [Section(start: 0)] }
    }

    mutating func setPins(_ pins: Pins, section index: Int, derived: [ScoreSection]) {
        updatePins(section: index, derived: derived) { $0 = pins }
    }

    /// Changes the pins these corrections hold for the shown section `index` (which may differ from
    /// the shown section's pins while an earlier change is still being scored).
    mutating func updatePins(section index: Int, derived: [ScoreSection], _ change: (inout Pins) -> Void) {
        materialize(derived)
        guard let i = storedIndex(of: index, derived: derived) else { return }
        change(&sections[i].pins)
    }

    /// The pins these corrections hold for the shown section `index`.
    func pins(section index: Int, derived: [ScoreSection]) -> Pins? {
        guard !sections.isEmpty else { return derived.indices.contains(index) ? derived[index].pins : nil }
        return storedIndex(of: index, derived: derived).map { sections[$0].pins }
    }

    /// Starts a new section at `seconds` (a bar line); it keeps the pins of the section it splits.
    /// Returns false if a section already starts there.
    @discardableResult
    mutating func split(at seconds: Double, derived: [ScoreSection]) -> Bool {
        materialize(derived)
        guard seconds > 0, !sections.contains(where: { abs($0.start - seconds) < 1e-6 }) else { return false }
        let i = sections.lastIndex { $0.start < seconds } ?? 0
        sections.insert(Section(start: seconds, pins: sections[i].pins), at: i + 1)
        return true
    }

    /// Moves the start of section `index` (not the first) to `seconds`, between its neighbours.
    @discardableResult
    mutating func moveStart(ofSection index: Int, to seconds: Double, derived: [ScoreSection]) -> Bool {
        materialize(derived)
        guard index > 0, let i = storedIndex(of: index, derived: derived), i > 0 else { return false }
        let lower = sections[i - 1].start
        let upper = i + 1 < sections.count ? sections[i + 1].start : .infinity
        guard seconds > lower, seconds < upper else { return false }
        sections[i].start = seconds
        return true
    }

    /// Joins section `index` to the one before it. Where the two show different time signatures or
    /// keys, the earlier section's value is pinned over the joined range; the later section's own
    /// pins go away.
    mutating func mergeWithPrevious(section index: Int, derived: [ScoreSection]) {
        guard index > 0, index < derived.count else { return }
        let earlier = derived[index - 1], later = derived[index]
        materialize(derived)
        guard let i = storedIndex(of: index, derived: derived), let j = storedIndex(of: index - 1, derived: derived), j < i else { return }
        var pins = sections[j].pins
        if pins.timeSignature == nil && later.timeSignature != earlier.timeSignature {
            pins.timeSignature = earlier.timeSignature.description
        }
        if pins.key == nil && later.key != earlier.key {
            pins.key = earlier.key
        }
        sections[j].pins = pins
        // Also any section between them that covers no bars.
        sections.removeSubrange((j + 1)...i)
    }

    /// Back to what the model says for section `index`: no pins, and no "bar starts here" inside it.
    mutating func reset(section index: Int, derived: [ScoreSection]) {
        guard derived.indices.contains(index) else { return }
        downbeats.removeAll { derived[index].covers(seconds: $0) }
        guard !sections.isEmpty || !derived[index].pins.isEmpty else { return }
        materialize(derived)
        guard let i = storedIndex(of: index, derived: derived) else { return }
        sections[i].pins = Pins()
    }

    /// Asks for a bar line at the onset of a note. Returns false if one is already asked for there.
    @discardableResult
    mutating func addDownbeat(at seconds: Double) -> Bool {
        guard !downbeats.contains(where: { abs($0 - seconds) < 0.02 }) else { return false }
        downbeats.append(seconds)
        downbeats.sort()
        return true
    }

    /// The stored section a shown section stands for: the last one starting at or before its
    /// anchor (sections that cover no bars are not shown, so the indices can differ; and while an
    /// earlier change is still being scored these corrections can hold sections not shown yet).
    private func storedIndex(of derivedIndex: Int, derived: [ScoreSection]) -> Int? {
        guard derived.indices.contains(derivedIndex), !sections.isEmpty else { return nil }
        let anchor = derived[derivedIndex].startSec
        return sections.lastIndex { $0.start <= anchor + 1e-9 } ?? 0
    }
}

/// A section as shown: its bars in the current score and the values the score has there.
struct ScoreSection: Equatable, Sendable, Identifiable {
    var index: Int
    /// The anchor in recording seconds (0 for the first section).
    var startSec: Double
    /// 0-based half-open bars of the current score (bar 0 is measure 1; a pickup belongs to it).
    var startBar: Int
    var endBar: Int
    var timeSignature: TimeSignature
    var key: ScoreKey
    /// The estimated clef at the section's first bar, per staff (1 = right hand).
    var autoClefs: [Int: ScoreCorrections.Clef]
    var pins: ScoreCorrections.Pins
    /// The next section's anchor (nil for the last section).
    var endSec: Double? = nil
    /// How many "bar starts here" corrections fall in the section.
    var barStarts = 0

    var id: Int { index }
    /// Pins or bar starts the user set here ("Reset to auto" removes them).
    var hasCorrections: Bool { !pins.isEmpty || barStarts > 0 }

    /// Whether a time in the recording belongs to the section, by the rule that places its bars.
    func covers(seconds t: Double) -> Bool {
        let lead = ScoreCorrections.boundaryLeadSec
        let lower = index == 0 ? -Double.infinity : startSec - lead
        let upper = endSec.map { $0 - lead } ?? .infinity
        return t >= lower && t < upper
    }
    /// Measure numbers as printed.
    var firstMeasure: Int { startBar + 1 }
    var lastMeasure: Int { max(startBar + 1, endBar) }

    func clef(staff: Int) -> ScoreCorrections.Clef { pins.clef(staff: staff) ?? autoClefs[staff] ?? (staff == 1 ? .treble : .bass) }

    var barsLabel: String {
        firstMeasure == lastMeasure ? "Bar \(firstMeasure)" : "Bars \(firstMeasure)–\(lastMeasure)"
    }

    /// "Bars 25–40 · 12/8 · B♭ major".
    var label: String { "\(barsLabel) · \(timeSignature) · \(key.name)" }

    /// The sections of a scored piece: the stored ones, each starting at the bar
    /// `BeatGrid.sectionStartBar(atSeconds:)` gives (the bars its locks and key govern), or, with
    /// none stored, a section wherever the score's time signature or key changes. Tempo and clef
    /// changes do not start sections. A stored section that covers no bars (it and the next fall on
    /// the same bar line) is not shown: the later one has those bars, as it has for the locks and
    /// the key.
    static func derive(result: ScoreResult, corrections: ScoreCorrections,
                       autoClefs: [Int: [MusicXMLWriter.ClefSegment]]) -> [ScoreSection] {
        let grid = result.grid
        let lines = grid.downbeatsSec
        let totalBars = max(1, MusicXMLWriter.buildLayout(result).lastMeasure, lines.count)
        let tsRuns = grid.measureTimeSignatures
        let keyRuns = result.keySegments

        func timeSignature(atBar bar: Int) -> TimeSignature {
            tsRuns.first { $0.startBar <= bar && bar < $0.endBar }?.timeSignature ?? tsRuns.last?.timeSignature ?? grid.timeSignature
        }
        func key(atBar bar: Int) -> ScoreKey {
            let s = keyRuns.first { $0.startBar <= bar && bar < $0.endBar } ?? keyRuns.last
            return ScoreKey(fifths: s?.fifths ?? result.keyFifths, mode: s?.mode ?? result.keyMode)
        }
        func seconds(ofBar bar: Int) -> Double { bar < lines.count ? lines[bar] : (lines.last ?? 0) }

        var starts: [(sec: Double, bar: Int, pins: ScoreCorrections.Pins)] = []
        if corrections.sections.isEmpty {
            var bars: [Int] = [0]
            for bar in 1..<totalBars {
                if timeSignature(atBar: bar) != timeSignature(atBar: bar - 1) || key(atBar: bar) != key(atBar: bar - 1) {
                    bars.append(bar)
                }
            }
            starts = bars.map { ($0 == 0 ? 0 : seconds(ofBar: $0), $0, ScoreCorrections.Pins()) }
        } else {
            let bars = corrections.sections.enumerated().map { i, s in i == 0 ? 0 : min(totalBars, grid.sectionStartBar(atSeconds: s.start)) }
            for (i, s) in corrections.sections.enumerated() {
                let end = i + 1 < bars.count ? bars[i + 1] : totalBars
                guard end > bars[i] else { continue }
                starts.append((i == 0 ? 0 : s.start, bars[i], s.pins))
            }
            if starts.isEmpty { starts = [(0, 0, corrections.sections.last?.pins ?? .init())] }
        }

        let sections = starts.enumerated().map { i, s in
            let end = i + 1 < starts.count ? starts[i + 1].bar : totalBars
            var clefs: [Int: ScoreCorrections.Clef] = [:]
            for staff in [1, 2] {
                clefs[staff] = ScoreCorrections.Clef(MusicXMLWriter.Clef.forBar(
                    s.bar, default: MusicXMLWriter.Clef.defaultClef(staff: staff), segments: autoClefs[staff] ?? []))
            }
            return ScoreSection(index: i, startSec: s.sec, startBar: s.bar, endBar: end, timeSignature: timeSignature(atBar: s.bar),
                                key: key(atBar: s.bar), autoClefs: clefs, pins: s.pins,
                                endSec: i + 1 < starts.count ? starts[i + 1].sec : nil)
        }
        return sections.map { section in
            var section = section
            section.barStarts = corrections.downbeats.filter { section.covers(seconds: $0) }.count
            return section
        }
    }
}

/// What the models think about a stretch of the piece, for ordering the choices offered.
struct ScoreEvidence: Sendable {
    /// Model 1's written time signature probabilities, `tokens × ScorerVocab.numWrittenTS`, 25 Hz in
    /// the trimmed time frame.
    var writtenTSProbs: [Float]
    var tokens: Int
    var trimOffsetSec: Double
    /// The scorer's input notes in recording time.
    var notes: [ScorerNote]

    static let tokenRateHz = ScorerVocab.frameRateHz / Double(ScorerVocab.m1Stride)

    /// Mean Model 1 probability of each pinnable time signature over `[start, end)` seconds,
    /// normalised over those choices. Nil when the stretch has no frames.
    func timeSignatureProbabilities(from start: Double, to end: Double?) -> [String: Double]? {
        let nW = ScorerVocab.numWrittenTS
        guard tokens > 0, writtenTSProbs.count == tokens * nW else { return nil }
        func token(_ seconds: Double) -> Double { ((seconds - trimOffsetSec) * Self.tokenRateHz).clamped(-1, Double(tokens)) }
        let lo = max(0, min(tokens - 1, Int(token(start).rounded(.down))))
        let hi = max(lo + 1, min(tokens, end.map { Int(token($0).rounded(.up)) } ?? tokens))
        var acc = [Double](repeating: 0, count: nW)
        for t in lo..<hi { for k in 0..<nW { acc[k] += Double(writtenTSProbs[t * nW + k]) } }
        var out: [String: Double] = [:]
        for label in MetreChoice.labels {
            if let id = ScorerVocab.writtenTSNames.firstIndex(of: label) { out[label] = acc[id] }
        }
        let total = out.values.reduce(0, +)
        guard total > 0 else { return nil }
        return out.mapValues { $0 / total }
    }

    /// Correlation of the notes in `[start, end)` with each key's profile (as the scorer's key
    /// estimate weighs them), or nil without notes there.
    func keyScores(from start: Double, to end: Double?) -> [ScoreKey: Double]? {
        let inRange = notes.filter { $0.onset >= start && $0.onset < (end ?? .infinity) }
        guard let scores = KeyEstimation.profileCorrelations(inRange) else { return nil }
        var out: [ScoreKey: Double] = [:]
        for key in ScoreKey.all {
            out[key] = scores[(key.mode == "minor" ? 12 : 0) + key.tonicPitchClass]
        }
        return out
    }
}

private extension Double {
    func clamped(_ lo: Double, _ hi: Double) -> Double { Swift.min(hi, Swift.max(lo, self)) }
}
