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
    /// The bar (0-based, bar 0 is measure 1) whose bar line is closest to `seconds`; ties go to the
    /// earlier bar. Used to anchor a section start, stored in seconds, to the current bar lines.
    func nearestBar(toSeconds seconds: Double) -> Int {
        let lines = downbeatsSec
        guard !lines.isEmpty else { return 0 }
        var lo = 0, hi = lines.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if lines[mid] < seconds { lo = mid + 1 } else { hi = mid }
        }
        if lo == 0 { return 0 }
        if lo == lines.count { return lines.count - 1 }
        return seconds - lines[lo - 1] <= lines[lo] - seconds ? lo - 1 : lo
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

    // MARK: Engine mapping

    private func sectionEnd(_ i: Int) -> Double? { i + 1 < sections.count ? sections[i + 1].start : nil }

    /// Reconciler locks in recording time: a pinned time signature is a written-TS lock plus the
    /// grouping lock it needs over the section, a beat scale a tempo-scale lock, and every
    /// "bar starts here" a downbeat lock.
    func locks() -> [ReconcilerLock] {
        var out: [ReconcilerLock] = []
        for (i, s) in sections.enumerated() {
            let end = sectionEnd(i)
            if let label = s.pins.timeSignature, let g = MetreChoice.grouping(for: label), let ts = MetreChoice.writtenTSID(for: label) {
                out.append(ReconcilerLock(kind: .grouping(g), timeSec: s.start, endTimeSec: end))
                out.append(ReconcilerLock(kind: .writtenTS(ts), timeSec: s.start, endTimeSec: end))
            }
            if let scale = s.pins.beatScale {
                out.append(ReconcilerLock(kind: .tempoScale(scale), timeSec: s.start, endTimeSec: end))
            }
        }
        out += downbeats.sorted().map { ReconcilerLock(kind: .downbeat, timeSec: $0, endTimeSec: nil) }
        return out
    }

    func keyOverrides() -> [KeyOverride] {
        sections.enumerated().compactMap { i, s in
            s.pins.key.map { KeyOverride(timeSec: s.start, endTimeSec: sectionEnd(i), key: $0) }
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
        materialize(derived)
        guard let i = storedIndex(of: index, derived: derived) else { return }
        sections[i].pins = pins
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
        guard let i = storedIndex(of: index, derived: derived), i > 0 else { return }
        var pins = sections[i - 1].pins
        if pins.timeSignature == nil && later.timeSignature != earlier.timeSignature {
            pins.timeSignature = earlier.timeSignature.description
        }
        if pins.key == nil && later.key != earlier.key {
            pins.key = earlier.key
        }
        sections[i - 1].pins = pins
        sections.remove(at: i)
    }

    mutating func reset(section index: Int, derived: [ScoreSection]) {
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

    /// The stored section a derived section stands for (derived sections that collapse onto the
    /// same bar are not shown, so the indices can differ).
    private func storedIndex(of derivedIndex: Int, derived: [ScoreSection]) -> Int? {
        guard derivedIndex < derived.count else { return nil }
        let start = derivedIndex == 0 ? 0 : derived[derivedIndex].startSec
        return sections.firstIndex { abs($0.start - start) < 1e-9 } ?? (derivedIndex == 0 ? 0 : nil)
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

    var id: Int { index }
    /// Measure numbers as printed.
    var firstMeasure: Int { startBar + 1 }
    var lastMeasure: Int { max(startBar + 1, endBar) }

    func clef(staff: Int) -> ScoreCorrections.Clef { pins.clef(staff: staff) ?? autoClefs[staff] ?? (staff == 1 ? .treble : .bass) }

    var barsLabel: String {
        firstMeasure == lastMeasure ? "Bar \(firstMeasure)" : "Bars \(firstMeasure)–\(lastMeasure)"
    }

    /// "Bars 25–40 · 12/8 · B♭ major".
    var label: String { "\(barsLabel) · \(timeSignature) · \(key.name)" }

    /// The sections of a scored piece: the stored ones anchored to the nearest bar line, or, with
    /// none stored, a section wherever the score's time signature or key changes. Tempo and clef
    /// changes do not start sections.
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
            for (i, s) in corrections.sections.enumerated() {
                let bar = i == 0 ? 0 : grid.nearestBar(toSeconds: s.start)
                if let last = starts.last, bar <= last.bar { continue }
                if bar >= totalBars { continue }
                starts.append((i == 0 ? 0 : s.start, bar, s.pins))
            }
            if starts.isEmpty { starts = [(0, 0, corrections.sections.first?.pins ?? .init())] }
        }

        return starts.enumerated().map { i, s in
            let end = i + 1 < starts.count ? starts[i + 1].bar : totalBars
            var clefs: [Int: ScoreCorrections.Clef] = [:]
            for staff in [1, 2] {
                clefs[staff] = ScoreCorrections.Clef(MusicXMLWriter.Clef.forBar(
                    s.bar, default: MusicXMLWriter.Clef.defaultClef(staff: staff), segments: autoClefs[staff] ?? []))
            }
            return ScoreSection(index: i, startSec: s.sec, startBar: s.bar, endBar: end, timeSignature: timeSignature(atBar: s.bar),
                                key: key(atBar: s.bar), autoClefs: clefs, pins: s.pins)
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
