//
//  ScoreCorrections.swift
//  PianoTranscriber
//
//  The user's corrections to a scored transcription: sections with pinned time signature, key,
//  beat scale and clefs, plus notes that start a bar. They are stored with the transcription and
//  anchored to recording time in seconds, never to bars, because re-scoring moves bars. The score,
//  PDF and MusicXML are always written from the notes plus these corrections.
//
//  midi-to-score's engine applies them all, as its user locks (`engineLocks()`).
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

    /// Pitch class of the tonic (0 is C).
    var tonicPitchClass: Int { (((fifths * 7) % 12) + 12 + (mode == "minor" ? 9 : 0)) % 12 }

    /// Every key signature from seven flats to seven sharps, major and minor.
    static let all: [ScoreKey] = (-7...7).flatMap { [ScoreKey(fifths: $0, mode: "major"), ScoreKey(fifths: $0, mode: "minor")] }
}

extension ScoreKey {
    /// How a key sounds: the weight of each pitch class above its tonic (Temperley's profiles).
    private static let majorProfile: [Double] = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
    private static let minorProfile: [Double] = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]

    /// Every key, the best match for `notes` first (the correlation of the pitch classes, by how
    /// often they are played, with the key's profile); equal ones by the fewest sharps or flats.
    /// Only orders the choices offered: the engine decides the score's keys.
    static func ranked(for notes: [EngineScore.Note]) -> [ScoreKey] {
        var weights = [Double](repeating: 0, count: 12)
        // The bass says more about the key.
        for n in notes { weights[((n.pitch % 12) + 12) % 12] += n.pitch < 52 ? 1.25 : 1 }
        let mean = weights.reduce(0, +) / 12
        func fit(_ key: ScoreKey) -> Double {
            let profile = key.mode == "minor" ? minorProfile : majorProfile
            let centre = profile.reduce(0, +) / 12
            let norm = profile.reduce(0) { $0 + ($1 - centre) * ($1 - centre) }.squareRoot()
            return (0..<12).reduce(0) { $0 + (weights[($1 + key.tonicPitchClass) % 12] - mean) * (profile[$1] - centre) } / norm
        }
        return all.enumerated().map { (offset: $0.offset, key: $0.element, fit: fit($0.element)) }.sorted { a, b in
            if a.fit != b.fit { return a.fit > b.fit }
            if abs(a.key.fifths) != abs(b.key.fifths) { return abs(a.key.fifths) < abs(b.key.fifths) }
            return a.offset < b.offset
        }.map(\.key)
    }
}

/// The time signatures a section can be pinned to, with the pulse grouping the engine must use for
/// each (the written time signature is only honoured within a compatible grouping). Ids are the
/// engine's vocabularies (`crates/score-domain/src/vocabulary.rs`).
enum MetreChoice {
    /// The picker's choices. A section can also hold (and keep, merged) any other written time
    /// signature the engine has a lock for.
    static let labels = ["2/4", "3/4", "4/4", "2/2", "3/8", "6/8", "9/8", "12/8", "5/4", "6/4", "3/2"]

    /// The engine's written time signatures, by id.
    static let writtenTSNames = ["4/4", "3/4", "2/4", "6/8", "2/2", "12/8", "3/8", "9/8", "12/16", "3/2", "6/4", "5/4",
                                 "5/8", "24/16", "4/8", "4/2", "6/16", "other"]

    /// Pulse grouping id (the engine's `PULSE_GROUPING_NAMES`) for a written time signature: one
    /// whose `compatible_written_ts_ids` list has it (every written time signature but "other").
    static func grouping(for label: String) -> Int? {
        switch label {
        case "2/4", "2/2": 0
        case "3/4", "3/8", "3/2": 1
        case "4/4", "4/8", "4/2": 2
        case "6/8", "6/4", "6/16": 3
        case "9/8": 4
        case "12/8", "12/16": 5
        case "5/4", "5/8": 7
        case "24/16": 8
        default: nil
        }
    }

    /// `probabilities` of the picker's choices alone, adding up to 1 (empty if they have none).
    static func normalised(_ probabilities: [String: Double]) -> [String: Double] {
        let offered = probabilities.filter { labels.contains($0.key) }
        let total = offered.values.reduce(0, +)
        return total > 0 ? offered.mapValues { $0 / total } : [:]
    }

    static func writtenTSID(for label: String) -> Int? {
        guard grouping(for: label) != nil, let id = writtenTSNames.firstIndex(of: label) else { return nil }
        return id
    }
}

/// Where stored sections start among a scoring's bars.
enum SectionBars {
    /// The bar (0-based, bar 0 is measure 1) a section stored at `seconds` starts at, given the
    /// recording seconds of each bar line (`lines[b]` starts bar b): the first bar whose bar line is
    /// no earlier than `seconds - ScoreCorrections.boundaryLeadSec` (0 for `seconds <= 0`;
    /// `lines.count` when every bar line is earlier).
    ///
    /// This is the engine's own rule for a lock starting at that time (a bar takes a metre lock
    /// when its bar line is at or after the lock's start, see `ScoreCorrections.engineLocks()`), so
    /// the bars shown for a section and the bars its locks govern are the same. The lead absorbs
    /// the small shifts of a bar line between one scoring and the next.
    static func startBar(atSeconds seconds: Double, lines: [Double]) -> Int {
        guard seconds > 0 else { return 0 }
        let target = seconds - ScoreCorrections.boundaryLeadSec
        var lo = 0, hi = lines.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if lines[mid] < target { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}

/// What the user changed, as stored with a transcription.
struct ScoreCorrections: Codable, Equatable, Sendable {
    static let currentVersion = 1

    /// A section stored at time t covers the bars whose bar line is at or after `t - boundaryLeadSec`
    /// (see `SectionBars.startBar(atSeconds:lines:)`): a section start is a bar line of an earlier
    /// scoring, and bar lines move by a few hundredths of a second when the piece is scored again.
    /// Shorter than any bar.
    static let boundaryLeadSec = 0.15

    /// Where a lock for a section stored at `start` begins.
    static func lockTime(forStart start: Double) -> Double { start <= 0 ? 0 : start - boundaryLeadSec }

    enum Clef: String, Codable, Sendable, CaseIterable {
        case treble, bass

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

        /// Staff 1 is the right hand's, 2 the left hand's.
        func clef(staff: Int) -> Clef? { staff == 1 ? rightHandClef : leftHandClef }
        mutating func setClef(_ clef: Clef?, staff: Int) {
            if staff == 1 { rightHandClef = clef } else { leftHandClef = clef }
        }

        /// How many of the settings are pinned.
        fileprivate var count: Int {
            [timeSignature != nil, key != nil, beatScale != nil, rightHandClef != nil, leftHandClef != nil].filter { $0 }.count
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

    /// The engine's locks in recording time: a pinned time signature is a written-TS lock plus the
    /// grouping lock it needs over the section, a beat scale a tempo-scale lock, a key and each
    /// clef a lock of its own (they change only how the bars are written), and every "bar starts
    /// here" a downbeat lock; plus a bar line at each edge of a section whose pins place
    /// bars (`edgeLocks()`). Section locks begin `boundaryLeadSec` before the stored start, so they
    /// govern exactly the bars `ScoreSection.derive` shows for the section. Sections with a start
    /// that is not a finite time after the previous one's are skipped.
    func engineLocks() -> [EngineLock] {
        var out = sectionLocks().locks
        let bars = Set(downbeats.filter(Self.isTime)).union(edgeLocks())
        out += bars.sorted().map { EngineLock(kind: .downbeat, time: $0) }
        return out
    }

    /// Corrections `engineLocks()` can't send: a time signature or key the engine has no lock for, a
    /// beat scale that isn't a positive number, a pin on a section whose start isn't a time after the
    /// previous section's, or a bar start that isn't a time (stored by hand or by another version).
    var unsentPinCount: Int { sectionLocks().unsent + downbeats.filter { !Self.isTime($0) }.count }

    private static func isTime(_ seconds: Double) -> Bool { seconds.isFinite && seconds >= 0 }

    /// Whether section `i`'s locks have a span: its start is a time after the previous section's,
    /// and the next section starts after it.
    private func hasSpan(_ i: Int) -> Bool {
        let s = sections[i]
        guard Self.isTime(s.start) else { return false }
        let start = Self.lockTime(forStart: s.start)
        if i > 0, !(start > Self.lockTime(forStart: sections[i - 1].start)) { return false }
        if let end = sectionEnd(i).map(Self.lockTime(forStart:)), !(end > start) { return false }
        return true
    }

    /// Whether a section's pins change where its bar lines fall (a time signature or a beat scale
    /// the engine is sent).
    private static func pinsBars(_ pins: Pins) -> Bool {
        pins.timeSignature.map { MetreChoice.writtenTSID(for: $0) != nil } ?? false
            || pins.beatScale.map { $0.isFinite && $0 > 0 } ?? false
    }

    /// `placesBars`: the sections among `locks` whose pins change where bar lines fall.
    private func sectionLocks() -> (locks: [EngineLock], unsent: Int, placesBars: Set<Int>) {
        var out: [EngineLock] = []
        var placesBars: Set<Int> = []
        var unsent = 0
        /// Where the spans sent so far end. Spans can only overlap when the sections are out of
        /// order, and the engine refuses keys or clefs that disagree where they do.
        var covered = 0.0
        for (i, s) in sections.enumerated() where !s.pins.isEmpty {
            let start = Self.lockTime(forStart: s.start)
            guard hasSpan(i), start >= covered else { unsent += s.pins.count; continue }
            let end = sectionEnd(i).map(Self.lockTime(forStart:))
            covered = end ?? .infinity
            if Self.pinsBars(s.pins) { placesBars.insert(i) }
            if let label = s.pins.timeSignature {
                if let g = MetreChoice.grouping(for: label), let ts = MetreChoice.writtenTSID(for: label) {
                    out.append(EngineLock(kind: .grouping, time: start, end: end, value: .int(Int32(g))))
                    out.append(EngineLock(kind: .writtenTS, time: start, end: end, value: .int(Int32(ts))))
                } else {
                    unsent += 1
                }
            }
            if let scale = s.pins.beatScale {
                if scale.isFinite, scale > 0 {
                    out.append(EngineLock(kind: .tempoScale, time: start, end: end, value: .float(scale)))
                } else {
                    unsent += 1
                }
            }
            if let key = s.pins.key {
                if ScoreKey.all.contains(key) {
                    out.append(EngineLock(kind: key.mode == "minor" ? .keyMinor : .keyMajor, time: start, end: end,
                                          value: .int(Int32(key.fifths))))
                } else {
                    unsent += 1
                }
            }
            for staff in [1, 2] {
                guard let clef = s.pins.clef(staff: staff) else { continue }
                out.append(EngineLock(kind: clef == .treble ? .clefTreble : .clefBass, time: start, end: end, value: .int(Int32(staff))))
            }
        }
        return (out, unsent, placesBars)
    }

    /// Bar lines at both edges of each section whose pins place bars. Without them the engine is
    /// free to keep the bar phase it has on either side, so the section's first or last bar can
    /// straddle the edge: re-barring an odd number of 2/4 bars as 4/4 printed the next section's
    /// first bar inside the last 4/4 bar. With them every bar of the section is its own, and a bar
    /// the beats leave short (or long) is written with its own time signature.
    func edgeLocks() -> [Double] {
        var times: [Double] = []
        let placesBars = sectionLocks().placesBars
        for (i, s) in sections.enumerated() where i > 0 {
            // Only between two sections with spans (a start that shows no bars, on the next
            // section's bar line, or out of order is not an edge), one of whose pins are sent.
            guard s.start > 0, hasSpan(i), hasSpan(i - 1), placesBars.contains(i) || placesBars.contains(i - 1) else { continue }
            // A bar start the user marked on the edge is that bar line (at the note they tapped).
            if downbeats.contains(where: { abs($0 - s.start) < 0.02 }) { continue }
            times.append(s.start)
        }
        return times
    }

    // MARK: Edits
    //
    // Every edit takes the sections as shown (`derived`, from these corrections) and acts on them
    // index for index: the automatic sections become stored ones, and stored sections that show
    // no bars are dropped first (on a bar line the later section wins, for the score too).

    private mutating func alignToShown(_ derived: [ScoreSection]) {
        if sections.isEmpty {
            sections = derived.map { Section(start: $0.index == 0 ? 0 : $0.startSec, pins: $0.pins) }
        } else {
            let stored = sections
            sections = derived.compactMap { shown in
                guard let i = shown.storedIndex, stored.indices.contains(i) else { return nil }
                var section = stored[i]
                if shown.index == 0 { section.start = 0 }
                return section
            }
        }
        if sections.isEmpty { sections = [Section(start: 0)] }
    }

    mutating func setPins(_ pins: Pins, section index: Int, derived: [ScoreSection]) {
        updatePins(section: index, derived: derived) { $0 = pins }
    }

    /// Changes the pins of the shown section `index`.
    mutating func updatePins(section index: Int, derived: [ScoreSection], _ change: (inout Pins) -> Void) {
        guard derived.indices.contains(index) else { return }
        alignToShown(derived)
        change(&sections[index].pins)
    }

    /// Starts a new section at `seconds` (a bar line); it keeps the pins of the section it splits.
    /// Returns false if a section already starts there.
    @discardableResult
    mutating func split(at seconds: Double, derived: [ScoreSection]) -> Bool {
        alignToShown(derived)
        guard seconds > 0, !sections.contains(where: { abs($0.start - seconds) < 1e-6 }) else { return false }
        let i = sections.lastIndex { $0.start < seconds } ?? 0
        sections.insert(Section(start: seconds, pins: sections[i].pins), at: i + 1)
        return true
    }

    /// Moves the start of shown section `index` (not the first) to `seconds`, between its shown
    /// neighbours.
    @discardableResult
    mutating func moveStart(ofSection index: Int, to seconds: Double, derived: [ScoreSection]) -> Bool {
        guard index > 0, derived.indices.contains(index) else { return false }
        alignToShown(derived)
        let lower = sections[index - 1].start
        let upper = index + 1 < sections.count ? sections[index + 1].start : .infinity
        guard seconds > lower, seconds < upper else { return false }
        sections[index].start = seconds
        return true
    }

    /// Joins section `index` to the one before it. Where the two show different time signatures or
    /// keys, the earlier section's is pinned over the joined range; the later section's own pins go
    /// away.
    mutating func mergeWithPrevious(section index: Int, derived: [ScoreSection]) {
        guard index > 0, index < derived.count else { return }
        let earlier = derived[index - 1], later = derived[index]
        alignToShown(derived)
        var pins = sections[index - 1].pins
        // Keeps the earlier section's time signature across the merged bars, when it is one the
        // engine can be asked for (not "other").
        if pins.timeSignature == nil && later.timeSignature != earlier.timeSignature,
           MetreChoice.grouping(for: earlier.timeSignature) != nil {
            pins.timeSignature = earlier.timeSignature
        }
        if pins.key == nil && later.key != earlier.key { pins.key = earlier.key }
        sections[index - 1].pins = pins
        sections.remove(at: index)
    }

    /// Back to what the model says for section `index`: no pins, and no "bar starts here" inside it.
    mutating func reset(section index: Int, derived: [ScoreSection]) {
        guard derived.indices.contains(index) else { return }
        downbeats.removeAll { derived[index].covers(seconds: $0) }
        guard !derived[index].pins.isEmpty else { return }
        alignToShown(derived)
        sections[index].pins = Pins()
    }

    /// Asks for a bar line at the onset of a note. Returns false if one is already asked for there.
    @discardableResult
    mutating func addDownbeat(at seconds: Double) -> Bool {
        guard !downbeats.contains(where: { abs($0 - seconds) < 0.02 }) else { return false }
        downbeats.append(seconds)
        downbeats.sort()
        return true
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
    /// "3/4", as printed at the section's first bar.
    var timeSignature: String
    var key: ScoreKey
    var pins: ScoreCorrections.Pins
    /// The stored section shown here (nil for an automatic section).
    var storedIndex: Int? = nil
    /// The next section's anchor (nil for the last section).
    var endSec: Double? = nil
    /// How many "bar starts here" corrections fall in the section.
    var barStarts = 0
    /// The clefs its first bar is written in, by staff.
    var clefs: [Int: ScoreCorrections.Clef] = [:]
    /// The networks' probability of each time signature the picker offers, over the section
    /// (they add up to 1). Empty when unknown.
    var timeSignatureProbabilities: [String: Double] = [:]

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

    func clef(staff: Int) -> ScoreCorrections.Clef { clefs[staff] ?? (staff == 1 ? .treble : .bass) }

    /// Measure numbers as printed.
    var firstMeasure: Int { startBar + 1 }
    var lastMeasure: Int { max(startBar + 1, endBar) }

    var barsLabel: String {
        firstMeasure == lastMeasure ? "Bar \(firstMeasure)" : "Bars \(firstMeasure)–\(lastMeasure)"
    }

    /// "Bars 25–40 · 12/8 · B♭ major".
    var label: String { "\(barsLabel) · \(timeSignature) · \(key.name)" }

    /// The sections of a scored piece: the stored ones, each starting at the bar
    /// `SectionBars.startBar(atSeconds:lines:)` gives (the bars its locks govern), or, with none
    /// stored, a section wherever the score's time signature or key changes. Tempo and clef changes
    /// do not start sections. A stored section that covers no bars (it and the next fall on the same
    /// bar line) is not shown: the later one has those bars, as it has for the locks. `bars` are the
    /// measures of the sheet Adjust shows (every note, repeats written out) and `layout` how it is
    /// written; `metre` gives the networks' probability of each time signature in a time range.
    static func derive(score: EngineScore, bars: ScoreBars, corrections: ScoreCorrections, layout: EngineLayout? = nil,
                       metre: (_ start: Double, _ end: Double) -> [String: Double] = { _, _ in [:] }) -> [ScoreSection] {
        let full = bars.bars.filter { !$0.isPickup }
        let lines = full.map(\.start)
        let totalBars = max(1, full.count)
        let keyRuns = score.metadata.keySegments
        let fallbackKey = ScoreKey(fifths: score.score?.keyFifths ?? 0, mode: score.score?.keyMode ?? "major")

        // A section's metre is the engine's nominal one: an irregular bar (a lead-in, a bar cut
        // short where a metre is pinned) prints its own time signature but changes no section.
        let nominal = Dictionary(score.metadata.measureMap.map { ($0.measure, $0.nominalTimeSignature) }, uniquingKeysWith: { a, _ in a })
        func timeSignature(atBar bar: Int) -> String {
            guard let b = full.indices.contains(bar) ? full[bar] : full.last else { return "4/4" }
            return nominal[b.number] ?? b.timeSignatureLabel
        }
        func key(atBar bar: Int) -> ScoreKey {
            guard let s = keyRuns.first(where: { $0.startBar <= bar && bar < $0.endBar }) ?? keyRuns.last else { return fallbackKey }
            return ScoreKey(fifths: s.fifths, mode: s.mode)
        }
        func seconds(ofBar bar: Int) -> Double { bar < lines.count ? lines[bar] : (lines.last ?? 0) }

        var starts: [(sec: Double, bar: Int, pins: ScoreCorrections.Pins, stored: Int?)] = []
        if corrections.sections.isEmpty {
            var startBars: [Int] = [0]
            for bar in 1..<totalBars where timeSignature(atBar: bar) != timeSignature(atBar: bar - 1) || key(atBar: bar) != key(atBar: bar - 1) {
                startBars.append(bar)
            }
            starts = startBars.map { ($0 == 0 ? 0 : seconds(ofBar: $0), $0, ScoreCorrections.Pins(), nil) }
        } else {
            let startBars = corrections.sections.enumerated().map { i, s in
                i == 0 ? 0 : min(totalBars, SectionBars.startBar(atSeconds: s.start, lines: lines))
            }
            for (i, s) in corrections.sections.enumerated() {
                let end = i + 1 < startBars.count ? startBars[i + 1] : totalBars
                guard end > startBars[i] else { continue }
                starts.append((i == 0 ? 0 : s.start, startBars[i], s.pins, i))
            }
            if starts.isEmpty {
                let last = corrections.sections.count - 1
                starts = [(0, 0, corrections.sections[last].pins, last)]
            }
        }

        let clefs = Dictionary((layout?.printedMeasures ?? []).map { ($0.sourceMeasure, $0.clefs) }, uniquingKeysWith: { a, _ in a })
        return starts.enumerated().map { i, s in
            var section = ScoreSection(index: i, startSec: s.sec, startBar: s.bar, endBar: i + 1 < starts.count ? starts[i + 1].bar : totalBars,
                                       timeSignature: timeSignature(atBar: s.bar), key: key(atBar: s.bar), pins: s.pins,
                                       storedIndex: s.stored, endSec: i + 1 < starts.count ? starts[i + 1].sec : nil)
            section.barStarts = corrections.downbeats.filter { section.covers(seconds: $0) }.count
            for (staff, name) in zip([1, 2], clefs[section.firstMeasure] ?? []) {
                section.clefs[staff] = ScoreCorrections.Clef(rawValue: name)
            }
            // Over the bars it shows, a pickup with the first.
            let start = s.bar == 0 ? 0 : seconds(ofBar: s.bar)
            let end = section.endBar < lines.count ? lines[section.endBar] : (full.last?.end ?? 0)
            if end > start { section.timeSignatureProbabilities = MetreChoice.normalised(metre(start, end)) }
            return section
        }
    }
}
