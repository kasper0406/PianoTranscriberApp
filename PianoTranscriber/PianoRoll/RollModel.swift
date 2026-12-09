//
//  RollModel.swift
//  PianoTranscriber
//
//  The notes and pedal of one transcription, prepared once for drawing: sorted by onset, with
//  indexes for fast "what is visible between t0 and t1" queries (key down, and still ringing),
//  the pitch range, a density summary for the scrubber, the loudness contour and score-style
//  dynamics of the whole piece, and a left/right-hand guess per note.
//

import Foundation

/// Which hand probably played a note. A heuristic (see `RollModel.assignHands`); it only picks a hue.
enum RollHand: Int, Sendable {
    case left = 0
    case right = 1
}

struct RollNote: Equatable, Sendable {
    var onset: Double
    var offset: Double
    /// MIDI note number (21…108).
    var key: Int
    /// MIDI velocity (1…127).
    var velocity: Int
    var hand: RollHand
    /// When the string stops sounding: the key release, or later while the sustain pedal holds it
    /// (bounded by the string's decay). Used by designs that draw the sound rather than the key.
    var release: Double

    var duration: Double { max(0, offset - onset) }

    /// The pedal holds the string noticeably beyond the key release.
    var isHeldByPedal: Bool { release > offset + 0.05 }

    func isSounding(at time: Double) -> Bool { onset <= time && time < offset }

    /// For VoiceOver: "C4, mezzo forte, possibly right hand".
    var spokenDescription: String {
        let hand = self.hand == .right ? String(localized: "possibly right hand") : String(localized: "possibly left hand")
        return "\(PianoKeys.name(key)), \(RollDynamic(velocity: velocity).spokenName), \(hand)"
    }
}

/// Which note VoiceOver's "next note" / "previous note" lands on. Notes are in onset order, so
/// the notes of a chord are visited one after the other.
enum RollNoteNavigation {
    /// How close to its onset the position must be for a note to still count as the current one.
    static let tolerance = 0.02

    /// `current` if it still names the note the roll is at (paused at its onset), else nil.
    static func validated(_ current: Int?, in model: RollModel, position: Double, isPlaying: Bool) -> Int? {
        guard let current, !isPlaying, model.notes.indices.contains(current),
              abs(model.notes[current].onset - position) <= tolerance else { return nil }
        return current
    }

    static func next(in model: RollModel, current: Int?, position: Double) -> Int? {
        let index = current.map { $0 + 1 } ?? model.firstIndex(onsetAtOrAfter: position + tolerance)
        return model.notes.indices.contains(index) ? index : nil
    }

    static func previous(in model: RollModel, current: Int?, position: Double) -> Int? {
        let index = current.map { $0 - 1 } ?? model.firstIndex(onsetAtOrAfter: position - tolerance) - 1
        return model.notes.indices.contains(index) ? index : nil
    }
}

/// A score-style dynamic marking. Thresholds follow the prototype's `dynOf`.
enum RollDynamic: Int, CaseIterable, Comparable, Sendable {
    case pianissimo, piano, mezzoPiano, mezzoForte, forte, fortissimo

    /// The marking for a MIDI velocity: pp < 36 ≤ p < 52 ≤ mp < 68 ≤ mf < 84 ≤ f < 100 ≤ ff.
    init(velocity: Int) {
        switch velocity {
        case ..<36: self = .pianissimo
        case ..<52: self = .piano
        case ..<68: self = .mezzoPiano
        case ..<84: self = .mezzoForte
        case ..<100: self = .forte
        default: self = .fortissimo
        }
    }

    /// `pp`, `p`, `mp`, `mf`, `f`, `ff`.
    var marking: String {
        switch self {
        case .pianissimo: "pp"
        case .piano: "p"
        case .mezzoPiano: "mp"
        case .mezzoForte: "mf"
        case .forte: "f"
        case .fortissimo: "ff"
        }
    }

    /// For VoiceOver ("mezzo forte").
    var spokenName: String {
        switch self {
        case .pianissimo: String(localized: "pianissimo")
        case .piano: String(localized: "piano")
        case .mezzoPiano: String(localized: "mezzo piano")
        case .mezzoForte: String(localized: "mezzo forte")
        case .forte: String(localized: "forte")
        case .fortissimo: String(localized: "fortissimo")
        }
    }

    static func < (lhs: RollDynamic, rhs: RollDynamic) -> Bool { lhs.rawValue < rhs.rawValue }
}

/// Where the score-style dynamic changes.
struct RollDynamicMark: Equatable, Sendable {
    var time: Double
    var dynamic: RollDynamic
}

/// Loudness of the whole piece in fixed bins (the Ribbon's top strip): every note contributes
/// `(velocity / 127)²` decaying with its string (`RollModel.decayTime`), until it stops ringing,
/// at 60 % once its key is up; smoothed 1-2-1, square-rooted and normalised to 0…1.
struct RollLoudness: Equatable, Sendable {
    static let binDuration = 0.1
    var values: [Float]

    /// The loudest value in the bins overlapping `[start, end]`.
    func maximum(from start: Double, to end: Double) -> Float {
        guard !values.isEmpty else { return 0 }
        let first = max(0, Int((start / Self.binDuration).rounded(.down)))
        let last = min(values.count - 1, Int((end / Self.binDuration).rounded(.up)))
        guard first <= last else { return 0 }
        var result: Float = 0
        for index in first...last { result = max(result, values[index]) }
        return result
    }
}

/// Finds the intervals `[start, end)` overlapping a time window without scanning expired ones.
///
/// Intervals are sorted by start. For each bucket boundary `b · bucketDuration`, the intervals
/// that start before it and end after it ("crossers") are listed separately; a query from
/// `start` takes the crossers of the boundary at or before `start` that are still open, then
/// binary-searches the intervals starting inside the window. One very long note therefore costs
/// one entry per boundary it crosses, not a rescan of every attack since it began.
struct RollIntervalIndex: Sendable {
    static let bucketDuration = 1.0

    private let starts: [Double]
    private let ends: [Double]
    /// `crossers[crossingStart[b]..<crossingStart[b + 1]]`: intervals open across boundary `b`, in start order.
    private let crossingStart: [Int]
    private let crossers: [Int]

    init(starts: [Double], ends: [Double]) {
        precondition(starts.count == ends.count)
        self.starts = starts
        self.ends = ends
        let lastEnd = ends.max() ?? 0
        let boundaryCount = max(0, Int((lastEnd / Self.bucketDuration).rounded(.down)) + 1)
        var counts = [Int](repeating: 0, count: boundaryCount + 1)
        for (start, end) in zip(starts, ends) {
            for boundary in Self.boundaries(start: start, end: end, count: boundaryCount) { counts[boundary + 1] += 1 }
        }
        for b in 0..<boundaryCount { counts[b + 1] += counts[b] }
        var fill = counts
        var crossers = [Int](repeating: 0, count: counts.last ?? 0)
        for index in starts.indices {
            for boundary in Self.boundaries(start: starts[index], end: ends[index], count: boundaryCount) {
                crossers[fill[boundary]] = index
                fill[boundary] += 1
            }
        }
        crossingStart = counts
        self.crossers = crossers
    }

    /// Boundaries `b` with `start < b · bucket < end` (open across the boundary).
    private static func boundaries(start: Double, end: Double, count: Int) -> Range<Int> {
        guard end > start, count > 0 else { return 0..<0 }
        let first = max(0, Int((start / bucketDuration).rounded(.down)) + 1)
        let last = min(count - 1, Int((end / bucketDuration).rounded(.up)) - 1)
        return first <= last ? first..<(last + 1) : 0..<0
    }

    /// Calls `body` with the index of every interval overlapping `[start, end)` (start < end of
    /// the window, end > start of the window), in start order. Allocation-free.
    func forEach(from start: Double, to end: Double, _ body: (Int) -> Void) {
        let upper = RollModel.lowerBound(starts, end)
        guard upper > 0 else { return }
        var lowerTime = 0.0
        if start > 0, crossingStart.count > 1 {
            let boundary = min(Int((start / Self.bucketDuration).rounded(.down)), crossingStart.count - 2)
            lowerTime = Double(boundary) * Self.bucketDuration
            for slot in crossingStart[boundary]..<crossingStart[boundary + 1] {
                let index = crossers[slot]
                if index < upper, ends[index] > start { body(index) }
            }
        }
        // Intervals starting at or after the boundary (a crosser started strictly before it).
        var index = start > 0 && crossingStart.count > 1 ? RollModel.lowerBound(starts, lowerTime) : 0
        while index < upper {
            if ends[index] > start { body(index) }
            index += 1
        }
    }

    /// How many intervals a query examines (for tests of the index's efficiency).
    func examinedCount(from start: Double, to end: Double) -> Int {
        let upper = RollModel.lowerBound(starts, end)
        guard upper > 0 else { return 0 }
        guard start > 0, crossingStart.count > 1 else { return upper }
        let boundary = min(Int((start / Self.bucketDuration).rounded(.down)), crossingStart.count - 2)
        let scanned = max(0, upper - RollModel.lowerBound(starts, Double(boundary) * Self.bucketDuration))
        return crossingStart[boundary + 1] - crossingStart[boundary] + scanned
    }
}

/// Velocity summary of the whole piece in fixed time bins (the scrubber's bar chart).
struct RollDensity: Equatable, Sendable {
    var binDuration: Double
    /// Number of onsets per bin.
    var counts: [Int]
    /// Loudest onset velocity per bin (0 when empty).
    var maxVelocities: [Int]
    var maxCount: Int
}

struct RollModel: Sendable {
    /// Sorted by onset, then key.
    let notes: [RollNote]
    /// `notes[i].onset`, contiguous for binary search.
    let onsets: [Double]
    /// Merged sustain pedal presses, sorted.
    let pedals: [SustainPedalEvent]
    /// What the notes' offsets mark. With key releases, the Waterfall and the Editor draw a faint
    /// tail from the key release to `RollNote.release` where the pedal holds the string; notes
    /// that end with their sound (older transcriptions) are drawn as before.
    let noteEnd: NoteEnd
    /// Length of the piece in seconds (the audio's length).
    let duration: Double
    /// The longest key-down duration; bounds how far back a visible-window query must look.
    let maxNoteDuration: Double
    /// The longest onset-to-release span.
    let maxRingDuration: Double
    /// Lowest and highest key played, nil when there are no notes.
    let keyRange: ClosedRange<Int>?
    let density: RollDensity
    let loudness: RollLoudness
    /// Score-style dynamics: changes only, in time order.
    let dynamics: [RollDynamicMark]

    /// Notes by key-down span (onset…offset).
    let keyIndex: RollIntervalIndex
    /// Notes by ringing span (onset…release).
    let ringIndex: RollIntervalIndex

    static let empty = RollModel(notes: [], pedals: [], duration: 0)

    init(transcription: Transcription, duration: Double) {
        self.init(notes: transcription.notes, pedals: transcription.pedals, duration: duration, noteEnd: transcription.noteEnd)
    }

    init(notes input: [TranscribedNote], pedals inputPedals: [SustainPedalEvent], duration: Double, noteEnd: NoteEnd = .keyRelease) {
        let sorted = input
            .filter { PianoKeys.range.contains($0.key) }
            .sorted { ($0.onset, $0.key) < ($1.onset, $1.key) }
        let pedals = StandardMidiFile.mergedPedals(inputPedals)
        let onsets = sorted.map(\.onset)
        let hands = Self.assignHands(keys: sorted.map(\.key), onsets: onsets, duration: max(duration, onsets.last ?? 0))

        var notes: [RollNote] = []
        notes.reserveCapacity(sorted.count)
        var maxNote = 0.0
        var maxRing = 0.0
        var low = Int.max
        var high = Int.min
        for (index, note) in sorted.enumerated() {
            let offset = max(note.offset, note.onset)
            var release = offset
            // A key release only rings on under a pedal that was already down: the MIDI file puts a
            // note-off before a CC64 on the same tick, so a (re-)pedal starting exactly at the key
            // release does not catch the note. Earlier records keep their computation unchanged.
            if let pedal = Self.pedal(in: pedals, downAt: offset), noteEnd == .soundEnd || pedal.onset < offset {
                release = max(offset, min(pedal.offset, note.onset + 4.5 * Self.decayTime(key: note.key)))
            }
            notes.append(RollNote(onset: note.onset, offset: offset, key: note.key,
                                  velocity: min(max(note.velocity, 1), 127), hand: hands[index], release: release))
            maxNote = max(maxNote, offset - note.onset)
            maxRing = max(maxRing, release - note.onset)
            low = min(low, note.key)
            high = max(high, note.key)
        }

        self.notes = notes
        self.onsets = onsets
        self.pedals = pedals
        self.noteEnd = noteEnd
        self.duration = max(0, duration)
        self.maxNoteDuration = maxNote
        self.maxRingDuration = maxRing
        self.keyRange = notes.isEmpty ? nil : low...high
        self.density = Self.makeDensity(notes: notes, duration: max(0, duration))
        self.loudness = Self.makeLoudness(notes: notes, duration: max(0, duration, onsets.last ?? 0))
        self.dynamics = Self.makeDynamics(notes: notes, onsets: onsets, duration: max(0, duration))
        self.keyIndex = RollIntervalIndex(starts: onsets, ends: notes.map(\.offset))
        self.ringIndex = RollIntervalIndex(starts: onsets, ends: notes.map(\.release))
    }

    // MARK: - Queries

    /// Index of the first note whose onset is at or after `time` (`notes.count` if none).
    func firstIndex(onsetAtOrAfter time: Double) -> Int {
        Self.lowerBound(onsets, time)
    }

    /// Calls `body` for every note down at some point in `[start, end)` (onset < end, offset > start),
    /// in onset order. Allocation-free.
    func forEachNote(from start: Double, to end: Double, _ body: (Int, RollNote) -> Void) {
        keyIndex.forEach(from: start, to: end) { body($0, notes[$0]) }
    }

    /// Calls `body` for every note ringing at some point in `[start, end)` (onset < end,
    /// release > start), in onset order. Allocation-free.
    func forEachRingingNote(from start: Double, to end: Double, _ body: (Int, RollNote) -> Void) {
        ringIndex.forEach(from: start, to: end) { body($0, notes[$0]) }
    }

    /// The score-style dynamic in effect at `time` (the first one before the piece's first mark).
    func dynamic(at time: Double) -> RollDynamic? {
        guard let first = dynamics.first else { return nil }
        var low = 0
        var high = dynamics.count
        while low < high {
            let mid = (low + high) / 2
            if dynamics[mid].time <= time + 0.01 { low = mid + 1 } else { high = mid }
        }
        return low > 0 ? dynamics[low - 1].dynamic : first.dynamic
    }

    /// Index of the first dynamic mark at or after `time` (`dynamics.count` if none).
    func firstDynamicIndex(atOrAfter time: Double) -> Int {
        var low = 0
        var high = dynamics.count
        while low < high {
            let mid = (low + high) / 2
            if dynamics[mid].time < time { low = mid + 1 } else { high = mid }
        }
        return low
    }

    /// The notes sounding (key down) at `time`, in onset order.
    func soundingNotes(at time: Double) -> [RollNote] {
        var result: [RollNote] = []
        forEachNote(from: time, to: time.nextUp) { _, note in
            if note.onset <= time { result.append(note) }
        }
        return result
    }

    /// Index of the last pedal press that started at or before `time`.
    func pedalIndex(at time: Double) -> Int? {
        var low = 0
        var high = pedals.count
        while low < high {
            let mid = (low + high) / 2
            if pedals[mid].onset <= time { low = mid + 1 } else { high = mid }
        }
        return low > 0 ? low - 1 : nil
    }

    /// The pedal press holding at `time`, if any.
    func pedalDown(at time: Double) -> SustainPedalEvent? {
        guard let index = pedalIndex(at: time), pedals[index].offset > time else { return nil }
        return pedals[index]
    }

    /// How long a string of `key` rings, in seconds (an exponential decay constant: bass rings longer).
    static func decayTime(key: Int) -> Double {
        let t = min(max(Double(key - PianoKeys.lowest) / 87, 0), 1)
        return 3.4 + (0.65 - 3.4) * t
    }

    // MARK: - Construction helpers

    static func lowerBound(_ values: [Double], _ value: Double) -> Int {
        var low = 0
        var high = values.count
        while low < high {
            let mid = (low + high) / 2
            if values[mid] < value { low = mid + 1 } else { high = mid }
        }
        return low
    }

    private static func pedal(in pedals: [SustainPedalEvent], downAt time: Double) -> SustainPedalEvent? {
        var low = 0
        var high = pedals.count
        while low < high {
            let mid = (low + high) / 2
            if pedals[mid].onset <= time { low = mid + 1 } else { high = mid }
        }
        guard low > 0, pedals[low - 1].offset > time else { return nil }
        return pedals[low - 1]
    }

    /// Left/right hand guess, ported from the approved prototype. Every 0.5 s, look at the notes
    /// starting within ±1.2 s and take the widest gap between neighbouring pitches whose midpoint
    /// lies between B2 and C♯5 (47…73) as the split, if that gap is at least 4 semitones (else
    /// just below middle C). A note is right-hand if it is above the split averaged over its bin
    /// and the two neighbours (weights 1-2-1). `keys`/`onsets` must be sorted by onset.
    static func assignHands(keys: [Int], onsets: [Double], duration: Double) -> [RollHand] {
        guard !keys.isEmpty else { return [] }
        let bin = 0.5
        let window = 1.2
        let defaultSplit = Double(PianoKeys.middleC) - 0.5
        let binCount = Int((duration / bin).rounded(.up)) + 1
        var split = [Double](repeating: defaultSplit, count: binCount)
        var nearby: [Int] = []
        for b in 0..<binCount {
            let center = Double(b) * bin
            let i0 = lowerBound(onsets, center - window)
            let i1 = lowerBound(onsets, center + window)
            nearby.removeAll(keepingCapacity: true)
            if i1 > i0 { nearby.append(contentsOf: keys[i0..<i1]) }
            nearby.sort()
            var best = 0
            var at = defaultSplit
            if nearby.count > 1 {
                for i in 1..<nearby.count {
                    let gap = nearby[i] - nearby[i - 1]
                    let mid = Double(nearby[i] + nearby[i - 1]) / 2
                    if mid >= 47, mid <= 73, gap > best {
                        best = gap
                        at = mid
                    }
                }
            }
            split[b] = best >= 4 ? at : defaultSplit
        }
        return zip(keys, onsets).map { key, onset in
            let b = min(max(Int((onset / bin).rounded(.toNearestOrAwayFromZero)), 0), binCount - 1)
            let smoothed = (split[max(0, b - 1)] + 2 * split[b] + split[min(binCount - 1, b + 1)]) / 4
            return Double(key) > smoothed ? .right : .left
        }
    }

    private static func makeDensity(notes: [RollNote], duration: Double) -> RollDensity {
        let binDuration = 0.5
        let binCount = max(1, Int((duration / binDuration).rounded(.up)))
        var counts = [Int](repeating: 0, count: binCount)
        var velocities = [Int](repeating: 0, count: binCount)
        for note in notes {
            let bin = min(max(Int(note.onset / binDuration), 0), binCount - 1)
            counts[bin] += 1
            velocities[bin] = max(velocities[bin], note.velocity)
        }
        return RollDensity(binDuration: binDuration, counts: counts, maxVelocities: velocities, maxCount: max(1, counts.max() ?? 1))
    }

    /// See `RollLoudness`. Ported from the prototype's `buildContour`.
    static func makeLoudness(notes: [RollNote], duration: Double) -> RollLoudness {
        let bin = RollLoudness.binDuration
        let count = Int((duration / bin).rounded(.up)) + 1
        guard !notes.isEmpty, count > 0 else { return RollLoudness(values: []) }
        var energy = [Double](repeating: 0, count: count)
        for note in notes {
            let attack = pow(Double(note.velocity) / 127, 2)
            let tau = decayTime(key: note.key)
            let first = max(0, Int((note.onset / bin).rounded(.down)))
            let last = min(count - 1, Int((note.release / bin).rounded(.up)))
            guard first <= last else { continue }
            for index in first...last {
                let time = Double(index) * bin
                let elapsed = time - note.onset
                guard elapsed >= 0 else { continue }
                var value = attack * exp(-elapsed / tau)
                if time > note.offset { value *= 0.6 }
                energy[index] += value
            }
        }
        var smoothed = [Float](repeating: 0, count: count)
        var peak: Float = 1e-6
        for index in 0..<count {
            let value = (energy[max(0, index - 1)] + 2 * energy[index] + energy[min(count - 1, index + 1)]) / 4
            smoothed[index] = Float(value.squareRoot())
            peak = max(peak, smoothed[index])
        }
        return RollLoudness(values: smoothed.map { min(1, $0 / peak) })
    }

    /// Score-style dynamics: the 70th-percentile onset velocity of every 2 s block with at least
    /// two onsets; a mark wherever the marking changes, at the block's first onset.
    static func makeDynamics(notes: [RollNote], onsets: [Double], duration: Double) -> [RollDynamicMark] {
        let block = 2.0
        var marks: [RollDynamicMark] = []
        var velocities: [Int] = []
        var blockIndex = 0
        while Double(blockIndex) * block < duration {
            let first = lowerBound(onsets, Double(blockIndex) * block)
            let end = lowerBound(onsets, Double(blockIndex + 1) * block)
            blockIndex += 1
            guard end - first >= 2 else { continue }
            velocities.removeAll(keepingCapacity: true)
            for index in first..<end { velocities.append(notes[index].velocity) }
            velocities.sort()
            let dynamic = RollDynamic(velocity: velocities[Int(Double(velocities.count) * 0.7)])
            if marks.last?.dynamic != dynamic {
                marks.append(RollDynamicMark(time: notes[first].onset, dynamic: dynamic))
            }
        }
        return marks
    }
}
