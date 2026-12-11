//
//  ScoreBars.swift
//  PianoTranscriber
//
//  The printed measures of a scored sheet on the recording's time axis: one bar per printed
//  measure with its number (as the sheet prints it), where it starts and ends in the recording,
//  its beats and its time signature. The piano roll draws them; a bar-based jump or loop can use
//  them. Times are real recording times, so rubato spaces the bars unevenly.
//
//  With repeats folded the bars stay in recording order, one per measure played: a repeated
//  passage has its bars twice, each with the number the sheet prints (`printed`, which repeats)
//  and its pass (1 or 2).
//
//  Read from the result the MusicXML is drawn from (`ScoredSheet.drawn`) through the writer's
//  measure map (`MusicXMLWriter.measureMap`, built on its own layout), so a number is the measure
//  the sheet prints: a pickup is measure 0, bars between the grid's downbeats follow from 1 (after
//  the note refiner's lead shift, which can add bars before the first one), irregular bars keep
//  their own time signature, and the measures the writer adds after the last downbeat are included.
//

import CryptoKit
import Foundation

struct ScoreBar: Codable, Equatable, Sendable {
    /// The measure number in recording order (as printed when repeats are written out); 0 is a pickup.
    var number: Int
    /// Recording seconds where the bar starts (a pickup starts at its first note, as printed).
    var start: Double
    /// Where the next bar starts (or the last bar ends).
    var end: Double
    /// Recording seconds of the grid's beats in `[start, end)`, in order.
    var beats: [Double]
    /// The time signature the sheet writes for this bar (an irregular bar has its own).
    var numerator: Int
    var denominator: Int
    /// With repeats folded: the measure number the sheet prints for this bar (a repeated passage's
    /// two passes share theirs). Nil when the sheet prints `number`.
    var printed: Int?
    /// With repeats folded, for a bar of a repeated passage or an ending: 1 the first time
    /// through, 2 the second. Nil elsewhere.
    var pass: Int?

    init(number: Int, start: Double, end: Double, beats: [Double], numerator: Int, denominator: Int,
         printed: Int? = nil, pass: Int? = nil) {
        self.number = number
        self.start = start
        self.end = end
        self.beats = beats
        self.numerator = numerator
        self.denominator = denominator
        self.printed = printed
        self.pass = pass
    }

    /// The number the sheet prints for this bar.
    var printedNumber: Int { printed ?? number }

    var isPickup: Bool { number == 0 }
    var timeSignatureLabel: String { "\(numerator)/\(denominator)" }

    func contains(_ time: Double) -> Bool { start <= time && time < end }
}

struct ScoreBars: Codable, Equatable, Sendable {
    /// In time order and contiguous: each bar ends where the next starts; numbers go up by one.
    var bars: [ScoreBar]

    static let empty = ScoreBars(bars: [])

    var isEmpty: Bool { bars.isEmpty }

    /// Index of the first bar that ends after `time` (`bars.count` if none).
    func firstIndex(endingAfter time: Double) -> Int {
        var low = 0
        var high = bars.count
        while low < high {
            let mid = (low + high) / 2
            if bars[mid].end <= time { low = mid + 1 } else { high = mid }
        }
        return low
    }

    /// The bar at `time` (`[start, end)`), nil before the first bar and after the last.
    func bar(at time: Double) -> ScoreBar? {
        let index = firstIndex(endingAfter: time)
        guard bars.indices.contains(index), bars[index].contains(time) else { return nil }
        return bars[index]
    }

    /// The bar that is measure `number` in recording order (`ScoreBar.number`, not the printed
    /// number when repeats are folded).
    func bar(numbered number: Int) -> ScoreBar? {
        guard let first = bars.first, number >= first.number else { return nil }
        let index = number - first.number
        return bars.indices.contains(index) ? bars[index] : nil
    }

    /// Calls `body` for every bar overlapping `[start, end)`, in order. Allocation-free.
    func forEachBar(from start: Double, to end: Double, _ body: (Int, ScoreBar) -> Void) {
        guard start < end else { return }
        var index = firstIndex(endingAfter: start)
        while index < bars.count, bars[index].start < end {
            body(index, bars[index])
            index += 1
        }
    }

    /// Whether bar `index` shows its time signature: the first full bar, and a bar whose time
    /// signature differs from the one before it.
    func showsTimeSignature(at index: Int) -> Bool {
        guard bars.indices.contains(index), !bars[index].isPickup else { return false }
        guard index > 0, !bars[index - 1].isPickup else { return true }
        let previous = bars[index - 1]
        return previous.numerator != bars[index].numerator || previous.denominator != bars[index].denominator
    }

    /// Finite, ordered, contiguous bars with numbers going up by one (only the first may be a
    /// pickup), plausible time signatures and beats inside their bars. Anything read back from
    /// storage must pass this.
    var isWellFormed: Bool {
        for (i, bar) in bars.enumerated() {
            guard bar.start.isFinite, bar.end.isFinite, bar.start < bar.end, (0...100_000).contains(bar.number),
                  (1...64).contains(bar.numerator), (1...64).contains(bar.denominator),
                  bar.number > 0 || i == 0,
                  // A folded bar prints a number no later than its own; a pickup is never folded.
                  bar.printed.map { (1...max(1, bar.number)).contains($0) && bar.number > 0 } ?? true,
                  bar.pass.map { (1...2).contains($0) && bar.number > 0 } ?? true else { return false }
            if i > 0 {
                let previous = bars[i - 1]
                guard bar.number == previous.number + 1, abs(bar.start - previous.end) < 1e-6 else { return false }
            }
            var last = -Double.infinity
            for beat in bar.beats {
                guard beat.isFinite, beat > last, beat >= bar.start - 1e-6, beat < bar.end else { return false }
                last = beat
            }
        }
        return true
    }
}

extension ScoreBars {
    /// The printed measures of a scored sheet.
    init(sheet: ScoredSheet) {
        self.init(drawn: sheet.drawn)
    }

    /// The printed measures of a sheet as written for reading (simplified, if it is), in
    /// recording order; with repeats folded, each with the number printed and its pass.
    init(rendition: SheetRendition) {
        self.init(drawn: rendition.drawn)
        let map = rendition.repeats
        guard map.isFolded else { return }
        var passes: [Int: Int] = [:]
        for rep in map.repeats {
            let s = rep.section
            for m in s.pass1 { passes[m] = 1 }
            for m in s.pass2 { passes[m] = 2 }
            if let v = s.volta1 { for m in v { passes[m] = 1 } }
            if let v = s.volta2 { for m in v { passes[m] = 2 } }
        }
        for i in bars.indices where !bars[i].isPickup {
            let m = bars[i].number
            bars[i].printed = map.unfoldedToVisual[m]
            bars[i].pass = passes[m]
        }
    }

    /// The printed measures of `drawn`, the result as the document draws it (`ScoredSheet.drawn`:
    /// rolled chords snapped, as `MusicXMLWriter.printedRecords` lays it out), in recording time.
    /// Read from the writer's measure map (`MusicXMLWriter.measureMap`, upstream's
    /// `build_measure_map`): the layout's measures, their start and end on the grid, in seconds.
    init(drawn: ScoreResult) {
        let grid = drawn.grid
        guard !grid.beatsSec.isEmpty else {
            self = .empty
            return
        }
        let lastGridBeat = Double(grid.beatsSec.count - 1)
        let bars = MusicXMLWriter.measureMap(drawn).map { row -> ScoreBar in
            // The grid's own beats in the measure (none extrapolated past its first or last beat).
            var beats: [Double] = []
            var b = max(0, (row.startBeat - 1e-6).rounded(.up))
            while b < row.endBeat - 1e-6, b <= lastGridBeat {
                beats.append(grid.beatsSec[Int(b)])
                b += 1
            }
            let parts = row.displayTimeSignature.split(separator: "/").compactMap { Int($0) }
            let signature = parts.count == 2 ? (parts[0], parts[1]) : (grid.timeSignature.numerator, grid.timeSignature.denominator)
            return ScoreBar(number: row.measure, start: row.startSec, end: row.endSec, beats: beats,
                            numerator: signature.0, denominator: signature.1)
        }
        self.init(bars: bars)
    }
}

extension ScoreBars {
    /// SHA-256 over every value, so stored bars can be checked byte for byte.
    var digest: Data {
        var hash = SHA256()
        func add<T>(_ value: T) { withUnsafeBytes(of: value) { hash.update(bufferPointer: $0) } }
        add(Int64(bars.count))
        for bar in bars {
            add(Int64(bar.number)); add(bar.start.bitPattern); add(bar.end.bitPattern)
            add(Int64(bar.numerator)); add(Int64(bar.denominator)); add(Int64(bar.beats.count))
            for beat in bar.beats { add(beat.bitPattern) }
            // Tagged, and only when set, so bars without them keep their digest.
            if let printed = bar.printed { add(UInt8(1)); add(Int64(printed)) }
            if let pass = bar.pass { add(UInt8(2)); add(Int64(pass)) }
        }
        return Data(hash.finalize())
    }
}
