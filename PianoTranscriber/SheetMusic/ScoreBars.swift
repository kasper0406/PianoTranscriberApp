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
//  Read from midi-to-score's measure map (`metadata.measure_map`, recording time) and, with repeats
//  folded, its repeat map; cut to the measures the rendition's document has.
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
    /// False when the numbers the sheet prints are not known (a simplified sheet with repeats
    /// folded: the engine maps only its own folding of every note): bars are drawn unnumbered.
    var numbered = true

    static let empty = ScoreBars(bars: [])

    init(bars: [ScoreBar], numbered: Bool = true) {
        self.bars = bars
        self.numbered = numbered
    }

    private enum CodingKeys: String, CodingKey { case bars, numbered }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        bars = try c.decode([ScoreBar].self, forKey: .bars)
        numbered = try c.decodeIfPresent(Bool.self, forKey: .numbered) ?? true
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(bars, forKey: .bars)
        if !numbered { try c.encode(false, forKey: .numbered) }
    }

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
    /// The measures of `document`, a rendition of `score` with its repeats written out, in
    /// recording time: the engine's measure map (`metadata.measure_map`) up to the last measure the
    /// document has (simplifying can drop trailing measures), with the grid's beats in each.
    init(score: EngineScore, document: String) {
        let last = MusicXMLMeasures.numbers(in: document).max() ?? 0
        self.init(score: score) { $0 <= last }
    }

    /// The measures of a rendition with repeats folded, in recording order: each bar played, with
    /// the number the sheet prints and its pass, from the engine's repeat map. The engine describes
    /// only its own folding of every note: for a simplified rendition (`map` nil) the bars are
    /// drawn without numbers.
    init(score: EngineScore, foldedDocument document: String, map: EngineScore.RepeatMap?) {
        guard let map, map.folded else {
            self.init(score: score, document: document)
            // Nothing was folded (no repeat signs): the numbers are the unfolded ones.
            if document.contains("<repeat ") { numbered = false }
            return
        }
        let visual = map.unfoldedToVisual
        self.init(score: score) { visual[String($0)] != nil }
        var passes: [Int: Int] = [:]
        for rep in map.repeats {
            func mark(_ range: [Int]?, _ pass: Int) {
                guard let range, range.count == 2, range[0] <= range[1] else { return }
                for m in range[0]...range[1] { passes[m] = pass }
            }
            mark(rep.unfoldedPass1, 1)
            mark(rep.unfoldedPass2, 2)
            mark(rep.volta1Unfolded, 1)
            mark(rep.volta2Unfolded, 2)
        }
        for i in bars.indices where !bars[i].isPickup {
            let m = bars[i].number
            if let printed = visual[String(m)], printed != m, (1...m).contains(printed) { bars[i].printed = printed }
            bars[i].pass = passes[m]
        }
    }

    private init(score: EngineScore, including: (Int) -> Bool) {
        let beats = score.score?.beatGrid.beatsSec ?? []
        let rows = score.metadata.measureMap.filter { $0.endSec > $0.startSec && including($0.measure) }
        var bars: [ScoreBar] = []
        var b = 0
        for (i, row) in rows.enumerated() {
            // Contiguous: a bar ends where the next starts.
            let end = i + 1 < rows.count ? rows[i + 1].startSec : row.endSec
            guard end > row.startSec, bars.last.map({ row.measure == $0.number + 1 }) ?? true else { break }
            while b < beats.count, beats[b] < row.startSec - 1e-6 { b += 1 }
            var inside: [Double] = []
            var k = b
            while k < beats.count, beats[k] < end {
                if beats[k] >= row.startSec - 1e-6, inside.last.map({ beats[k] > $0 }) ?? true { inside.append(beats[k]) }
                k += 1
            }
            let parts = row.displayTimeSignature.split(separator: "/").compactMap { Int($0) }
            let signature = parts.count == 2 ? (parts[0], parts[1]) : (4, 4)
            bars.append(ScoreBar(number: row.measure, start: row.startSec, end: end, beats: inside,
                                 numerator: signature.0, denominator: signature.1))
        }
        self.init(bars: bars)
    }
}

/// The measure numbers of a MusicXML document's first part, in order (a pickup is 0).
enum MusicXMLMeasures {
    static func numbers(in document: String) -> [Int] {
        var numbers: [Int] = []
        let end = document.range(of: "</part>")?.lowerBound ?? document.endIndex
        var cursor = document.startIndex
        while let tag = document.range(of: "<measure ", range: cursor..<end) {
            cursor = tag.upperBound
            guard let attr = document.range(of: "number=\"", range: cursor..<end) else { break }
            guard let close = document.range(of: "\"", range: attr.upperBound..<end) else { break }
            if let n = Int(document[attr.upperBound..<close.lowerBound]) { numbers.append(n) }
            cursor = close.upperBound
        }
        return numbers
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
        if !numbered { add(UInt8(3)) }
        return Data(hash.finalize())
    }
}
