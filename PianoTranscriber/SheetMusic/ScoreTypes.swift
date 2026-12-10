//
//  ScoreTypes.swift
//  PianoTranscriber
//
//  Data types and vocabularies of the sheet-music scorer, ported from midi-to-score v0.4.3
//  (`scorer/types.py`, `scorer/m2/vocab.py`, `scorer/m2/beatgrid_v2.py`).
//

import Foundation

/// A note as the scorer sees it, in seconds: the offset is a key release or a sustain-extended
/// sounding end, as the input's `NoteOffsets` says.
struct ScorerNote: Sendable, Equatable {
    var id: String
    var onset: Double
    var offset: Double
    /// MIDI pitch 21...108.
    var pitch: Int
    /// MIDI velocity 1...127.
    var velocity: Int

    var duration: Double { max(0, offset - onset) }
}

/// A sustain-pedal hold interval in seconds; `value` is the normalised pedal depth (deepest CC64 / 127;
/// 1 for an on/off pedal).
struct ScorerPedal: Sendable, Equatable {
    var onset: Double
    var offset: Double
    var value: Double = 1
}

extension ScorerNote {
    /// Sort order of the Python reference: `(onset, pitch, note_id)`.
    static func referenceOrder(_ a: ScorerNote, _ b: ScorerNote) -> Bool {
        if a.onset != b.onset { return a.onset < b.onset }
        if a.pitch != b.pitch { return a.pitch < b.pitch }
        return a.id.utf8.lexicographicallyPrecedes(b.id.utf8)
    }
}

extension ScorerPedal {
    static func referenceOrder(_ a: ScorerPedal, _ b: ScorerPedal) -> Bool {
        if a.onset != b.onset { return a.onset < b.onset }
        return a.offset < b.offset
    }
}

struct TimeSignature: Sendable, Equatable, CustomStringConvertible {
    var numerator: Int
    var denominator: Int

    var isCompound: Bool { [6, 9, 12, 24].contains(numerator) && [8, 16].contains(denominator) }
    var beatsPerBar: Int { isCompound ? numerator / 3 : numerator }
    var quartersPerBeat: Double { isCompound ? 3.0 * (4.0 / Double(denominator)) : 4.0 / Double(denominator) }
    var quartersPerBar: Double { Double(numerator) * (4.0 / Double(denominator)) }
    var description: String { "\(numerator)/\(denominator)" }

    init(_ numerator: Int, _ denominator: Int) {
        self.numerator = numerator
        self.denominator = denominator
    }

    init?(label: String) {
        let parts = label.split(separator: "/")
        guard parts.count == 2, let n = Int(parts[0]), let d = Int(parts[1]) else { return nil }
        self.init(n, d)
    }
}

/// Model vocabularies (`scorer/m2/vocab.py`).
enum ScorerVocab {
    static let frameRateHz = 50.0
    static let frameHopSec = 1.0 / 50.0
    static let m1WindowFrames = 1536
    static let m1HopFrames = 768
    /// 50 Hz frames per 25 Hz token.
    static let m1Stride = 2
    static let m1Tokens = 768
    /// 272 base channels + 12 onset-cluster periodicity lags (`M1_INPUT_DIM_V7`, v0.4.0 checkpoints).
    static let m1BaseInputDim = 272
    static let m1ClusterPeriodicityLags = 12
    static let m1InputDim = 284
    static let m1GlobalStride = 32
    static let m1GlobalTokens = 192
    static let m1GlobalDim = 64
    static let numEventClasses = 3
    static let numIBIBins = 49
    static let numPulseGroupings = 10
    static let numWrittenTS = 18

    // BeatMetre transformer
    static let bmMaxBeats = 1024
    /// `BM_FEATURE_DIM_V4`: the 48 base features + 48 v4 expanded features.
    static let bmFeatureDim = 96

    static let pulseGroupingBeatsPerBar = [2, 3, 4, 2, 3, 4, 1, 5, 8, 4]
    static let pulseGroupingIsCompound = [false, false, false, true, true, true, false, false, true, false]
    static let pulseGroupingNames = ["2-sim", "3-sim", "4-sim", "2-cmp", "3-cmp", "4-cmp", "1-sim", "5-sim", "8-cmp", "other"]
    static let writtenTSNames = ["4/4", "3/4", "2/4", "6/8", "2/2", "12/8", "3/8", "9/8", "12/16", "3/2", "6/4", "5/4",
                                 "5/8", "24/16", "4/8", "4/2", "6/16", "other"]

    static func writtenTSID(_ label: String) -> Int { writtenTSNames.firstIndex(of: label) ?? 17 }

    /// Written time signatures compatible with a decoded pulse grouping (primary first).
    static func compatibleWrittenTSIDs(_ grouping: Int) -> [Int] {
        let labels: [String]
        switch pulseGroupingNames[grouping] {
        case "2-sim": labels = ["2/4", "2/2"]
        case "3-sim": labels = ["3/4", "3/8", "3/2"]
        case "4-sim": labels = ["4/4", "4/8", "4/2"]
        case "2-cmp": labels = ["6/8", "6/4", "6/16"]
        case "3-cmp": labels = ["9/8"]
        case "4-cmp": labels = ["12/8", "12/16"]
        case "1-sim": labels = ["3/8", "2/4"]
        case "5-sim": labels = ["5/4", "5/8"]
        case "8-cmp": labels = ["24/16"]
        case "other": labels = ["4/4", "other"]
        default: labels = ["4/4"]
        }
        return labels.map(writtenTSID)
    }

    /// Quarter notes per metrical beat for a written time signature under a pulse grouping.
    static func writtenTSQuartersPerBeat(_ tsID: Int, grouping: Int?) -> Double {
        let label = writtenTSNames[tsID]
        if label == "other" {
            if let grouping, pulseGroupingIsCompound[grouping] { return 1.5 }
            return 1.0
        }
        let ts = TimeSignature(label: label)!
        if let grouping, grouping < numPulseGroupings {
            let bpb = pulseGroupingBeatsPerBar[grouping]
            if bpb > 0 { return ts.quartersPerBar / Double(bpb) }
        }
        return ts.quartersPerBeat
    }

    // Model 2
    static let m2WindowNotes = 512
    static let m2StrideNotes = 384
    /// Pass 2's full-window voice pointer: columns `0..<512` point at an earlier note of the window
    /// (absolute index), `512` is new voice, `513` chord mate.
    static let m2VoiceLogits = 514
    /// Stitched look-back lags `1...511`.
    static let m2VoiceLags = 511
    static let m2Pass1Dim = 64
    static let m2Pass2ExtraDim = 20
    static let m2Pass2Dim = 84
    static let numSpellingSteps = 7

    static let onsetOffsetBeats: [Double] = [
        -1.0,
        -0.875, -5.0 / 6.0, -0.75, -2.0 / 3.0, -0.625, -0.5,
        -0.375, -1.0 / 3.0, -0.25, -1.0 / 6.0, -0.125, -1.0 / 12.0,
        0.0,
        1.0 / 12.0, 0.125, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.375,
        0.5, 0.625, 2.0 / 3.0, 0.75, 5.0 / 6.0, 0.875,
        1.0,
    ]
    static let onsetClassGrace = 27
    static let onsetClassFallback = 28
    static let numOnsetClasses = 29

    static let durationQuartersVocab: [Double] = [
        0.0625, 1.0 / 12.0, 0.125, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.375, 0.5, 2.0 / 3.0, 0.75, 1.0, 1.25,
        4.0 / 3.0, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 0.0,
    ]
    static let numDurationClasses = 25
}

/// Contiguous bars `[startBar, endBar)` sharing one pulse grouping and written time signature.
struct MetreSegment: Sendable, Equatable {
    var startBar: Int
    var endBar: Int
    var pulseGroupingID: Int
    var writtenTSID: Int
    var quartersPerBeat: Double
    var runnerUpTSID: Int? = nil
    var tsMargin: Double = 0

    var beatsPerBar: Int { ScorerVocab.pulseGroupingBeatsPerBar[pulseGroupingID] }

    var timeSignature: TimeSignature {
        let label = ScorerVocab.writtenTSNames[writtenTSID]
        if label == "other" { return TimeSignature(beatsPerBar, 4) }
        return TimeSignature(label: label)!
    }

    static let fallback = MetreSegment(startBar: 0, endBar: 1, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1)
}

/// Authoritative beat grid with bars and metre segments (`BeatGridV2`).
struct BeatGrid: Sendable {
    var beatsSec: [Double]
    var downbeatIndices: [Int]
    var metreSegments: [MetreSegment]
    var pickupBeats: Int
    var tempoBPMMedian: Double
    var beatConfidences: [Double]
    var dpScore: Double = 0
    var numCandidates: Int = 0
    /// Numeric entries of the Python grid's `debug` dict that later stages read or tests compare.
    var debug: [String: Double] = [:]

    // Precomputed per beat.
    private(set) var beatBar: [Int] = []
    private(set) var beatSegment: [Int] = []
    private(set) var beatCumulativeQuarter: [Double] = []

    init(beatsSec: [Double], downbeatIndices: [Int], metreSegments: [MetreSegment], pickupBeats: Int = 0,
         tempoBPMMedian: Double = 120, beatConfidences: [Double] = [], dpScore: Double = 0, numCandidates: Int = 0) {
        self.beatsSec = beatsSec
        self.downbeatIndices = downbeatIndices
        self.metreSegments = metreSegments
        self.pickupBeats = pickupBeats
        self.tempoBPMMedian = tempoBPMMedian
        self.beatConfidences = beatConfidences
        self.dpScore = dpScore
        self.numCandidates = numCandidates
        precompute()
    }

    static let empty = BeatGrid(beatsSec: [], downbeatIndices: [], metreSegments: [.fallback])

    private mutating func precompute() {
        let n = beatsSec.count
        beatBar = Array(repeating: 0, count: n)
        beatSegment = Array(repeating: 0, count: n)
        beatCumulativeQuarter = Array(repeating: 0, count: n)
        guard n > 0 else { return }
        let downbeats = Set(downbeatIndices)
        let firstDownbeat = downbeatIndices.first ?? 0
        pickupBeats = firstDownbeat
        var bar = firstDownbeat > 0 ? 0 : 1
        for i in 0..<n {
            if downbeats.contains(i) {
                bar = i == firstDownbeat ? 1 : bar + 1
            }
            beatBar[i] = bar
        }
        for i in 0..<n {
            let barNumber = max(0, beatBar[i] - 1)
            var segmentIndex = metreSegments.isEmpty ? 0 : metreSegments.count - 1
            if let found = metreSegments.firstIndex(where: { $0.startBar <= barNumber && barNumber < $0.endBar }) {
                segmentIndex = found
            }
            beatSegment[i] = segmentIndex
        }
        var cumulative = 0.0
        for i in 0..<n {
            beatCumulativeQuarter[i] = cumulative
            cumulative += metreSegments.isEmpty ? 1.0 : metreSegments[beatSegment[i]].quartersPerBeat
        }
    }

    var timeSignature: TimeSignature { metreSegments.first?.timeSignature ?? TimeSignature(4, 4) }

    func segment(atBeat beatIndex: Int) -> MetreSegment {
        guard !metreSegments.isEmpty else {
            return MetreSegment(startBar: 0, endBar: 1_000_000, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1)
        }
        guard !beatSegment.isEmpty else { return metreSegments[0] }
        let i = max(0, min(beatSegment.count - 1, beatIndex))
        return metreSegments[beatSegment[i]]
    }

    func secondsToBeat(_ t: Double) -> Double {
        let beats = beatsSec
        if beats.isEmpty { return t * (tempoBPMMedian / 60.0) }
        if beats.count == 1 { return (t - beats[0]) / (60.0 / max(tempoBPMMedian, 1e-3)) }
        if t <= beats[0] { return (t - beats[0]) / max(beats[1] - beats[0], 1e-3) }
        if t >= beats[beats.count - 1] {
            return Double(beats.count - 1) + (t - beats[beats.count - 1]) / max(beats[beats.count - 1] - beats[beats.count - 2], 1e-3)
        }
        var lo = 0, hi = beats.count - 1
        while lo + 1 < hi {
            let mid = (lo + hi) / 2
            if beats[mid] <= t { lo = mid } else { hi = mid }
        }
        return Double(lo) + (t - beats[lo]) / max(beats[hi] - beats[lo], 1e-6)
    }

    /// Continuous quarter-note position of a continuous beat position.
    func beatToQuarter(_ beat: Double) -> Double {
        let n = beatCumulativeQuarter.count
        if n == 0 { return beat }
        if beat <= 0 { return beatCumulativeQuarter[0] + beat * segment(atBeat: 0).quartersPerBeat }
        if beat >= Double(n - 1) {
            return beatCumulativeQuarter[n - 1] + (beat - Double(n - 1)) * segment(atBeat: n - 1).quartersPerBeat
        }
        let lo = Int(beat)
        let frac = beat - Double(lo)
        return beatCumulativeQuarter[lo] + frac * (beatCumulativeQuarter[lo + 1] - beatCumulativeQuarter[lo])
    }

    /// `quarter_to_beat`: the piecewise-linear inverse of `beatToQuarter`.
    func quarterToBeat(_ q: Double) -> Double {
        let cum = beatCumulativeQuarter
        let n = cum.count
        if n == 0 { return q }
        if q <= cum[0] { return (q - cum[0]) / pyMax(1e-6, segment(atBeat: 0).quartersPerBeat) }
        if q >= cum[n - 1] {
            return Double(n - 1) + (q - cum[n - 1]) / pyMax(1e-6, segment(atBeat: n - 1).quartersPerBeat)
        }
        var lo = 0, hi = n - 1
        while lo + 1 < hi {
            let mid = (lo + hi) / 2
            if cum[mid] <= q { lo = mid } else { hi = mid }
        }
        return Double(lo) + (q - cum[lo]) / pyMax(1e-6, cum[hi] - cum[lo])
    }

    /// `beat_to_sec` (`_beat_to_sec_for_grid`): seconds of a continuous beat position, extrapolating
    /// past either end with the first or last beat interval.
    func beatToSeconds(_ beat: Double) -> Double {
        let beats = beatsSec
        if beats.isEmpty { return beat * (60.0 / pyMax(tempoBPMMedian, 1e-3)) }
        if beats.count == 1 { return beats[0] + beat * (60.0 / pyMax(tempoBPMMedian, 1e-3)) }
        let n = beats.count
        if beat <= 0 { return beats[0] + beat * pyMax(beats[1] - beats[0], 1e-3) }
        if beat >= Double(n - 1) { return beats[n - 1] + (beat - Double(n - 1)) * pyMax(beats[n - 1] - beats[n - 2], 1e-3) }
        let idx = Int(beat)
        let frac = beat - Double(idx)
        return beats[idx] + frac * (beats[idx + 1] - beats[idx])
    }

    /// `(measure, beatInMeasure, segment)` of a continuous beat position (measure 0 is a pickup).
    func barAndBeat(_ beat: Double) -> (measure: Int, beatInMeasure: Double, segment: MetreSegment) {
        let n = beatsSec.count
        if n == 0 || downbeatIndices.isEmpty {
            let seg0 = segment(atBeat: 0)
            let bpb0 = Double(max(1, seg0.beatsPerBar))
            let m = 1 + Int((pyMax(0, beat + 1e-5) / bpb0).rounded(.down))
            return (m, pyMax(0, beat - Double(m - 1) * bpb0), seg0)
        }
        let db0 = downbeatIndices[0]
        if db0 > 0 && beat < Double(db0) - 1e-5 {
            return (0, pyMax(0, beat), segment(atBeat: 0))
        }
        var lo = 0, hi = downbeatIndices.count - 1
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if Double(downbeatIndices[mid]) <= beat + 1e-5 { lo = mid } else { hi = mid - 1 }
        }
        let dbBeat = downbeatIndices[lo]
        var seg = segment(atBeat: dbBeat)
        var rel = pyMax(0, beat - Double(dbBeat))
        var measure = lo + 1
        if lo == downbeatIndices.count - 1 {
            let bpb = Double(max(1, seg.beatsPerBar))
            if rel >= bpb - 1e-5 {
                let extra = Int(((rel + 1e-5) / bpb).rounded(.down))
                measure += extra
                rel = pyMax(0, rel - Double(extra) * bpb)
                seg = segment(atBeat: n - 1)
            }
        }
        return (measure, rel, seg)
    }

    /// `(startBar, endBar, timeSignature)` per metre segment, as the MusicXML writer uses them.
    var measureTimeSignatures: [(startBar: Int, endBar: Int, timeSignature: TimeSignature)] {
        if metreSegments.isEmpty { return [(0, 1_000_000, timeSignature)] }
        return metreSegments.map { ($0.startBar, $0.endBar, $0.timeSignature) }
    }

    var downbeatsSec: [Double] {
        downbeatIndices.compactMap { $0 >= 0 && $0 < beatsSec.count ? beatsSec[$0] : nil }
    }
}

/// A note placed on the score grid with staff, voice and spelling.
struct QuantizedNote: Sendable, Equatable {
    var id: String
    var pitch: Int
    var onsetSec: Double
    var offsetSec: Double
    var velocity: Int
    var onsetBeat: Double
    var durationBeat: Double
    var onsetQuarter: Double
    var durationQuarter: Double
    var measure: Int
    var beatInMeasure: Double
    /// Grid divisor of the note's beat (3 for a ternary beat, else 4).
    var subdivision: Int = 4
    /// 1 = treble (right hand), 2 = bass (left hand).
    var staff: Int
    /// Voice lane 1...3 within the staff.
    var voice: Int = 1
    var step: String = "C"
    var alter: Int = 0
    var octave: Int = 4
    var underPedal: Bool
    var isGrace: Bool
}

struct PedalLine: Sendable, Equatable {
    var onsetBeat: Double
    var offsetBeat: Double
    var onsetQuarter: Double
    var offsetQuarter: Double
}

/// The complete output of the scorer for one piece.
struct ScoreResult: Sendable {
    var grid: BeatGrid
    var keyFifths: Int
    /// "major" or "minor".
    var keyMode: String
    var notes: [QuantizedNote]
    var pedalLines: [PedalLine]
    var title: String
    var composer: String
    var pickupQuarters: Double
    /// `(startBar, endBar, fifths, mode)`, 0-based half-open bars (`metadata["key_segments"]`).
    var keySegments: [KeySegment] = []
    /// The bars of keys the user pinned (empty without corrections): the writer marks a change of
    /// mode alone (relative major/minor) at their edges.
    var pinnedKeys: [KeySegment] = []
    /// `(startBar, endBar, beatBPM)` section tempi (`metadata["tempo_segments"]`).
    var tempoSegments: [TempoSegment] = []
    /// `(startBar, endBar, quartersPerBeat)` per metre segment (`metadata["metre_qpb_segments"]`).
    var metreQPBSegments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)] = []
    /// Seconds of leading silence removed before scoring (`metadata["trim_offset_sec"]`).
    var trimOffsetSec: Double = 0
    /// Mean Pass 1 beat-scale probabilities (half, one, double) (`metadata["scale_probs"]`).
    var scaleProbs: [Float] = []
}

struct KeySegment: Sendable, Equatable {
    var startBar: Int
    var endBar: Int
    var fifths: Int
    var mode: String
}

struct TempoSegment: Sendable, Equatable {
    var startBar: Int
    var endBar: Int
    var bpm: Double
}

/// Python `round()` / `np.rint`: round half to even.
@inline(__always) func roundHalfEven(_ x: Double) -> Double { x.rounded(.toNearestOrEven) }

/// numpy `np.remainder` for floats: the result takes the sign of the divisor.
@inline(__always) func pythonModulo(_ a: Double, _ b: Double) -> Double {
    var m = fmod(a, b)
    if m != 0 {
        if (b < 0) != (m < 0) { m += b }
    } else {
        m = b < 0 ? -0.0 : 0.0
    }
    return m
}

/// Python's built-in `max(a, b)`: returns `a` unless `b` is strictly greater (so `max(0.0, -0.0)` is `0.0`).
@inline(__always) func pyMax(_ a: Double, _ b: Double) -> Double { b > a ? b : a }
