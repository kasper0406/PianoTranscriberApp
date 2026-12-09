//
//  Silence.swift
//  PianoTranscriber
//
//  Leading/trailing silence trimming and timestamp restoration, ported from midi-to-score v0.4.1
//  (unchanged since v0.3.0) `scorer/silence.py` and `BeatGridV2.shift_time` / `shift_user_locks` (`scorer/m2/beatgrid_v2.py`).
//  (v0.3.0's only change, shifting a repeat map's playthrough timeline, does not apply: the app
//  does not detect repeats.)
//  The scorer runs in the trimmed time frame; the result is shifted back afterwards so it stays
//  in sync with the audio.
//

import Foundation

enum SilenceTrimming {
    static let defaultLeadMarginSec = 0.35
    static let defaultTailMarginSec = 0.50
    private static let minClippedPedalDurSec = 1e-4
    private static let defaultFallbackNoteDurSec = 0.10

    /// `sanitize_note_events`: drops non-finite onsets, repairs non-finite or inverted offsets.
    static func sanitizeNotes(_ notes: [ScorerNote]) -> [ScorerNote] {
        notes.compactMap { n in
            guard n.onset.isFinite else { return nil }
            var out = n
            if !n.offset.isFinite {
                out.offset = n.onset + defaultFallbackNoteDurSec
            } else if n.offset < n.onset {
                out.offset = n.onset
            }
            return out
        }
    }

    /// `sanitize_pedal_intervals`: drops non-finite, inverted or near-zero-length pedal intervals.
    static func sanitizePedals(_ pedals: [ScorerPedal]) -> [ScorerPedal] {
        pedals.filter { p in
            p.onset.isFinite && p.offset.isFinite && !(p.offset <= p.onset + minClippedPedalDurSec)
        }
    }

    /// The start of `score_piece_m2`: sanitize, sort notes by `(onset, pitch, note_id)` and pedals by
    /// `(onset, offset)`, then `trim_performance_silence` (when `trimSilence`). The returned notes and
    /// pedals are what every later stage (frame encoding, Model 2, ...) must receive.
    static func prepare(notes: [ScorerNote], pedals: [ScorerPedal], trimSilence: Bool = true,
                        leadMarginSec: Double = defaultLeadMarginSec,
                        tailMarginSec: Double = defaultTailMarginSec)
        -> (notes: [ScorerNote], pedals: [ScorerPedal], trimOffsetSec: Double) {
        let ordered = stableSorted(sanitizeNotes(notes), by: ScorerNote.referenceOrder)
        let orderedPedals = stableSorted(sanitizePedals(pedals), by: ScorerPedal.referenceOrder)
        guard trimSilence else { return (ordered, orderedPedals, 0) }
        return trim(notes: ordered, pedals: orderedPedals, leadMarginSec: leadMarginSec, tailMarginSec: tailMarginSec)
    }

    /// `trim_performance_silence`: shifts notes so the first onset sits `leadMarginSec` after 0 and
    /// clips pedals to `[trimOffsetSec, lastOffset + tailMarginSec]`.
    static func trim(notes: [ScorerNote], pedals: [ScorerPedal],
                     leadMarginSec: Double = defaultLeadMarginSec,
                     tailMarginSec: Double = defaultTailMarginSec)
        -> (notes: [ScorerNote], pedals: [ScorerPedal], trimOffsetSec: Double) {
        precondition(leadMarginSec.isFinite && leadMarginSec >= 0 && tailMarginSec.isFinite && tailMarginSec >= 0)
        let clean = sanitizeNotes(notes)
        guard let first = clean.first else { return ([], [], 0) }

        var firstOnset = first.onset
        var lastOffset = pyMax(first.onset, first.offset)
        for n in clean.dropFirst() {
            if n.onset < firstOnset { firstOnset = n.onset }
            lastOffset = pyMax(lastOffset, pyMax(n.onset, n.offset))
        }

        let rawTrim = firstOnset - leadMarginSec
        let trimOffset = rawTrim > 1e-12 ? round12(rawTrim) : 0.0

        let trimmedNotes: [ScorerNote]
        if trimOffset == 0 {
            trimmedNotes = clean
        } else {
            trimmedNotes = clean.map { n in
                var out = n
                out.onset = round12(n.onset - trimOffset)
                out.offset = round12(n.offset - trimOffset)
                return out
            }
        }

        let spanStart = trimOffset
        let spanEnd = lastOffset + tailMarginSec
        let activeDur = pyMax(0.0, round12(spanEnd - spanStart))

        var trimmedPedals: [ScorerPedal] = []
        for p in pedals {
            guard p.onset.isFinite && p.offset.isFinite else { continue }
            if p.offset <= spanStart || p.onset >= spanEnd { continue }
            let cOn, cOff: Double
            if trimOffset == 0 {
                cOn = pyMax(0.0, p.onset)
                cOff = pyMin(activeDur, p.offset)
            } else {
                cOn = pyMax(0.0, round12(p.onset - trimOffset))
                cOff = pyMin(activeDur, round12(p.offset - trimOffset))
            }
            if cOff <= cOn + minClippedPedalDurSec { continue }
            trimmedPedals.append(ScorerPedal(onset: cOn, offset: cOff, value: p.value))
        }
        return (trimmedNotes, trimmedPedals, trimOffset)
    }

    /// `restore_score_timestamps`: shifts the grid's beat times and every note's `onsetSec`/`offsetSec`
    /// by `+trimOffsetSec` and records it; beat/quarter/measure coordinates are untouched.
    static func restoreTimestamps(_ result: ScoreResult, trimOffsetSec d: Double) -> ScoreResult {
        precondition(d.isFinite)
        var out = result
        out.grid = result.grid.shiftingTime(by: d)
        if d != 0 {
            out.notes = result.notes.map { q in
                var s = q
                if q.onsetSec.isFinite { s.onsetSec = q.onsetSec + d }
                if q.offsetSec.isFinite { s.offsetSec = q.offsetSec + d }
                return s
            }
        }
        out.trimOffsetSec = d
        return out
    }

    /// `shift_user_locks`: shifts lock times by `deltaSec` (pass `-trimOffsetSec` to move user locks
    /// into the trimmed frame), dropping non-finite locks and, with `activeHorizonSec` (the trimmed
    /// piece length, `frames * 0.02`), locks outside `[0, horizon)`.
    static func shiftLocks(_ locks: [ReconcilerLock], deltaSec d: Double, activeHorizonSec: Double? = nil) -> [ReconcilerLock] {
        precondition(d.isFinite)
        var out: [ReconcilerLock] = []
        for lk in locks {
            guard lk.timeSec.isFinite else { continue }
            if let e = lk.endTimeSec, !e.isFinite { continue }
            let t0 = d != 0 ? lk.timeSec + d : lk.timeSec
            let t1 = lk.endTimeSec.map { d != 0 ? $0 + d : $0 }
            if let horizon = activeHorizonSec {
                switch lk.kind {
                case .downbeat, .beat:
                    if t0 < 0 || t0 >= horizon { continue }
                default:
                    if let t1, t1 <= 0 { continue }
                    if t0 >= horizon { continue }
                    if let t1, t1 <= t0 { continue }
                }
            }
            out.append(ReconcilerLock(kind: lk.kind, timeSec: t0, endTimeSec: t1))
        }
        return out
    }

    /// Python `round(x, 12)` (correctly rounded to 12 decimals).
    static func round12(_ x: Double) -> Double {
        guard x.isFinite else { return x }
        return Double(String(format: "%.12f", x))!
    }

    /// Python's built-in `min(a, b)`: returns `a` unless `b` is strictly smaller.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }
}

extension BeatGrid {
    /// `BeatGridV2.shift_time`: a copy with every beat time shifted by `d` seconds.
    func shiftingTime(by d: Double) -> BeatGrid {
        precondition(d.isFinite)
        var g = BeatGrid(beatsSec: d == 0 ? beatsSec : beatsSec.map { $0 + d }, downbeatIndices: downbeatIndices,
                         metreSegments: metreSegments, pickupBeats: pickupBeats, tempoBPMMedian: tempoBPMMedian,
                         beatConfidences: beatConfidences, dpScore: dpScore, numCandidates: numCandidates)
        g.pickupBeats = pickupBeats
        g.debug = debug
        return g
    }
}
