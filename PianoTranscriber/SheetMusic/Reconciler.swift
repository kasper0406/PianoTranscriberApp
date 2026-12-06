//
//  Reconciler.swift
//  PianoTranscriber
//
//  Swift wrapper around the midi-to-score v0.1.0 Rust semi-Markov reconciler (C ABI v3,
//  model_utils/ScorerReconciler.xcframework) plus the Python-side bar-level written time
//  signature Viterbi and beat-grid construction (`scorer/m2/reconciler.py`).
//

import Foundation

/// A user correction the reconciler must honour (`UserOverrideLock`). `timeSec`/`endTimeSec` are in
/// the reconciler's (trimmed) time frame; `endTimeSec == nil` means until the end of the piece.
struct ReconcilerLock: Sendable, Equatable {
    enum Kind: Sendable, Equatable {
        case downbeat
        case beat
        /// Pulse grouping id (see `ScorerVocab.pulseGroupingNames`).
        case grouping(Int)
        /// Tempo octave scale, e.g. 0.5 or 2.
        case tempoScale(Double)
        /// Written time signature id (resolved on the Swift side, not by the Rust DP).
        case writtenTS(Int)
    }

    var kind: Kind
    var timeSec: Double
    var endTimeSec: Double?
}

enum ReconcilerError: LocalizedError, Equatable {
    case versionMismatch(found: UInt32, expected: UInt32)
    case invalidArguments
    case infeasibleLocks
    case panic(Int32)

    var errorDescription: String? {
        switch self {
        case .versionMismatch(let found, let expected):
            "The beat reconciler library has ABI version \(found), but version \(expected) is required."
        case .invalidArguments: "The beat reconciler rejected its input."
        case .infeasibleLocks: "No beat grid satisfies the fixed bar lines and metres."
        case .panic(let code): "The beat reconciler failed (status \(code))."
        }
    }
}

enum Reconciler {
    static let requiredABIVersion: UInt32 = 3

    static func checkABIVersion() throws {
        let version = scorer_reconcile_abi_version()
        guard version == requiredABIVersion else {
            throw ReconcilerError.versionMismatch(found: version, expected: requiredABIVersion)
        }
    }

    struct DPResult {
        var beatsSec: [Double]
        var beatConfidences: [Double]
        var downbeatIndices: [Int]
        var barGroupings: [Int]
        var dpScore: Double
        var numCandidates: Int
    }

    /// The locks `reconcile_beats_semi_markov` hands to the Rust DP, in the same form: `_parse_user_locks`
    /// keeps one downbeat / beat lock per frame (the last time given for it, in first-seen order) and
    /// every grouping / tempo-scale lock in order. Written-TS locks are resolved on the Swift side.
    /// A negative end time behaves as in Python (`end = frame + 1`); locks with non-finite times are
    /// dropped (`shift_user_locks` drops them before the reconciler runs in `score_piece_m2`).
    static func cLocks(_ locks: [ReconcilerLock], frames nFrames: Int) -> [ScorerLockV3] {
        func frame(_ t: Double) -> Int { max(0, min(nFrames - 1, Int(roundHalfEven(t * ScorerVocab.frameRateHz)))) }
        var dbFrames: [Int] = [], dbTimes: [Int: Double] = [:]
        var beatFrames: [Int] = [], beatTimes: [Int: Double] = [:]
        var ranged: [ScorerLockV3] = []
        for lock in locks {
            guard lock.timeSec.isFinite, lock.endTimeSec?.isFinite ?? true else { continue }
            let f = frame(lock.timeSec)
            // ffi.rs reads a negative end as open-ended; Python clamps it to `f + 1`, as 0 does here.
            let end = lock.endTimeSec.map { max(0, $0) } ?? -1
            switch lock.kind {
            case .downbeat:
                if dbTimes.updateValue(lock.timeSec, forKey: f) == nil { dbFrames.append(f) }
            case .beat:
                if beatTimes.updateValue(lock.timeSec, forKey: f) == nil { beatFrames.append(f) }
            case .grouping(let g):
                ranged.append(ScorerLockV3(kind: UInt32(SCORER_LOCK_GROUPING), time_sec: lock.timeSec, end_time_sec: end,
                                           int_value: Int32(g), float_value: 0))
            case .tempoScale(let s):
                ranged.append(ScorerLockV3(kind: UInt32(SCORER_LOCK_TEMPO_SCALE), time_sec: lock.timeSec, end_time_sec: end,
                                           int_value: 0, float_value: s))
            case .writtenTS:
                break
            }
        }
        let db = dbFrames.map { ScorerLockV3(kind: UInt32(SCORER_LOCK_DOWNBEAT), time_sec: dbTimes[$0]!, end_time_sec: -1,
                                             int_value: 0, float_value: 0) }
        let beat = beatFrames.map { ScorerLockV3(kind: UInt32(SCORER_LOCK_BEAT), time_sec: beatTimes[$0]!, end_time_sec: -1,
                                                 int_value: 0, float_value: 0) }
        return db + beat + ranged
    }

    /// Runs the Rust DP (`scorer_reconcile_v3`) over the stitched emissions.
    static func runDP(_ em: BeatEmissions, calibration: ScorerCalibration, locks: [ReconcilerLock]) throws -> DPResult {
        try checkABIVersion()
        let rc = calibration.reconciler
        let maxBin = ScorerVocab.numIBIBins - 1
        let tbMin = min(max(0, rc.tempo_band_min_bin), maxBin)
        let tbMax = min(max(0, rc.tempo_band_max_bin), maxBin)
        guard tbMin <= tbMax else { throw ReconcilerError.invalidArguments }
        var cfg = ScorerReconcileConfigV3(
            max_candidates_per_5min: UInt32(rc.max_candidates_per_5min),
            candidate_block_size: UInt32(rc.candidate_block_size),
            beam_width: UInt32(rc.beam_width),
            ibi_weight: rc.ibi_weight,
            grouping_weight: rc.grouping_weight,
            huber_weight: rc.huber_weight,
            huber_delta_bins: rc.huber_delta_bins,
            fermata_cost: rc.fermata_cost,
            metre_change_cost: rc.metre_change_cost,
            event_logodds_scale: rc.event_logodds_scale,
            downbeat_bonus: rc.downbeat_bonus,
            phase_weight: rc.phase_weight,
            phase_resync_cost: rc.phase_resync_cost,
            tempo_band_min_bin: UInt32(tbMin),
            tempo_band_max_bin: UInt32(tbMax),
            global_phase_align: rc.global_phase_align ? 1 : 0
        )
        let cLocks = cLocks(locks, frames: em.frames)
        // Every buffer outlives the call: the C function only reads them and copies its results.
        precondition(em.eventProbs.count == em.frames * 3 && em.ibiProbs.count == em.frames * ScorerVocab.numIBIBins
                     && em.subframe.count == em.frames && em.phaseSC.count == em.frames * 2
                     && em.groupingLogits.count == em.tokens * ScorerVocab.numPulseGroupings
                     && em.tsChangeProbs.count == em.tokens)
        let result: UnsafeMutablePointer<ScorerReconcileResultV3>? = em.eventProbs.withUnsafeBufferPointer { ev in
            em.ibiProbs.withUnsafeBufferPointer { ibi in
                em.subframe.withUnsafeBufferPointer { sub in
                    em.groupingLogits.withUnsafeBufferPointer { grp in
                        em.tsChangeProbs.withUnsafeBufferPointer { chg in
                            em.phaseSC.withUnsafeBufferPointer { ph in
                                cLocks.withUnsafeBufferPointer { lk in
                                    scorer_reconcile_v3(ev.baseAddress, ibi.baseAddress, sub.baseAddress, grp.baseAddress,
                                                        chg.baseAddress, ph.baseAddress, UInt(em.frames), UInt(em.tokens),
                                                        nil, lk.isEmpty ? nil : lk.baseAddress, UInt(lk.count), &cfg)
                                }
                            }
                        }
                    }
                }
            }
        }
        guard let result else { throw ReconcilerError.panic(-2) }
        defer { scorer_reconcile_free_v3(result) }
        let r = result.pointee
        switch r.status_code {
        case SCORER_STATUS_OK: break
        case SCORER_STATUS_INVALID_ARGS: throw ReconcilerError.invalidArguments
        case SCORER_STATUS_INFEASIBLE_LOCKS: throw ReconcilerError.infeasibleLocks
        default: throw ReconcilerError.panic(r.status_code)
        }
        let nb = Int(r.num_beats), nbar = Int(r.num_bars)
        func copy<T>(_ p: UnsafeMutablePointer<T>?, _ n: Int) -> [T] {
            guard let p, n > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: p, count: n))
        }
        return DPResult(
            beatsSec: copy(r.beats_sec, nb),
            beatConfidences: copy(r.beat_confs, nb),
            downbeatIndices: copy(r.downbeat_indices, nbar).map(Int.init),
            barGroupings: copy(r.bar_groupings, nbar).map(Int.init),
            dpScore: r.dp_score,
            numCandidates: Int(r.num_candidates)
        )
    }

    /// `reconcile_beats_semi_markov` (Rust path): beats, bars and metre segments from the Model 1
    /// emissions. `locks` are in the trimmed time frame (see `SilenceTrimming.shiftLocks`).
    static func reconcile(_ em: BeatEmissions, calibration: ScorerCalibration, locks: [ReconcilerLock] = []) throws -> BeatGrid {
        if em.frames < 20 { return .empty }
        let dp = try runDP(em, calibration: calibration, locks: locks)
        if dp.numCandidates < 2 { return .empty }
        return buildGrid(dp, writtenTSLogits: em.writtenTSLogits, tokens: em.tokens, frames: em.frames, locks: locks,
                         writtenTSChangeCost: calibration.reconciler.written_ts_change_cost)
    }

    /// `_build_beat_grid_v2`.
    static func buildGrid(_ dp: DPResult, writtenTSLogits: [Float], tokens: Int, frames: Int?, locks: [ReconcilerLock],
                          writtenTSChangeCost: Double) -> BeatGrid {
        let segments = resolveWrittenTS(beatsSec: dp.beatsSec, downbeatIndices: dp.downbeatIndices,
                                        barGroupings: dp.barGroupings, writtenTSLogits: writtenTSLogits,
                                        tokens: tokens, frames: frames, locks: locks, changeCost: writtenTSChangeCost)
        let ibis = dp.beatsSec.count > 1 ? (1..<dp.beatsSec.count).map { dp.beatsSec[$0] - dp.beatsSec[$0 - 1] } : [0.5]
        let bpm = 60.0 / pyMax(numpyMedian(ibis), 1e-3)
        let nb = dp.beatsSec.count
        var grid = BeatGrid(beatsSec: dp.beatsSec, downbeatIndices: dp.downbeatIndices, metreSegments: segments,
                            pickupBeats: dp.downbeatIndices.first ?? 0, tempoBPMMedian: bpm,
                            beatConfidences: dp.beatConfidences, dpScore: dp.dpScore, numCandidates: dp.numCandidates)
        grid.debug = [
            "dp_score": dp.dpScore,
            "dp_score_per_beat": dp.dpScore / Double(max(1, nb)),
            "num_candidates": Double(dp.numCandidates),
            "num_beats": Double(nb),
            "num_bars": Double(dp.downbeatIndices.count),
            "num_segments": Double(segments.count),
        ]
        return grid
    }

    /// `_compute_tok_stride`: frames per emission token (2 for the 25 Hz Model 1).
    static func tokenStride(frames: Int, tokens: Int) -> Int {
        if tokens <= 0 { return ScorerVocab.m1Stride }
        return max(1, Int(roundHalfEven(Double(frames) / Double(tokens))))
    }

    /// `_resolve_written_ts_per_segment`: bar-level Viterbi choosing among the written time
    /// signatures compatible with each run of bars sharing a pulse grouping (2/2 vs 2/4, ...).
    static func resolveWrittenTS(beatsSec: [Double], downbeatIndices: [Int], barGroupings: [Int],
                                 writtenTSLogits: [Float], tokens nTok: Int, frames: Int?, locks: [ReconcilerLock],
                                 changeCost: Double) -> [MetreSegment] {
        let numBars = downbeatIndices.count
        guard numBars > 0 else { return [.fallback] }

        var runs: [(start: Int, end: Int, grouping: Int)] = []
        var curG = barGroupings[0], curS = 0
        for b in 1..<max(1, numBars) where barGroupings[b] != curG {
            runs.append((curS, b, curG))
            curS = b
            curG = barGroupings[b]
        }
        runs.append((curS, numBars, curG))

        // float64 log-softmax of the written-TS logits per token (25 Hz for Model 1 v6).
        let nW = ScorerVocab.numWrittenTS
        precondition(writtenTSLogits.count == nTok * nW)
        let tokStride = frames.map { tokenStride(frames: $0, tokens: nTok) } ?? ScorerVocab.m1Stride
        var lp = [Double](repeating: 0, count: nTok * nW)
        var row = [Double](repeating: 0, count: nW)
        for t in 0..<nTok {
            var m = -Double.infinity
            for k in 0..<nW { m = max(m, Double(writtenTSLogits[t * nW + k])) }
            for k in 0..<nW { row[k] = Double(writtenTSLogits[t * nW + k]) - m }
            let lse = log(numpyPairwiseSum(row.map { exp($0) }))
            for k in 0..<nW { lp[t * nW + k] = row[k] - lse }
        }

        var segments: [MetreSegment] = []
        for run in runs {
            let compatAll = ScorerVocab.compatibleWrittenTSIDs(run.grouping).filter { $0 < nW }
            let compat = compatAll.isEmpty ? [0] : compatAll
            if compat.count == 1 {
                segments.append(MetreSegment(startBar: run.start, endBar: run.end, pulseGroupingID: run.grouping,
                                             writtenTSID: compat[0],
                                             quartersPerBeat: ScorerVocab.writtenTSQuartersPerBeat(compat[0], grouping: run.grouping),
                                             runnerUpTSID: nil, tsMargin: 10.0))
                continue
            }
            let nRun = run.end - run.start, nC = compat.count
            var barLP = [[Double]](repeating: [Double](repeating: 0, count: nC), count: nRun)
            var barLocked = [Int?](repeating: nil, count: nRun)
            for bi in 0..<nRun {
                let b = run.start + bi
                let tbS = beatsSec[downbeatIndices[b]]
                let tbE = b + 1 < numBars ? beatsSec[downbeatIndices[b + 1]] : beatsSec[beatsSec.count - 1] + 0.5
                let tLo = max(0, min(nTok - 1, Int(roundHalfEven(tbS * ScorerVocab.frameRateHz / Double(tokStride)))))
                let tHi = max(tLo + 1, min(nTok, Int(roundHalfEven(tbE * ScorerVocab.frameRateHz / Double(tokStride)))))
                // np.mean(axis=0): sequential over rows, then one division.
                var acc = [Double](repeating: 0, count: nW)
                for t in tLo..<tHi { for k in 0..<nW { acc[k] += lp[t * nW + k] } }
                for (ci, w) in compat.enumerated() { barLP[bi][ci] = acc[w] / Double(tHi - tLo) }
                for lock in locks {
                    guard case .writtenTS(let value) = lock.kind else { continue }
                    // A bar takes the lock its bar line falls in, as for the grouping lock (and as
                    // the correction UI places sections), not every lock it overlaps: a lock that
                    // starts just before a bar line must not reach the bar before it.
                    let lockEnd = lock.endTimeSec ?? 1e9
                    if tbS >= lock.timeSec - 1e-6 && tbS < lockEnd - 1e-6, let ci = compat.firstIndex(of: value) {
                        barLocked[bi] = ci
                    }
                }
            }

            var dpW = [[Double]](repeating: [Double](repeating: -1e18, count: nC), count: nRun)
            var bpW = [[Int]](repeating: [Int](repeating: 0, count: nC), count: nRun)
            for ci in 0..<nC where barLocked[0] == nil || barLocked[0] == ci { dpW[0][ci] = barLP[0][ci] }
            if nRun > 1 {
                for bi in 1..<nRun {
                    for ci in 0..<nC {
                        if let locked = barLocked[bi], locked != ci { continue }
                        var best = -1e18, bestPrev = 0
                        for prev in 0..<nC {
                            let pen = (prev == ci || barLocked[bi] != nil) ? 0.0 : changeCost
                            let cand = dpW[bi - 1][prev] + barLP[bi][ci] - pen
                            if cand > best { best = cand; bestPrev = prev }
                        }
                        dpW[bi][ci] = best
                        bpW[bi][ci] = bestPrev
                    }
                }
            }
            var decoded = [Int](repeating: 0, count: nRun)
            decoded[nRun - 1] = argmaxFirst(dpW[nRun - 1])
            if nRun >= 2 {
                for bi in stride(from: nRun - 2, through: 0, by: -1) { decoded[bi] = bpW[bi + 1][decoded[bi + 1]] }
            }

            var subStart = 0
            for bi in 1...nRun where bi == nRun || decoded[bi] != decoded[subStart] {
                let wIdx = decoded[subStart]
                let best = compat[wIdx]
                var means = [Double](repeating: 0, count: nC)
                for r in subStart..<bi { for c in 0..<nC { means[c] += barLP[r][c] } }
                means = means.map { $0 / Double(bi - subStart) }
                let bestScore = means[wIdx]
                // Python: sorted(((score, ts_id) ...), reverse=True)[0]
                var runner: (score: Double, ts: Int) = (-Double.infinity, -1)
                for c in 0..<nC where c != wIdx {
                    let candidate: (score: Double, ts: Int) = (means[c], compat[c])
                    if runner.ts < 0 || candidate.score > runner.score
                        || (candidate.score == runner.score && candidate.ts > runner.ts) {
                        runner = candidate
                    }
                }
                segments.append(MetreSegment(startBar: run.start + subStart, endBar: run.start + bi,
                                             pulseGroupingID: run.grouping, writtenTSID: best,
                                             quartersPerBeat: ScorerVocab.writtenTSQuartersPerBeat(best, grouping: run.grouping),
                                             runnerUpTSID: runner.ts, tsMargin: bestScore - runner.score))
                subStart = bi
            }
        }
        return segments
    }

    static func argmaxFirst(_ v: [Double]) -> Int {
        var best = 0
        for i in 1..<max(1, v.count) where v[i] > v[best] { best = i }
        return best
    }
}
