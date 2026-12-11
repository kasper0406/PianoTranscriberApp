//
//  OutputLimiter.swift
//  PianoTranscriber
//
//  The app's output bus: a transparent lookahead peak limiter after everything that plays (the
//  piano and the original recording, through the main mixer) and ahead of the output, and the
//  place where the transport's cuts (seek, pause, a change of what is heard) are faded and flushed.
//
//  It is purely a ceiling. The piano reaches the app's loudness on its own branch: the engine
//  plays at its calibrated level (0 dB), where it is clean and its safety clipper idle, and the
//  piano unit raises it by the gain measured for its preset (`PianoVoicing`); the original
//  recording enters the mixer at its own level. The loudest piano playing would then pass full
//  scale, so the bus holds the mix under -1 dBTP: it looks 3 ms ahead and lowers the gain
//  smoothly before a peak arrives, rather than bending the waveform at the peak as a clipper does.
//  Where nothing needs limiting it passes its input through bit for bit.
//
//  `PeakLimiter` is the signal processing, plain Swift over raw buffers, real-time safe (no
//  allocation, locks or reference counting once built). `OutputLimiterUnit` wraps it as an
//  in-process effect audio unit whose render block is Objective-C (`AudioRenderShim.m`) calling
//  the C entry points at the end of this file.
//
//  Apple's peak limiter (`kAudioUnitSubType_PeakLimiter`) was measured on Rush E first. It is
//  clean, but its ceiling is full scale on samples, not a settable true-peak ceiling: its output
//  reached +0.03 dBTP and, converted to 44.1 kHz, put 13 to 38 samples past full scale; it would
//  need a gain stage after it for headroom. Its release stops at 40 ms, so on long loud passages
//  the gain follows every chord. This one holds -1 dBTP itself, recovers more slowly, reports
//  what it did, and can be cut and flushed exactly when the transport changes its sources.
//

import Accelerate
import AVFoundation
import AudioToolbox
import Foundation
import Synchronization

/// Stereo-linked lookahead peak limiter that holds the reconstructed (true) peak of its output
/// under a ceiling. Unity gain: where no peak needs limiting the output is the input, bit for bit,
/// `latency` frames later.
///
/// For each frame the detector estimates the true peak of the interval between the inputs
/// `interpolatorLag` and `interpolatorLag - 1` frames back, on both channels: the two samples and
/// 16 points between them from a 24-tap Kaiser-windowed sinc. The gain that would bring that peak
/// to the target is held as the smallest over the gain ramp and `hold`, recovers exponentially
/// (`release`), and is smoothed by two moving averages, so it has settled `settleFrames` frames
/// before the interval reaches the output and stays there until after the interpolator's reach
/// on the other side. The delayed signal is multiplied by that gain.
///
/// The contract (pinned by tests that reconstruct the output with a long windowed sinc, not with
/// this detector): for input band-limited to 20 kHz the output's true peak is at most the
/// ceiling, to within 0.01 dB. The detector under-reads a band-limited peak by at most
/// `detectorTolerance` below 20 kHz (two tones at 18 and 20 kHz with coinciding maxima between
/// samples), and the target sits that far under the ceiling; a periodic signal built to defeat it
/// reaches -0.998 dBTP at a -1 dBTP ceiling. Above 20 kHz nothing is promised: 24 taps cannot
/// resolve a peak near Nyquist, and a strong 22 kHz tone with a weaker 18 kHz one has been shown to
/// reach +0.6 dBTP. The piano puts next to nothing there (measured on five reference pieces at the
/// app's level: 88 to 94 dB under their total power, peaks under -71 dBFS).
/// Non-finite input is treated as silence and anything beyond ±`inputLimit` as that limit, so
/// neither can reach the output or the limiter's state.
struct PeakLimiter: ~Copyable {
    struct Settings: Equatable, Sendable {
        /// Largest true peak let through, in dBTP.
        let ceilingDB: Float
        /// Length of the gain ramp ahead of a peak, in seconds.
        let attack: Double
        /// How long the gain stays down after the peak that needed it, before it recovers.
        let hold: Double
        /// Time constant of the recovery, in seconds.
        let release: Double

        /// What the app plays through. The ramp of 2.8 ms is short enough to keep a chord's
        /// attack; with the detector's 12 frames and 2 frames of settling it makes the bus's delay
        /// 148 frames (3.08 ms) at 48 kHz. The gain stays down for 20 ms after the peak that
        /// needed it, longer than half a period of the lowest A (27.5 Hz), so it does not ripple
        /// within a bass cycle; it then recovers with a time constant of 300 ms, so on long loud
        /// passages it follows the phrase rather than each chord.
        static let app = Settings(ceilingDB: -1, attack: 0.002_833, hold: 0.020, release: 0.300)
    }

    let settings: Settings
    let sampleRate: Double
    /// Frames from input to output.
    let latency: Int

    /// The ceiling as a linear amplitude, lowered by the detector's tolerance.
    private let target: Float
    private let releaseDecay: Double
    private let holdFrames: Int
    private let boxA: Int
    private let boxB: Int

    // The interpolator's input: for the left channel, then the right, the last `taps - 1` inputs
    // followed by the chunk being processed, back to back, so that one pass over it filters both.
    // The last inputs of each channel are kept between chunks. Then a phase's output, and the
    // true peak per frame.
    private let work: UnsafeMutablePointer<Float>
    private let historyLeft: UnsafeMutablePointer<Float>
    private let historyRight: UnsafeMutablePointer<Float>
    private let phaseOutput: UnsafeMutablePointer<Float>
    private let peaks: UnsafeMutablePointer<Float>
    // Delay line, per channel.
    private let delay: UnsafeMutablePointer<Float>
    private var delayIndex = 0
    // Sliding minimum of the gain each frame needs (monotonic queue over the hold window).
    private let queueValues: UnsafeMutablePointer<Float>
    private let queueFrames: UnsafeMutablePointer<Int>
    private var queueHead = 0
    private var queueCount = 0
    private var frame = 0
    // Release, then the two moving averages, in Double: in Float the release's step rounds away
    // before the envelope comes within `snap` of its target, and the gain would stay a hair under 1.
    private var envelope: Double = 1
    private let ringA: UnsafeMutablePointer<Double>
    private let ringB: UnsafeMutablePointer<Double>
    private var indexA = 0
    private var indexB = 0
    private var sumA: Double
    private var sumB: Double

    /// Lowest gain applied since the last `takeStatistics()`, and frames lowered by more than
    /// 0.1 dB (the gain's recovery takes a few seconds to come back to exactly 1, and a frame
    /// in that tail is not one the limiter is audibly acting on).
    private var lowestGain: Float = 1
    private var limitedFrames = 0
    private static let audible: Float = 0.988_553

    /// The interpolator: `phases` points between two samples, each from `taps` inputs.
    static let taps = 24
    static let phases = 16
    /// How far the interpolator's window lags the newest input: its points lie between inputs
    /// `interpolatorLag` and `interpolatorLag - 1` frames back.
    static let interpolatorLag = taps / 2
    /// Frames by which the gain has settled before the interval it was lowered for is output.
    static let settleFrames = 2
    /// The most the detector under-reads the true peak of input band-limited to 20 kHz, in dB.
    static let detectorTolerance: Float = 0.04
    /// Inputs beyond this magnitude (+120 dBFS) are taken as it.
    static let inputLimit: Float = 1e6
    private static let kaiserBeta = 6.2
    private static let delayCapacity = 1024
    /// Frames processed at a time (the scratch buffers' size).
    static let chunk = 512
    /// Coefficients, one row of `taps` per phase, oldest input first.
    private let coefficients: UnsafeMutablePointer<Float>
    /// The largest sum of absolute coefficients of a phase: no point the interpolator puts
    /// between samples can exceed the largest input in its window times this.
    private let coefficientBound: Float
    /// Recovery stops this close to its target and jumps to it.
    private static let snap = 1e-6

    init(settings: Settings = .app, sampleRate: Double) {
        self.settings = settings
        self.sampleRate = sampleRate
        target = Float(pow(10, Double(settings.ceilingDB - Self.detectorTolerance) / 20))
        releaseDecay = exp(-1 / (max(settings.release, 1e-4) * sampleRate))
        holdFrames = max(Int((settings.hold * sampleRate).rounded()), 0)
        // Two averages of a frames and b frames span a + b - 1 frames.
        boxA = Self.averageLength(attack: settings.attack, sampleRate: sampleRate)
        boxB = boxA
        latency = Self.latency(settings: settings, sampleRate: sampleRate)
        precondition(latency < Self.delayCapacity, "lookahead too long")

        let taps = Self.taps
        work = .allocate(capacity: 2 * (taps - 1 + Self.chunk))
        historyLeft = .allocate(capacity: taps - 1)
        historyRight = .allocate(capacity: taps - 1)
        phaseOutput = .allocate(capacity: 2 * Self.chunk + taps - 1)
        peaks = .allocate(capacity: Self.chunk)
        delay = .allocate(capacity: 2 * Self.delayCapacity)
        // The hold window must also cover the interpolator's reach after the peak.
        let window = boxA + boxB + holdFrames
        queueValues = .allocate(capacity: window + 1)
        queueFrames = .allocate(capacity: window + 1)
        ringA = .allocate(capacity: boxA)
        ringB = .allocate(capacity: boxB)
        sumA = Double(boxA)
        sumB = Double(boxB)
        coefficients = .allocate(capacity: Self.phases * taps)
        var bound: Float = 0
        for phase in 0..<Self.phases {
            let row = Self.interpolator(phase: phase)
            for (tap, value) in row.enumerated() {
                coefficients[phase * taps + tap] = value
            }
            bound = max(bound, row.reduce(0) { $0 + abs($1) })
        }
        coefficientBound = bound
        reset()
    }

    /// Phase `phase` of the interpolator: the point `(phase + 0.5) / phases` of the way from the
    /// input `taps / 2` frames back to the next one, as weights of the last `taps` inputs, oldest
    /// first; a Kaiser-windowed sinc, normalised to unity gain at DC.
    static func interpolator(phase: Int) -> [Float] {
        func besselI0(_ x: Double) -> Double {
            var sum = 1.0, term = 1.0, k = 1.0
            while term > 1e-17 * sum {
                term *= (x / (2 * k)) * (x / (2 * k))
                sum += term
                k += 1
            }
            return sum
        }
        let half = Double(taps) / 2
        let offset = (Double(phase) + 0.5) / Double(phases)
        // Input k (0 oldest) sits `k - (half - 1)` frames after the interval's start.
        let weights = (0..<taps).map { k -> Double in
            let t = offset - Double(k - Int(half) + 1)
            let sinc = t == 0 ? 1 : sin(.pi * t) / (.pi * t)
            let r = t / half
            let window = r * r < 1 ? besselI0(kaiserBeta * (1 - r * r).squareRoot()) / besselI0(kaiserBeta) : 0
            return sinc * window
        }
        let sum = weights.reduce(0, +)
        return weights.map { Float($0 / sum) }
    }

    private static func averageLength(attack: Double, sampleRate: Double) -> Int {
        max(Int((attack * sampleRate / 2).rounded()), 1)
    }

    /// Frames from input to output with `settings` at `sampleRate`: a peak between the inputs
    /// `interpolatorLag` and `interpolatorLag - 1` frames back is seen `interpolatorLag` frames
    /// late, the gain for it has settled `boxA + boxB - 2` frames after that, and it is output
    /// `settleFrames` later still.
    static func latency(settings: Settings, sampleRate: Double) -> Int {
        2 * averageLength(attack: settings.attack, sampleRate: sampleRate) - 2 + interpolatorLag + settleFrames
    }

    deinit {
        work.deallocate()
        historyLeft.deallocate()
        historyRight.deallocate()
        phaseOutput.deallocate()
        peaks.deallocate()
        delay.deallocate()
        queueValues.deallocate()
        queueFrames.deallocate()
        ringA.deallocate()
        ringB.deallocate()
        coefficients.deallocate()
    }

    /// Frames over which the smallest needed gain is held: the gain ramp, the settling, the
    /// interpolator's reach past the interval, and `hold`.
    private var window: Int { boxA + boxB + holdFrames }

    /// Forgets everything: silence in the delay line, no gain reduction.
    @_optimize(speed)
    mutating func reset() {
        historyLeft.update(repeating: 0, count: Self.taps - 1)
        historyRight.update(repeating: 0, count: Self.taps - 1)
        delay.update(repeating: 0, count: 2 * Self.delayCapacity)
        delayIndex = 0
        queueHead = 0
        queueCount = 0
        envelope = 1
        ringA.update(repeating: 1, count: boxA)
        ringB.update(repeating: 1, count: boxB)
        indexA = 0
        indexB = 0
        sumA = Double(boxA)
        sumB = Double(boxB)
    }

    /// The lowest gain applied (1: none) and the frames lowered by more than 0.1 dB since the last call.
    @_optimize(speed)
    mutating func takeStatistics() -> (lowestGain: Float, limitedFrames: Int) {
        defer {
            lowestGain = 1
            limitedFrames = 0
        }
        return (lowestGain, limitedFrames)
    }

    /// Processes `frames` frames; the output may be the input (in place). `gains`, if given,
    /// receives the gain applied to each output frame.
    @_optimize(speed)
    mutating func process(left inLeft: UnsafePointer<Float>, right inRight: UnsafePointer<Float>,
                          into outLeft: UnsafeMutablePointer<Float>, _ outRight: UnsafeMutablePointer<Float>,
                          frames: Int, gains: UnsafeMutablePointer<Float>? = nil) {
        var done = 0
        while done < frames {
            let count = min(Self.chunk, frames - done)
            var chunkGains: UnsafeMutablePointer<Float>?
            if let gains { chunkGains = gains + done }
            processChunk(left: inLeft + done, right: inRight + done, into: outLeft + done, outRight + done,
                         frames: count, gains: chunkGains)
            done += count
        }
    }

    /// `input` as the limiter takes it: non-finite samples as silence, anything louder than
    /// `inputLimit` as that.
    @inline(__always) @_optimize(speed)
    private static func sanitize(_ input: UnsafePointer<Float>, into output: UnsafeMutablePointer<Float>, count: Int) {
        let limit = inputLimit
        // `while`, not `for in`, here and on the rest of the render path: unoptimised builds
        // iterate a range through generic code that allocates.
        var i = 0
        while i < count {
            let value = input[i]
            output[i] = value.isFinite ? (value > limit ? limit : (value < -limit ? -limit : value)) : 0
            i += 1
        }
    }

    @_optimize(speed)
    private mutating func processChunk(left inLeft: UnsafePointer<Float>, right inRight: UnsafePointer<Float>,
                                       into outLeft: UnsafeMutablePointer<Float>, _ outRight: UnsafeMutablePointer<Float>,
                                       frames: Int, gains: UnsafeMutablePointer<Float>?) {
        let taps = Self.taps
        let history = taps - 1
        let count = vDSP_Length(frames)

        // The signal after each channel's last `history` inputs.
        let workLeft = work
        let workRight = work + history + frames
        workLeft.update(from: historyLeft, count: history)
        workRight.update(from: historyRight, count: history)
        Self.sanitize(inLeft, into: workLeft + history, count: frames)
        Self.sanitize(inRight, into: workRight + history, count: frames)
        historyLeft.update(from: workLeft + frames, count: history)
        historyRight.update(from: workRight + frames, count: history)

        // The true peak around each frame, between the inputs `lag` and `lag - 1` frames back:
        // both samples and the points the interpolator puts between them, on both channels.
        // Accelerate rather than a loop keeps Debug builds as cheap to play as Release ones; and
        // it filters element by element (a fused multiply-add per tap, in a fixed order), so a
        // frame's value does not depend on where a buffer starts or ends, as `vDSP_conv`'s does
        // in the last bit. Where nothing in reach can come near the target, no frame needs a gain
        // under 1 whatever the interpolator would say, and it is skipped.
        let lag = Self.interpolatorLag
        let passLength = vDSP_Length(2 * frames + history)
        var loudest: Float = 0
        vDSP_maxmgv(work, 1, &loudest, passLength + vDSP_Length(taps - 1))
        if loudest * coefficientBound * 1.000_1 < target {
            peaks.update(repeating: 0, count: frames)
        } else {
            vDSP_vmaxmg(workLeft + history - lag, 1, workLeft + history - lag + 1, 1, peaks, 1, count)
            vDSP_vmaxmg(peaks, 1, workRight + history - lag, 1, peaks, 1, count)
            vDSP_vmaxmg(peaks, 1, workRight + history - lag + 1, 1, peaks, 1, count)
            // Output i of a pass uses work[i ..< i + taps]: the left channel's frames are outputs
            // 0 ..< frames, the right's start at `history + frames`; those between straddle the two.
            var phase = 0
            while phase < Self.phases {
                let c = coefficients + phase * taps
                vDSP_vsmul(work, 1, c, phaseOutput, 1, passLength)
                var tap = 1
                while tap < taps {
                    vDSP_vsma(work + tap, 1, c + tap, phaseOutput, 1, phaseOutput, 1, passLength)
                    tap += 1
                }
                vDSP_vmaxmg(peaks, 1, phaseOutput, 1, peaks, 1, count)
                vDSP_vmaxmg(peaks, 1, phaseOutput + history + frames, 1, peaks, 1, count)
                phase += 1
            }
        }

        let capacity = window + 1
        let mask = Self.delayCapacity - 1
        let delayLeft = delay
        let delayRight = delay + Self.delayCapacity
        let target = self.target
        var index = 0
        while index < frames {
            let peak = peaks[index]
            let needed: Float = peak > target ? target / peak : 1

            // The smallest gain needed over the window.
            while queueCount > 0 {
                let back = (queueHead + queueCount - 1) % capacity
                guard queueValues[back] >= needed else { break }
                queueCount -= 1
            }
            let slot = (queueHead + queueCount) % capacity
            queueValues[slot] = needed
            queueFrames[slot] = frame
            queueCount += 1
            if queueFrames[queueHead] <= frame - window {
                queueHead = queueHead == capacity - 1 ? 0 : queueHead + 1
                queueCount -= 1
            }
            let held = Double(queueValues[queueHead])
            frame += 1

            // Down at once, back up exponentially, and exactly to where it is going.
            if held <= envelope {
                envelope = held
            } else {
                envelope = held - (held - envelope) * releaseDecay
                if held - envelope < Self.snap {
                    envelope = held
                }
            }

            // Two moving averages: an S-shaped ramp of boxA + boxB - 1 frames. The sums are
            // recomputed whenever their ring wraps, so they cannot drift, and a run of 1s averages
            // to exactly 1.
            sumA += envelope - ringA[indexA]
            ringA[indexA] = envelope
            indexA += 1
            if indexA == boxA {
                indexA = 0
                sumA = 0
                var i = 0
                while i < boxA { sumA += ringA[i]; i += 1 }
            }
            let averaged = sumA / Double(boxA)
            sumB += averaged - ringB[indexB]
            ringB[indexB] = averaged
            indexB += 1
            if indexB == boxB {
                indexB = 0
                sumB = 0
                var i = 0
                while i < boxB { sumB += ringB[i]; i += 1 }
            }
            let gain = min(Float(sumB / Double(boxB)), 1)

            delayLeft[delayIndex] = workLeft[history + index]
            delayRight[delayIndex] = workRight[history + index]
            let read = (delayIndex - latency) & mask
            delayIndex = (delayIndex + 1) & mask
            if gain < 1 {
                outLeft[index] = delayLeft[read] * gain
                outRight[index] = delayRight[read] * gain
                if gain < Self.audible { limitedFrames += 1 }
                lowestGain = min(lowestGain, gain)
            } else {
                outLeft[index] = delayLeft[read]
                outRight[index] = delayRight[read]
            }
            gains?[index] = gain
            index += 1
        }
    }
}

/// What the output bus's render block measured since `OutputLimiterUnit.takeStatistics()`: the
/// limiter's action, and the render time of the whole graph (the bus pulls the mixer, and with it
/// the piano and the original audio, inside its own render).
struct OutputBusStatistics: Sendable {
    /// The most the limiter lowered the gain, in dB (0: it never acted).
    var maximumReductionDB: Float = 0
    /// Frames it lowered the gain on by more than 0.1 dB, and frames rendered.
    var limitedFrames = 0
    var frames = 0
    /// Render calls, and seconds spent rendering the graph.
    var buffers = 0
    var renderSeconds = 0.0
    /// Render time over the buffer's duration, for the slowest buffer.
    var peakLoad = 0.0
    /// Buffers whose render took longer than their duration.
    var overruns = 0
    /// Largest buffer rendered, in frames.
    var bufferFrames = 0

    var limitedShare: Double { frames > 0 ? Double(limitedFrames) / Double(frames) : 0 }
    var audioSeconds: Double { Double(frames) / ModelledPianoUnit.sampleRate }
    /// Render time over audio time: the share of real time the whole graph needs.
    var averageLoad: Double { audioSeconds > 0 ? renderSeconds / audioSeconds : 0 }

    mutating func merge(_ other: OutputBusStatistics) {
        maximumReductionDB = max(maximumReductionDB, other.maximumReductionDB)
        limitedFrames += other.limitedFrames
        frames += other.frames
        buffers += other.buffers
        renderSeconds += other.renderSeconds
        peakLoad = max(peakLoad, other.peakLoad)
        overruns += other.overruns
        bufferFrames = max(bufferFrames, other.bufferFrames)
    }
}

/// Everything the bus's render functions touch, in one allocation. The atomics are shared with
/// the main thread; the rest is written by the main thread only while no render can be in flight
/// (`allocateRenderResources`), and otherwise by the audio thread only.
private struct BusRenderState: ~Copyable {
    /// The limiter of the current render resources; built from the unit's immutable settings.
    var limiter: UnsafeMutablePointer<PeakLimiter>?
    /// The pulled input: a two-buffer list pointing at `inputLeft` and `inputRight`.
    let inputList = AudioBufferList.allocate(maximumBuffers: 2).unsafeMutablePointer
    var inputLeft: UnsafeMutablePointer<Float>?
    var inputRight: UnsafeMutablePointer<Float>?
    var outputLeft: UnsafeMutablePointer<Float>?
    var outputRight: UnsafeMutablePointer<Float>?
    var maximumFrames: AUAudioFrameCount = 0
    /// Render-clock ticks per frame at the bus's rate.
    var ticksPerFrame = 0.0

    // The transport's cuts (see `OutputLimiterUnit.beginCut()`).
    let cutsBegun = Atomic<UInt64>(0)
    let cutsEnded = Atomic<UInt64>(0)
    /// Whether the last cut to end asked for a fade-in.
    let fadeInRequest = Atomic<Bool>(false)
    /// The host time a cut ends at (0: when it ends).
    let liveAtHostTime = Atomic<UInt64>(0)
    /// The longest a cut waits for its host time: 1 s.
    var maximumWaitTicks: UInt64 = 0
    /// Main thread → audio thread: forget everything at once, before the next buffer (`reset()`).
    let resetRequest = Atomic<Bool>(false)
    // Audio thread only.
    var seenCuts: UInt64 = 0
    /// Whether the sources' audio is played (no cut under way), for this buffer and the last.
    var live = true
    /// The frame of this buffer from which the sources are played: a cut that ends at a host time
    /// within the buffer ends on that frame.
    var liveFromFrame = 0
    /// A cut began since the last buffer: fade out what is committed, then start afresh.
    var startFadeOut = false
    /// The fade's length, and a raised-cosine ramp from 0 to 1 over it.
    var fadeLength = 0
    var ramp: UnsafeMutablePointer<Float>?
    /// What was committed when the last cut began (the delay line, limited and faded out), still
    /// to be played from `fadePosition`.
    var fadeLeft: UnsafeMutablePointer<Float>?
    var fadeRight: UnsafeMutablePointer<Float>?
    var fadeRemaining = 0
    var fadePosition = 0
    /// Scratch for the delay line's last frames when a fade begins.
    var committedLeft: UnsafeMutablePointer<Float>?
    var committedRight: UnsafeMutablePointer<Float>?
    /// The fade-in is armed: it starts where the cut ends, or, for a cut that ended without a host
    /// time (`fadeInAtSound`: sources that start when they can, not on a given frame), at the
    /// first input frame that is not silent.
    var fadeInArmed = false
    var fadeInAtSound = false
    var fadeInPosition = 0
    /// `fadeLength` frames of silence, to flush the delay line.
    var zeros: UnsafeMutablePointer<Float>?

    // Statistics, accumulated by the audio thread and taken by the main thread.
    /// The lowest gain applied, as Float bits (positive floats order as their bits do).
    let lowestGainBits = Atomic<UInt32>(Float(1).bitPattern)
    let limitedFrames = Atomic<UInt64>(0)
    let frames = Atomic<UInt64>(0)
    let buffers = Atomic<UInt64>(0)
    let renderTicks = Atomic<UInt64>(0)
    let overruns = Atomic<UInt64>(0)
    /// Peak load in millionths of the buffer's duration.
    let peakLoadMillionths = Atomic<UInt64>(0)
    let bufferFrames = Atomic<UInt32>(0)

    func freeBuffers() {
        if let limiter {
            limiter.deinitialize(count: 1)
            limiter.deallocate()
        }
        for buffer in [inputLeft, inputRight, outputLeft, outputRight, ramp, fadeLeft, fadeRight, committedLeft, committedRight, zeros] {
            buffer?.deallocate()
        }
    }
}

/// The output bus: the stereo-linked true-peak limiter as an in-process effect audio unit, stereo
/// in, stereo out, at any rate (the app runs it at the piano engine's 48 kHz). Its settings are
/// fixed when it is made, so the latency it reports is always the one it renders with.
///
/// It also owns the transport's discontinuities. Between `beginCut()` and `endCut(fadeIn:)` the
/// transport stops, moves, silences and restarts its sources from the main thread, in any order;
/// at the first buffer after `beginCut()` the bus fades out what it had committed (the 3 ms in its
/// delay line, limited as they would have been) and starts afresh, without the gain reduction of
/// what came before, and until the cut ends it plays nothing of its input, whatever the sources
/// render meanwhile. After the cut it plays its input again, optionally faded in (a recording
/// started mid-signal, or a change of what is heard): from the frame the cut ends on, if it ends
/// at a host time, otherwise from the first frame that is not silent.
final class OutputLimiterUnit: PTOutputBusAudioUnitBase {
    static let componentDescription = AudioComponentDescription(
        componentType: kAudioUnitType_Effect,
        componentSubType: fourCharCode("olim"),
        componentManufacturer: fourCharCode("PTrn"),
        componentFlags: 0,
        componentFlagsMask: 0)

    private static let registration: Void = {
        AUAudioUnit.registerSubclass(OutputLimiterUnit.self, as: componentDescription, name: "PianoTranscriber: Output Limiter", version: 1)
    }()

    /// A new effect node for an `AVAudioEngine`, with its unit.
    @MainActor
    static func makeEffect() -> (node: AVAudioUnitEffect, unit: OutputLimiterUnit) {
        _ = registration
        let node = AVAudioUnitEffect(audioComponentDescription: componentDescription)
        guard let unit = node.auAudioUnit as? OutputLimiterUnit else {
            fatalError("The output limiter's audio unit did not instantiate in process")
        }
        return (node, unit)
    }

    /// What the limiter does: fixed for the unit's lifetime.
    let settings = PeakLimiter.Settings.app

    private let state: UnsafeMutablePointer<BusRenderState>
    private let inputBus: AUAudioUnitBus
    private let outputBus: AUAudioUnitBus
    private var _inputBusses: AUAudioUnitBusArray!
    private var _outputBusses: AUAudioUnitBusArray!
    /// Seconds per `mach_absolute_time` tick.
    private let secondsPerTick: Double

    override init(componentDescription: AudioComponentDescription, options: AudioComponentInstantiationOptions = []) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2)!
        inputBus = try AUAudioUnitBus(format: format)
        outputBus = try AUAudioUnitBus(format: format)
        inputBus.maximumChannelCount = 2
        outputBus.maximumChannelCount = 2
        state = .allocate(capacity: 1)
        state.initialize(to: BusRenderState())
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        secondsPerTick = Double(timebase.numer) / Double(timebase.denom) * 1e-9
        try super.init(componentDescription: componentDescription, options: options)
        renderState = UnsafeMutableRawPointer(state)
        _inputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [inputBus])
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
        maximumFramesToRender = 4096
    }

    deinit {
        state.pointee.freeBuffers()
        free(state.pointee.inputList)
        state.deinitialize(count: 1)
        state.deallocate()
    }

    override var inputBusses: AUAudioUnitBusArray { _inputBusses }
    override var outputBusses: AUAudioUnitBusArray { _outputBusses }
    override var channelCapabilities: [NSNumber]? { [2, 2] }

    override func shouldChange(to format: AVAudioFormat, for bus: AUAudioUnitBus) -> Bool {
        format.channelCount == 2 && super.shouldChange(to: format, for: bus)
    }

    /// The delay the lookahead adds, in seconds, at the output bus's rate.
    override var latency: TimeInterval {
        let rate = outputBus.format.sampleRate
        return Double(PeakLimiter.latency(settings: settings, sampleRate: rate)) / rate
    }

    override var tailTime: TimeInterval { latency }

    override func allocateRenderResources() throws {
        guard inputBus.format.sampleRate == outputBus.format.sampleRate else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FormatNotSupported))
        }
        try super.allocateRenderResources()
        // No render is in flight while resources are allocated.
        state.pointee.freeBuffers()
        let frames = Int(maximumFramesToRender)
        let rate = outputBus.format.sampleRate
        let limiter = UnsafeMutablePointer<PeakLimiter>.allocate(capacity: 1)
        limiter.initialize(to: PeakLimiter(settings: settings, sampleRate: rate))
        let fadeLength = limiter.pointee.latency
        state.pointee.limiter = limiter
        state.pointee.inputLeft = .allocate(capacity: frames)
        state.pointee.inputRight = .allocate(capacity: frames)
        state.pointee.outputLeft = .allocate(capacity: frames)
        state.pointee.outputRight = .allocate(capacity: frames)
        state.pointee.maximumFrames = maximumFramesToRender
        state.pointee.ticksPerFrame = 1 / (rate * secondsPerTick)
        state.pointee.maximumWaitTicks = UInt64(1 / secondsPerTick)
        state.pointee.fadeLength = fadeLength
        let ramp = UnsafeMutablePointer<Float>.allocate(capacity: fadeLength)
        for i in 0..<fadeLength {
            ramp[i] = Float(0.5 - 0.5 * cos(Double.pi * (Double(i) + 0.5) / Double(fadeLength)))
        }
        state.pointee.ramp = ramp
        state.pointee.fadeLeft = .allocate(capacity: fadeLength)
        state.pointee.fadeRight = .allocate(capacity: fadeLength)
        state.pointee.committedLeft = .allocate(capacity: fadeLength)
        state.pointee.committedRight = .allocate(capacity: fadeLength)
        state.pointee.zeros = .allocate(capacity: fadeLength)
        state.pointee.zeros!.initialize(repeating: 0, count: fadeLength)
        state.pointee.fadeRemaining = 0
        state.pointee.fadePosition = 0
        state.pointee.fadeInArmed = false
        state.pointee.startFadeOut = false
        state.pointee.seenCuts = state.pointee.cutsBegun.load(ordering: .acquiring)
        state.pointee.live = state.pointee.cutsEnded.load(ordering: .acquiring) == state.pointee.seenCuts
    }

    // MARK: - Transport (main thread)

    /// The transport is about to change its sources (stop, seek, restart, change what is heard):
    /// from the next buffer the bus fades out what it committed and plays nothing of its input
    /// until `endCut(fadeIn:)`. Every `beginCut()` needs its `endCut(fadeIn:)`.
    func beginCut() {
        state.pointee.cutsBegun.add(1, ordering: .releasing)
    }

    /// The sources are in their new state: the bus plays its input again, starting afresh.
    /// `fadeIn`: fade it in over the bus's fade length (for a source that starts mid-signal), from
    /// the frame for `hostTime` if given, else from its first frame that is not silent (a source
    /// that starts when it can); otherwise it is played as it comes (sources that
    /// start from silence, such as the piano after its all-off). `hostTime` (`mach_absolute_time`
    /// ticks, 0: now): the cut lasts until the frame rendered for that time, so that sources
    /// started at that time are heard from it together.
    func endCut(fadeIn: Bool, atHostTime hostTime: UInt64 = 0) {
        state.pointee.fadeInRequest.store(fadeIn, ordering: .releasing)
        state.pointee.liveAtHostTime.store(hostTime, ordering: .releasing)
        state.pointee.cutsEnded.add(1, ordering: .releasing)
    }

    /// Forgets the delay line and any gain reduction, before the next buffer, without a fade
    /// (the audio engine's reset: nothing is playing).
    override func reset() {
        super.reset()
        state.pointee.resetRequest.store(true, ordering: .releasing)
    }

    /// What the render block measured since the last call, which starts a new measurement.
    func takeStatistics() -> OutputBusStatistics {
        let state = state
        let lowest = Float(bitPattern: state.pointee.lowestGainBits.exchange(Float(1).bitPattern, ordering: .relaxed))
        return OutputBusStatistics(
            maximumReductionDB: lowest < 1 ? -20 * log10(lowest) : 0,
            limitedFrames: Int(state.pointee.limitedFrames.exchange(0, ordering: .relaxed)),
            frames: Int(state.pointee.frames.exchange(0, ordering: .relaxed)),
            buffers: Int(state.pointee.buffers.exchange(0, ordering: .relaxed)),
            renderSeconds: Double(state.pointee.renderTicks.exchange(0, ordering: .relaxed)) * secondsPerTick,
            peakLoad: Double(state.pointee.peakLoadMillionths.exchange(0, ordering: .relaxed)) / 1e6,
            overruns: Int(state.pointee.overruns.exchange(0, ordering: .relaxed)),
            bufferFrames: Int(state.pointee.bufferFrames.exchange(0, ordering: .relaxed)))
    }
}

// MARK: - Render (audio thread)

// Called by the render block of `PTOutputBusAudioUnitBase` (AudioRenderShim.m): first
// `pt_bus_prepare`, then the pull of the input into the list it returns, then `pt_bus_process`.
// Raw pointers only; no allocation, reference counting, Objective-C messaging or lock. The render
// path is optimised in every build (`@_optimize(speed)`): unoptimised Swift allocates in generic code.

/// Takes the main thread's requests for this buffer (before the input is pulled, so that input
/// pulled after a cut has ended is the sources' new state) and returns the list to pull into.
@_cdecl("pt_bus_prepare") @_optimize(speed)
public func ptBusPrepare(_ raw: UnsafeMutableRawPointer, _ frameCount: AUAudioFrameCount, _ hostTime: UInt64,
                         _ status: UnsafeMutablePointer<AUAudioUnitStatus>) -> UnsafeMutablePointer<AudioBufferList>? {
    let state = raw.assumingMemoryBound(to: BusRenderState.self)
    guard let limiter = state.pointee.limiter, let inLeft = state.pointee.inputLeft, let inRight = state.pointee.inputRight,
          frameCount <= state.pointee.maximumFrames else {
        status.pointee = kAudioUnitErr_TooManyFramesToProcess
        return nil
    }
    if state.pointee.resetRequest.exchange(false, ordering: .acquiring) {
        limiter.pointee.reset()
        state.pointee.fadeRemaining = 0
        state.pointee.fadeInArmed = false
    }
    // Ended first: a cut that begins between the two loads leaves this buffer out.
    let ended = state.pointee.cutsEnded.load(ordering: .acquiring)
    let begun = state.pointee.cutsBegun.load(ordering: .acquiring)
    if begun != state.pointee.seenCuts {
        state.pointee.seenCuts = begun
        state.pointee.startFadeOut = true
    }
    let wasLive = state.pointee.live
    // A cut can end at a host time (the sources' common start): it lasts until the frame rendered
    // for that time. Without host times (offline), or if that is unreasonably far, it ends now.
    let liveAt = state.pointee.liveAtHostTime.load(ordering: .acquiring)
    var waiting = false
    state.pointee.liveFromFrame = 0
    if liveAt != 0, hostTime != 0, hostTime < liveAt, liveAt - hostTime < state.pointee.maximumWaitTicks {
        // Rounded to the nearest frame, as the transport rounds the player's start.
        let frame = (Double(liveAt - hostTime) / state.pointee.ticksPerFrame).rounded()
        if frame >= Double(frameCount) {
            waiting = true
        } else {
            state.pointee.liveFromFrame = Int(frame)
        }
    }
    state.pointee.live = ended == begun && !waiting
    if state.pointee.live, state.pointee.startFadeOut || !wasLive {
        state.pointee.fadeInArmed = state.pointee.fadeInRequest.load(ordering: .acquiring)
        state.pointee.fadeInAtSound = liveAt == 0 || hostTime == 0
        state.pointee.fadeInPosition = 0
    }

    let byteCount = frameCount * UInt32(MemoryLayout<Float>.size)
    let list = state.pointee.inputList
    list.pointee.mNumberBuffers = 2
    let input = PTAudioBuffers(list)
    input[0] = AudioBuffer(mNumberChannels: 1, mDataByteSize: byteCount, mData: UnsafeMutableRawPointer(inLeft))
    input[1] = AudioBuffer(mNumberChannels: 1, mDataByteSize: byteCount, mData: UnsafeMutableRawPointer(inRight))
    return list
}

/// Limits the pulled input into the output, with the transport's fades, and accounts for the
/// buffer: what the limiter did, and the graph's render time since `startTicks`.
@_cdecl("pt_bus_process") @_optimize(speed)
public func ptBusProcess(_ raw: UnsafeMutableRawPointer, _ frameCount: AUAudioFrameCount,
                         _ inputData: UnsafeMutablePointer<AudioBufferList>, _ outputData: UnsafeMutablePointer<AudioBufferList>,
                         _ startTicks: UInt64) -> AUAudioUnitStatus {
    let state = raw.assumingMemoryBound(to: BusRenderState.self)
    guard let limiter = state.pointee.limiter, let ramp = state.pointee.ramp, let zeros = state.pointee.zeros,
          let fadeLeft = state.pointee.fadeLeft, let fadeRight = state.pointee.fadeRight,
          let committedLeft = state.pointee.committedLeft, let committedRight = state.pointee.committedRight,
          let ownLeft = state.pointee.inputLeft, let ownRight = state.pointee.inputRight else {
        return kAudioUnitErr_Uninitialized
    }
    let input = PTAudioBuffers(inputData)
    guard inputData.pointee.mNumberBuffers >= 2, let pulledLeft = input[0].mData?.assumingMemoryBound(to: Float.self),
          let pulledRight = input[1].mData?.assumingMemoryBound(to: Float.self) else {
        return kAudioUnitErr_NoConnection
    }
    let output = PTAudioBuffers(outputData)
    guard outputData.pointee.mNumberBuffers >= 2 else { return kAudioUnitErr_FormatNotSupported }
    if output[0].mData == nil || output[1].mData == nil {
        output[0].mData = state.pointee.outputLeft.map(UnsafeMutableRawPointer.init)
        output[1].mData = state.pointee.outputRight.map(UnsafeMutableRawPointer.init)
    }
    guard let outLeft = output[0].mData?.assumingMemoryBound(to: Float.self),
          let outRight = output[1].mData?.assumingMemoryBound(to: Float.self) else {
        return kAudioUnitErr_FormatNotSupported
    }
    let byteCount = frameCount * UInt32(MemoryLayout<Float>.size)
    output[0].mDataByteSize = byteCount
    output[1].mDataByteSize = byteCount
    let frames = Int(frameCount)
    let fadeLength = state.pointee.fadeLength

    // A cut that began while the input was pulled: the sources may have changed in the middle of
    // it, so none of it is played; what was committed before fades out as for any cut.
    let begunNow = state.pointee.cutsBegun.load(ordering: .acquiring)
    if begunNow != state.pointee.seenCuts {
        state.pointee.seenCuts = begunNow
        state.pointee.startFadeOut = true
        state.pointee.live = false
    }

    if state.pointee.startFadeOut {
        state.pointee.startFadeOut = false
        // What is committed: the delay line, limited as it would have been (the gain for it is
        // already decided), plus whatever an earlier fade still had to play; faded out over it.
        let remaining = state.pointee.fadeRemaining
        let position = state.pointee.fadePosition
        var i = 0
        while i < fadeLength {
            fadeLeft[i] = i < remaining ? fadeLeft[position + i] : 0
            fadeRight[i] = i < remaining ? fadeRight[position + i] : 0
            i += 1
        }
        limiter.pointee.process(left: zeros, right: zeros, into: committedLeft, committedRight, frames: fadeLength)
        i = 0
        while i < fadeLength {
            let gain = ramp[fadeLength - 1 - i]
            fadeLeft[i] = (fadeLeft[i] + committedLeft[i]) * gain
            fadeRight[i] = (fadeRight[i] + committedRight[i]) * gain
            i += 1
        }
        state.pointee.fadeRemaining = fadeLength
        state.pointee.fadePosition = 0
        limiter.pointee.reset()
    }

    if state.pointee.live {
        var sourceLeft = UnsafePointer(pulledLeft)
        var sourceRight = UnsafePointer(pulledRight)
        let liveFrom = state.pointee.liveFromFrame
        if state.pointee.fadeInArmed || liveFrom > 0 {
            if pulledLeft != ownLeft { ownLeft.update(from: pulledLeft, count: frames) }
            if pulledRight != ownRight { ownRight.update(from: pulledRight, count: frames) }
            // Before the cut's end, within this buffer: nothing of the sources.
            if liveFrom > 0 {
                ownLeft.update(repeating: 0, count: liveFrom)
                ownRight.update(repeating: 0, count: liveFrom)
            }
            sourceLeft = UnsafePointer(ownLeft)
            sourceRight = UnsafePointer(ownRight)
        }
        if state.pointee.fadeInArmed {
            var i = liveFrom
            var position = state.pointee.fadeInPosition
            if position == 0, state.pointee.fadeInAtSound {
                // The fade starts with the first frame that is not silent.
                while i < frames, ownLeft[i] == 0, ownRight[i] == 0 { i += 1 }
            }
            while i < frames, position < fadeLength {
                ownLeft[i] *= ramp[position]
                ownRight[i] *= ramp[position]
                position += 1
                i += 1
            }
            state.pointee.fadeInPosition = position
            state.pointee.fadeInArmed = position < fadeLength
        }
        limiter.pointee.process(left: sourceLeft, right: sourceRight, into: outLeft, outRight, frames: frames)
    } else {
        // A cut is under way: the sources are between states, and nothing they render is played.
        outLeft.update(repeating: 0, count: frames)
        outRight.update(repeating: 0, count: frames)
    }

    // The fade-out plays over the first frames after the cut, where the fresh delay line is silent.
    let remaining = state.pointee.fadeRemaining
    if remaining > 0 {
        let count = min(remaining, frames)
        let position = state.pointee.fadePosition
        var i = 0
        while i < count {
            outLeft[i] += fadeLeft[position + i]
            outRight[i] += fadeRight[position + i]
            i += 1
        }
        state.pointee.fadePosition = position + count
        state.pointee.fadeRemaining = remaining - count
    }

    let (lowestGain, limitedFrames) = limiter.pointee.takeStatistics()
    if lowestGain.bitPattern < state.pointee.lowestGainBits.load(ordering: .relaxed) {
        state.pointee.lowestGainBits.store(lowestGain.bitPattern, ordering: .relaxed)
    }
    state.pointee.limitedFrames.wrappingAdd(UInt64(limitedFrames), ordering: .relaxed)
    state.pointee.frames.wrappingAdd(UInt64(frameCount), ordering: .relaxed)

    let ticks = mach_absolute_time() &- startTicks
    let load = Double(ticks) / (Double(frameCount) * state.pointee.ticksPerFrame)
    state.pointee.buffers.wrappingAdd(1, ordering: .relaxed)
    state.pointee.renderTicks.wrappingAdd(ticks, ordering: .relaxed)
    if load > 1 {
        state.pointee.overruns.wrappingAdd(1, ordering: .relaxed)
    }
    let loadMillionths = UInt64(min(load, 1000) * 1e6)
    if loadMillionths > state.pointee.peakLoadMillionths.load(ordering: .relaxed) {
        state.pointee.peakLoadMillionths.store(loadMillionths, ordering: .relaxed)
    }
    if frameCount > state.pointee.bufferFrames.load(ordering: .relaxed) {
        state.pointee.bufferFrames.store(frameCount, ordering: .relaxed)
    }
    return noErr
}

private func fourCharCode(_ code: StaticString) -> FourCharCode {
    code.withUTF8Buffer { $0.reduce(0) { $0 << 8 | FourCharCode($1) } }
}
