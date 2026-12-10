//
//  OutputLimiter.swift
//  PianoTranscriber
//
//  The app's output bus: makeup gain and a transparent lookahead peak limiter, after everything
//  that plays (the piano and the original recording, through the main mixer) and ahead of the
//  output.
//
//  The modelled piano plays at its engine's calibrated level (0 dB), where it is clean and its own
//  safety clipper is idle; transcriptions sit far below that level, so the bus raises them to the
//  loudness of the sampler the app played before (`PeakLimiter.Settings.app`). The loudest
//  playing would then pass full scale, so a limiter holds it under a ceiling of -1 dBTP: it
//  looks 3 ms ahead and lowers the gain smoothly before a peak arrives, rather than bending the
//  waveform at the peak as a clipper does.
//
//  `PeakLimiter` is the signal processing, plain Swift over raw buffers, real-time safe (no
//  allocation, locks or reference counting once built). `OutputLimiterUnit` wraps it as an
//  in-process effect audio unit, in the style of `ModelledPianoUnit`.
//
//  Apple's peak limiter (`kAudioUnitSubType_PeakLimiter`) was measured on Rush E first. It is
//  clean, but its ceiling is full scale on samples, not a settable true-peak ceiling: its output
//  reached +0.03 dBTP and, converted to 44.1 kHz, put 13 to 38 samples past full scale; it would
//  need a gain stage after it for headroom. Its release stops at 40 ms, so on long loud passages
//  the gain follows every chord. This one holds -1 dBTP itself, recovers more slowly, reports
//  what it did, and can be reset exactly when the piano is silenced.
//

import Accelerate
import AVFoundation
import AudioToolbox
import Foundation
import Synchronization

/// Stereo-linked lookahead peak limiter with makeup gain, aware of inter-sample (true) peaks.
///
/// For each frame: the input times the makeup gain is the signal; its true peak (both channels,
/// 4x oversampled by a 48-tap interpolator) gives the gain that would put it at the ceiling; the
/// smallest such gain over the lookahead (and hold) window is held, recovers exponentially
/// (`release`) once the window has passed, and is smoothed by two moving averages whose combined
/// length fits inside the window, so the gain reaches its target before the peak leaves the delay
/// line, along an S-shaped 3 ms ramp. The signal, delayed by `latency` frames, is multiplied by
/// that gain. Where no peak needs it, the gain is exactly 1: the output is the input times the
/// makeup gain, bit for bit.
struct PeakLimiter: ~Copyable {
    struct Settings: Equatable, Sendable {
        /// Makeup gain in dB, applied before limiting.
        var gainDB: Float
        /// Largest true peak let through, in dBTP.
        var ceilingDB: Float
        /// Length of the gain ramp ahead of a peak, in seconds; with the interpolator's delay it is
        /// the latency.
        var attack: Double
        /// How long the gain stays down after the peak that needed it, before it recovers.
        var hold: Double
        /// Time constant of the recovery, in seconds.
        var release: Double

        /// What the app plays through (`build/app-limiter/` and `build/engine-update-2/` have the
        /// measurements).
        ///
        /// The makeup gain matches the integrated loudness (BS.1770) of the sampler the app played
        /// before. At the engine's 0 dB (piano-emulator 9fb5fb4, whose refitted salamander-c5
        /// plays about 2 dB quieter than 3210a4e's), eight transcriptions need +14.3 to +15.8 dB
        /// for that (median +15.5): Ballade +15.4, Hedwig +15.5 and +15.5 (two transcriptions),
        /// Chopin's Nocturne +15.8, Clair de Lune +15.4 and +15.7 (two), La Campanella +15.5, and
        /// Rush E +14.3 (on the sampler it clipped 3,160 samples). At +15 they play 0.3 to 0.8 LU
        /// below the sampler. One of them never reaches the limiter and five are limited by at
        /// most 2.7 dB on at most 2 % of their frames; Rush E, which would peak at +7.8 dBFS, is
        /// limited by up to 8.8 dB (by more than 0.1 dB on 32 % of its frames, 95 % in its last
        /// climax), La Campanella by up to 4.2 dB (6 %). What the limiter changes stays at least
        /// 36 dB under the piano in every band once its gain is matched over 10 ms.
        ///
        /// The ramp of 3 ms is short enough to keep a chord's attack, and the gain stays down
        /// for 20 ms after the peak that needed it, longer than half a period of the lowest A
        /// (27.5 Hz), so it does not ripple within a bass cycle; it then recovers with a time
        /// constant of 300 ms, so on long loud passages it follows the phrase rather than each
        /// chord.
        static let app = Settings(gainDB: 15, ceilingDB: -1, attack: 0.003, hold: 0.020, release: 0.300)
    }

    let settings: Settings
    let sampleRate: Double
    /// Frames from input to output.
    let latency: Int

    private let makeup: Float
    /// The ceiling as a linear amplitude, a hair low so that rounding cannot put a sample over it.
    private let target: Float
    private let releaseDecay: Float
    private let holdFrames: Int
    private let boxA: Int
    private let boxB: Int

    // The interpolator's input: for the left channel, then the right, the last `taps - 1` inputs
    // (times the makeup gain) followed by the chunk being processed, back to back, so that one
    // pass over it filters both. The last inputs of each channel are kept between chunks.
    // Then a phase's output, and the true peak per frame.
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
    // Release, then the two moving averages.
    private var envelope: Float = 1
    private let ringA: UnsafeMutablePointer<Float>
    private let ringB: UnsafeMutablePointer<Float>
    private var indexA = 0
    private var indexB = 0
    private var sumA: Double
    private var sumB: Double

    /// Lowest gain applied since the last `takeStatistics()`, and frames lowered by more than
    /// 0.1 dB (the gain's recovery takes a few seconds to come within 1e-6 of unity, and a frame
    /// in that tail is not one the limiter is audibly acting on).
    private var lowestGain: Float = 1
    private var limitedFrames = 0
    private static let audible: Float = 0.988_553

    private static let taps = 12
    private static let delayCapacity = 1024
    /// Frames processed at a time (the scratch buffers' size).
    private static let chunk = 512
    /// The 4x interpolator, one row per phase, oldest input first: a 48-tap Kaiser-windowed (beta 8)
    /// low-pass at 22 kHz of 192 kHz (`build/app-limiter/scripts/fir.py`). Its outputs fall 5.875,
    /// 5.625, 5.375 and 5.125 frames behind the newest input, between inputs 6 and 5 frames back.
    private static let phases: [[Float]] = [
        [0.00123612673, -0.00583969883, 0.0134557067, -0.0147213825, -0.024148796, 0.895449067,
         0.19493096, -0.0888027546, 0.0389140353, -0.012897659, 0.00257526824, -0.000118592841],
        [0.000185213, 0.000205629575, -0.00711457732, 0.0374477736, -0.137284278, 0.737239123,
         0.475361497, -0.146273003, 0.0529190483, -0.0153648643, 0.00282385843, -0.000177698955],
        [-0.000177698955, 0.00282385843, -0.0153648643, 0.0529190483, -0.146273003, 0.475361497,
         0.737239123, -0.137284278, 0.0374477736, -0.00711457732, 0.000205629575, 0.000185213],
        [-0.000118592841, 0.00257526824, -0.012897659, 0.0389140353, -0.0888027546, 0.19493096,
         0.895449067, -0.024148796, -0.0147213825, 0.0134557067, -0.00583969883, 0.00123612673],
    ]
    private let coefficients: UnsafeMutablePointer<Float>
    /// How far the interpolator's window lags the newest input: its outputs lie between inputs
    /// `interpolatorLag` and `interpolatorLag - 1` frames back.
    private static let interpolatorLag = 6

    init(settings: Settings = .app, sampleRate: Double) {
        self.settings = settings
        self.sampleRate = sampleRate
        makeup = Float(pow(10, Double(settings.gainDB) / 20))
        target = Float(pow(10, Double(settings.ceilingDB) / 20)) * 0.999_99
        releaseDecay = Float(exp(-1 / (max(settings.release, 1e-4) * sampleRate)))
        holdFrames = max(Int((settings.hold * sampleRate).rounded()), 0)
        // Two averages of a frames and b frames span a + b - 1 frames: inside the hold window.
        boxA = Self.averageLength(attack: settings.attack, sampleRate: sampleRate)
        boxB = boxA
        latency = Self.latency(settings: settings, sampleRate: sampleRate)
        precondition(latency < Self.delayCapacity, "lookahead too long")

        work = .allocate(capacity: 2 * (Self.taps - 1 + Self.chunk))
        historyLeft = .allocate(capacity: Self.taps - 1)
        historyRight = .allocate(capacity: Self.taps - 1)
        phaseOutput = .allocate(capacity: 2 * Self.chunk + Self.taps - 1)
        peaks = .allocate(capacity: Self.chunk)
        delay = .allocate(capacity: 2 * Self.delayCapacity)
        let window = boxA + boxB + holdFrames
        queueValues = .allocate(capacity: window + 1)
        queueFrames = .allocate(capacity: window + 1)
        ringA = .allocate(capacity: boxA)
        ringB = .allocate(capacity: boxB)
        sumA = Double(boxA)
        sumB = Double(boxB)
        coefficients = .allocate(capacity: 4 * Self.taps)
        for (phase, row) in Self.phases.enumerated() {
            for (tap, value) in row.enumerated() {
                coefficients[phase * Self.taps + tap] = value
            }
        }
        reset()
    }

    private static func averageLength(attack: Double, sampleRate: Double) -> Int {
        max(Int((attack * sampleRate / 2).rounded()), 1)
    }

    /// Frames from input to output with `settings` at `sampleRate`: a peak between the inputs 6
    /// and 5 frames back is seen `interpolatorLag` frames late, and the gain for it has settled
    /// `boxA + boxB - 2` frames after that.
    static func latency(settings: Settings, sampleRate: Double) -> Int {
        2 * averageLength(attack: settings.attack, sampleRate: sampleRate) - 2 + interpolatorLag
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

    /// Frames over which the smallest needed gain is held: the gain ramp plus `hold`.
    private var window: Int { boxA + boxB + holdFrames }

    /// Forgets everything: silence in the delay line, no gain reduction.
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
    mutating func takeStatistics() -> (lowestGain: Float, limitedFrames: Int) {
        defer {
            lowestGain = 1
            limitedFrames = 0
        }
        return (lowestGain, limitedFrames)
    }

    /// Processes `frames` frames; the output may be the input (in place). `gains`, if given,
    /// receives the gain applied to each output frame (limiting only, without the makeup gain).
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

    private mutating func processChunk(left inLeft: UnsafePointer<Float>, right inRight: UnsafePointer<Float>,
                                       into outLeft: UnsafeMutablePointer<Float>, _ outRight: UnsafeMutablePointer<Float>,
                                       frames: Int, gains: UnsafeMutablePointer<Float>?) {
        let taps = Self.taps
        let history = taps - 1
        let count = vDSP_Length(frames)

        // The signal, times the makeup gain, after each channel's last `history` inputs.
        var makeup = self.makeup
        let workLeft = work
        let workRight = work + history + frames
        workLeft.update(from: historyLeft, count: history)
        workRight.update(from: historyRight, count: history)
        vDSP_vsmul(inLeft, 1, &makeup, workLeft + history, 1, count)
        vDSP_vsmul(inRight, 1, &makeup, workRight + history, 1, count)
        historyLeft.update(from: workLeft + frames, count: history)
        historyRight.update(from: workRight + frames, count: history)

        // The true peak around each frame, between the inputs 6 and 5 frames back: both samples
        // and the four points the interpolator puts between them, on both channels. Accelerate
        // rather than a loop keeps Debug builds as cheap to play as Release ones; and it filters
        // element by element (a fused multiply-add per tap, in a fixed order), so a frame's value
        // does not depend on where a buffer starts or ends, as `vDSP_conv`'s does in the last bit.
        let lag = Self.interpolatorLag
        vDSP_vmaxmg(workLeft + history - lag, 1, workLeft + history - lag + 1, 1, peaks, 1, count)
        vDSP_vmaxmg(peaks, 1, workRight + history - lag, 1, peaks, 1, count)
        vDSP_vmaxmg(peaks, 1, workRight + history - lag + 1, 1, peaks, 1, count)
        // Output i of a pass uses work[i ..< i + taps]: the left channel's frames are outputs
        // 0 ..< frames, the right's start at `history + frames`; those between straddle the two.
        let passLength = vDSP_Length(2 * frames + history)
        for phase in 0..<4 {
            let c = coefficients + phase * taps
            vDSP_vsmul(work, 1, c, phaseOutput, 1, passLength)
            for tap in 1..<taps {
                vDSP_vsma(work + tap, 1, c + tap, phaseOutput, 1, phaseOutput, 1, passLength)
            }
            vDSP_vmaxmg(peaks, 1, phaseOutput, 1, peaks, 1, count)
            vDSP_vmaxmg(peaks, 1, phaseOutput + history + frames, 1, peaks, 1, count)
        }

        let capacity = window + 1
        let mask = Self.delayCapacity - 1
        let delayLeft = delay
        let delayRight = delay + Self.delayCapacity
        var index = 0
        while index < frames {
            let left = inLeft[index] * makeup
            let right = inRight[index] * makeup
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
            let held = queueValues[queueHead]
            frame += 1

            // Down at once, back up exponentially.
            if held <= envelope {
                envelope = held
            } else {
                envelope = held - (held - envelope) * releaseDecay
                if held - envelope < 1e-6 {
                    envelope = held
                }
            }

            // Two moving averages: an S-shaped ramp of boxA + boxB - 1 frames. The sums are
            // recomputed whenever their ring wraps, so they cannot drift.
            sumA += Double(envelope) - Double(ringA[indexA])
            ringA[indexA] = envelope
            indexA += 1
            if indexA == boxA {
                indexA = 0
                sumA = 0
                for i in 0..<boxA { sumA += Double(ringA[i]) }
            }
            let averaged = Float(sumA / Double(boxA))
            sumB += Double(averaged) - Double(ringB[indexB])
            ringB[indexB] = averaged
            indexB += 1
            if indexB == boxB {
                indexB = 0
                sumB = 0
                for i in 0..<boxB { sumB += Double(ringB[i]) }
            }
            let gain = min(Float(sumB / Double(boxB)), 1)

            delayLeft[delayIndex] = left
            delayRight[delayIndex] = right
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

/// A count the piano's render block raises each time it applies an all-off (pause, seek, a new
/// piece). The output bus pulls the piano within its own render, so when it sees the count move
/// it knows the buffer it just pulled starts from silence, and starts afresh: it holds no gain
/// reduction from the passage that was cut, and drops that passage's last 3 ms still in its
/// delay line (they were cut anyway).
final class SilenceCount: @unchecked Sendable {
    let value: UnsafeMutablePointer<Atomic<UInt64>>

    init() {
        value = .allocate(capacity: 1)
        value.initialize(to: Atomic(0))
    }

    deinit {
        value.deinitialize(count: 1)
        value.deallocate()
    }
}

/// What the limiter's render block measured since `OutputLimiterUnit.takeStatistics()`.
struct OutputLimiterStatistics: Sendable {
    /// The most the limiter lowered the gain, in dB (0: it never acted).
    var maximumReductionDB: Float = 0
    /// Frames it lowered the gain on by more than 0.1 dB, and frames rendered.
    var limitedFrames = 0
    var frames = 0

    var limitedShare: Double { frames > 0 ? Double(limitedFrames) / Double(frames) : 0 }

    mutating func merge(_ other: OutputLimiterStatistics) {
        maximumReductionDB = max(maximumReductionDB, other.maximumReductionDB)
        limitedFrames += other.limitedFrames
        frames += other.frames
    }
}

/// Everything the limiter's render block touches. The atomics are shared with the main thread;
/// the rest is written only while no render can be in flight (`allocateRenderResources`).
private struct LimiterRenderState: ~Copyable {
    var limiter: UnsafeMutablePointer<PeakLimiter>?
    /// The pulled input: a two-buffer list pointing at `inputLeft` and `inputRight`.
    let inputList = AudioBufferList.allocate(maximumBuffers: 2)
    var inputLeft: UnsafeMutablePointer<Float>?
    var inputRight: UnsafeMutablePointer<Float>?
    var outputLeft: UnsafeMutablePointer<Float>?
    var outputRight: UnsafeMutablePointer<Float>?
    var maximumFrames: AUAudioFrameCount = 0

    /// Main thread → audio thread: start afresh before the next buffer (`reset()`).
    let resetRequest = Atomic<Bool>(false)
    /// The piano's all-off count (`SilenceCount.value`), if the bus follows one.
    let silences = Atomic<UnsafeMutableRawPointer?>(nil)
    /// Audio thread only: the count last seen.
    var seenSilences: UInt64 = 0

    // Statistics, accumulated by the audio thread and taken by the main thread.
    /// The lowest gain applied, as Float bits (positive floats order as their bits do).
    let lowestGainBits = Atomic<UInt32>(Float(1).bitPattern)
    let limitedFrames = Atomic<UInt64>(0)
    let frames = Atomic<UInt64>(0)

    func freeBuffers() {
        if let limiter {
            limiter.deinitialize(count: 1)
            limiter.deallocate()
        }
        inputLeft?.deallocate()
        inputRight?.deallocate()
        outputLeft?.deallocate()
        outputRight?.deallocate()
    }
}

/// The output bus's limiter as an in-process effect audio unit: stereo in, stereo out, at any
/// rate (the app runs it at the piano engine's 48 kHz).
final class OutputLimiterUnit: AUAudioUnit {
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

    /// What the limiter does; takes effect at the next `allocateRenderResources()`.
    var settings = PeakLimiter.Settings.app

    private let state: UnsafeMutablePointer<LimiterRenderState>
    private let inputBus: AUAudioUnitBus
    private let outputBus: AUAudioUnitBus
    private var _inputBusses: AUAudioUnitBusArray!
    private var _outputBusses: AUAudioUnitBusArray!
    /// Keeps the followed count alive while the render block reads it.
    private var followed: SilenceCount?

    override init(componentDescription: AudioComponentDescription, options: AudioComponentInstantiationOptions = []) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2)!
        inputBus = try AUAudioUnitBus(format: format)
        outputBus = try AUAudioUnitBus(format: format)
        inputBus.maximumChannelCount = 2
        outputBus.maximumChannelCount = 2
        state = .allocate(capacity: 1)
        state.initialize(to: LimiterRenderState())
        try super.init(componentDescription: componentDescription, options: options)
        _inputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [inputBus])
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
        maximumFramesToRender = 4096
    }

    deinit {
        state.pointee.freeBuffers()
        free(state.pointee.inputList.unsafeMutablePointer)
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
        let limiter = UnsafeMutablePointer<PeakLimiter>.allocate(capacity: 1)
        limiter.initialize(to: PeakLimiter(settings: settings, sampleRate: outputBus.format.sampleRate))
        state.pointee.limiter = limiter
        state.pointee.inputLeft = .allocate(capacity: frames)
        state.pointee.inputRight = .allocate(capacity: frames)
        state.pointee.outputLeft = .allocate(capacity: frames)
        state.pointee.outputRight = .allocate(capacity: frames)
        state.pointee.maximumFrames = maximumFramesToRender
        if let followed {
            state.pointee.seenSilences = followed.value.pointee.load(ordering: .acquiring)
        }
    }

    /// Starts afresh after the piano applies an all-off (see `SilenceCount`).
    func resetOnSilence(of count: SilenceCount) {
        followed = count
        state.pointee.silences.store(UnsafeMutableRawPointer(count.value), ordering: .releasing)
    }

    /// Forgets the delay line and any gain reduction, before the next buffer.
    override func reset() {
        super.reset()
        state.pointee.resetRequest.store(true, ordering: .releasing)
    }

    /// What the render block measured since the last call, which starts a new measurement.
    func takeStatistics() -> OutputLimiterStatistics {
        let lowest = Float(bitPattern: state.pointee.lowestGainBits.exchange(Float(1).bitPattern, ordering: .relaxed))
        return OutputLimiterStatistics(
            maximumReductionDB: lowest < 1 ? -20 * log10(lowest) : 0,
            limitedFrames: Int(state.pointee.limitedFrames.exchange(0, ordering: .relaxed)),
            frames: Int(state.pointee.frames.exchange(0, ordering: .relaxed)))
    }

    // MARK: - Render (audio thread)

    override var internalRenderBlock: AUInternalRenderBlock {
        let state = self.state
        return { _, timestamp, frameCount, _, outputData, _, pullInputBlock in
            OutputLimiterUnit.render(state: state, timestamp: timestamp, frameCount: frameCount,
                                     outputData: outputData, pullInputBlock: pullInputBlock)
        }
    }

    private static func render(
        state: UnsafeMutablePointer<LimiterRenderState>,
        timestamp: UnsafePointer<AudioTimeStamp>,
        frameCount: AUAudioFrameCount,
        outputData: UnsafeMutablePointer<AudioBufferList>,
        pullInputBlock: AURenderPullInputBlock?
    ) -> AUAudioUnitStatus {
        guard let pullInputBlock else { return kAudioUnitErr_NoConnection }
        guard let limiter = state.pointee.limiter, let inLeft = state.pointee.inputLeft, let inRight = state.pointee.inputRight,
              frameCount <= state.pointee.maximumFrames else {
            return kAudioUnitErr_TooManyFramesToProcess
        }
        let byteCount = frameCount * UInt32(MemoryLayout<Float>.size)
        let input = state.pointee.inputList
        input[0] = AudioBuffer(mNumberChannels: 1, mDataByteSize: byteCount, mData: UnsafeMutableRawPointer(inLeft))
        input[1] = AudioBuffer(mNumberChannels: 1, mDataByteSize: byteCount, mData: UnsafeMutableRawPointer(inRight))
        var pullFlags = AudioUnitRenderActionFlags()
        let status = pullInputBlock(&pullFlags, timestamp, frameCount, 0, input.unsafeMutablePointer)
        guard status == noErr else { return status }
        guard let pulledLeft = input[0].mData?.assumingMemoryBound(to: Float.self),
              let pulledRight = input[1].mData?.assumingMemoryBound(to: Float.self) else {
            return kAudioUnitErr_NoConnection
        }

        let output = UnsafeMutableAudioBufferListPointer(outputData)
        guard output.count >= 2 else { return kAudioUnitErr_FormatNotSupported }
        if output[0].mData == nil || output[1].mData == nil {
            output[0].mData = state.pointee.outputLeft.map(UnsafeMutableRawPointer.init)
            output[1].mData = state.pointee.outputRight.map(UnsafeMutableRawPointer.init)
        }
        guard let outLeft = output[0].mData?.assumingMemoryBound(to: Float.self),
              let outRight = output[1].mData?.assumingMemoryBound(to: Float.self) else {
            return kAudioUnitErr_FormatNotSupported
        }
        output[0].mDataByteSize = byteCount
        output[1].mDataByteSize = byteCount

        // The piano rendered this buffer from silence (its all-off came first): start afresh.
        var fresh = state.pointee.resetRequest.exchange(false, ordering: .acquiring)
        if let count = state.pointee.silences.load(ordering: .acquiring) {
            let silences = count.assumingMemoryBound(to: Atomic<UInt64>.self).pointee.load(ordering: .acquiring)
            if silences != state.pointee.seenSilences {
                state.pointee.seenSilences = silences
                fresh = true
            }
        }
        if fresh {
            limiter.pointee.reset()
        }

        limiter.pointee.process(left: pulledLeft, right: pulledRight, into: outLeft, outRight, frames: Int(frameCount))

        let (lowestGain, limitedFrames) = limiter.pointee.takeStatistics()
        if lowestGain.bitPattern < state.pointee.lowestGainBits.load(ordering: .relaxed) {
            state.pointee.lowestGainBits.store(lowestGain.bitPattern, ordering: .relaxed)
        }
        state.pointee.limitedFrames.wrappingAdd(UInt64(limitedFrames), ordering: .relaxed)
        state.pointee.frames.wrappingAdd(UInt64(frameCount), ordering: .relaxed)
        return noErr
    }
}

private func fourCharCode(_ code: StaticString) -> FourCharCode {
    code.withUTF8Buffer { $0.reduce(0) { $0 << 8 | FourCharCode($1) } }
}
