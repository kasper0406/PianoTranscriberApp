//
//  ModelledPiano.swift
//  PianoTranscriber
//
//  The piano the transcription plays on: the physically modelled piano of the piano-emulator
//  project (piano_emulator/PianoEmulator.xcframework, C ABI in piano_emulator/Headers/piano_emulator.h),
//  synthesised live on the audio thread.
//
//  `ModelledPianoUnit` is an in-process `AUAudioUnit` music device. `AudioManager` attaches it to
//  its engine as an `AVAudioUnitMIDIInstrument` and points the sequencer's tracks at it, so the
//  sequencer stays the clock and its MIDI arrives in the render block's event list.
//
//  The thread contract of the C ABI shapes the code:
//  - `pe_create` and `pe_load_preset_toml` allocate and take about 0.12 s each (Mac), so the
//    engine is built once on a dedicated thread and published to the render block with a release
//    store. An engine replaced by a later build is retired and destroyed with the unit, never under a render.
//  - `pe_render`, `pe_event` and `pe_active_voices` are audio-thread calls. The render block
//    captures one raw pointer (`RenderState`) and touches no Swift object: no allocation, no lock,
//    no retain/release, no logging.
//  - `pe_reset` must not race a render, so silencing from the main thread (pause, seek) is a
//    request the render block picks up: it sends `PE_EVENT_ALL_OFF` before the block's own events.
//    `pe_post_event` would race the event list instead (its queue drains inside `pe_render`,
//    after events applied at the top of the block), so it is not used.
//

import AVFoundation
import AudioToolbox
import Foundation
import Synchronization
import os

/// What the render block measured since the last `ModelledPianoUnit.takeLoad()`.
struct ModelledPianoLoad: Sendable {
    /// Render calls.
    var buffers = 0
    /// Frames rendered (at the engine's rate).
    var frames = 0
    /// Seconds spent in the render block.
    var renderSeconds = 0.0
    /// Render time over the buffer's duration, for the slowest buffer.
    var peakLoad = 0.0
    /// Buffers whose render took longer than their duration.
    var overruns = 0
    /// Most voices not idle after any buffer; includes strings ringing sympathetically.
    var peakVoices = 0
    /// Largest buffer rendered, in frames.
    var bufferFrames = 0

    var audioSeconds: Double { Double(frames) / ModelledPianoUnit.sampleRate }
    /// Render time over audio time: the share of real time the piano needs.
    var averageLoad: Double { audioSeconds > 0 ? renderSeconds / audioSeconds : 0 }

    mutating func merge(_ other: ModelledPianoLoad) {
        buffers += other.buffers
        frames += other.frames
        renderSeconds += other.renderSeconds
        peakLoad = max(peakLoad, other.peakLoad)
        overruns += other.overruns
        peakVoices = max(peakVoices, other.peakVoices)
        bufferFrames = max(bufferFrames, other.bufferFrames)
    }
}

/// Everything the render block touches, in one allocation. The atomics are the only state the
/// main thread and the audio thread share; the scratch buffers are written only while no render
/// can be in flight (`allocateRenderResources`).
private struct RenderState: ~Copyable {
    /// The engine the render block plays; nil until the first build has finished.
    let engine = Atomic<OpaquePointer?>(nil)
    /// Main thread → audio thread: silence everything before this block's events.
    let allOffRequested = Atomic<Bool>(false)
    /// Main thread → audio thread: a sustain pedal position (Float bits), or `noSustain`.
    let sustainRequest = Atomic<UInt32>(RenderState.noSustain)

    // Load, accumulated by the audio thread and taken (reset) by the main thread.
    let buffers = Atomic<UInt64>(0)
    let frames = Atomic<UInt64>(0)
    let renderTicks = Atomic<UInt64>(0)
    let overruns = Atomic<UInt64>(0)
    /// Peak load in millionths of the buffer's duration.
    let peakLoadMillionths = Atomic<UInt64>(0)
    let peakVoices = Atomic<UInt32>(0)
    let bufferFrames = Atomic<UInt32>(0)

    var scratchLeft: UnsafeMutablePointer<Float>?
    var scratchRight: UnsafeMutablePointer<Float>?
    var scratchFrames: AUAudioFrameCount = 0

    /// A NaN payload no pedal position uses.
    static let noSustain: UInt32 = 0x7FC0_DEAD
}

/// The render state and the engines, owned jointly by the unit and a build in progress, so
/// neither can free what the other still uses.
private final class RenderResources: @unchecked Sendable {
    let state: UnsafeMutablePointer<RenderState>
    private let condition = NSCondition()
    /// Guarded by `condition`.
    private var isBuilding = false
    private var retired: [OpaquePointer] = []

    init() {
        state = .allocate(capacity: 1)
        state.initialize(to: RenderState())
    }

    deinit {
        // The unit is gone, so no render is in flight, and neither is a build (it holds us).
        if let engine = state.pointee.engine.load(ordering: .acquiring) {
            pe_destroy(engine)
        }
        retired.forEach { pe_destroy($0) }
        state.pointee.scratchLeft?.deallocate()
        state.pointee.scratchRight?.deallocate()
        state.deinitialize(count: 1)
        state.deallocate()
    }

    var hasEngine: Bool { state.pointee.engine.load(ordering: .acquiring) != nil }

    /// Builds an engine on a dedicated thread and publishes it to the render block. `preset` is
    /// TOML (nil: the library's built-in instrument). Does nothing while a build is under way.
    func build(preset: String?) {
        let starts = condition.withLock {
            guard !isBuilding else { return false }
            isBuilding = true
            return true
        }
        if starts {
            startBuild(preset: preset)
        }
    }

    private func startBuild(preset: String?) {
        // `pe_create` wants more stack than a secondary thread gets by default.
        let thread = Thread { [self] in
            let start = ContinuousClock.now
            let engine = Self.makeEngine(preset: preset)
            let seconds = (ContinuousClock.now - start).seconds
            if let engine {
                ModelledPianoUnit.logger.notice("Piano built in \(seconds, format: .fixed(precision: 3)) s")
                let previous = state.pointee.engine.exchange(engine, ordering: .acquiringAndReleasing)
                condition.withLock {
                    // A render may still be using it; freed with the unit.
                    if let previous { retired.append(previous) }
                }
            }
            condition.withLock {
                isBuilding = false
                condition.broadcast()
            }
        }
        thread.name = "Modelled piano build"
        thread.qualityOfService = .userInitiated
        thread.stackSize = 16 << 20
        thread.start()
    }

    private static func makeEngine(preset: String?) -> OpaquePointer? {
        guard let engine = pe_create(ModelledPianoUnit.sampleRate, ModelledPianoUnit.maximumFrames) else {
            ModelledPianoUnit.logger.error("pe_create failed")
            return nil
        }
        // Ahead of the engine's safety limiter, which a gain applied by the host would not be.
        pe_set_output_level(engine, ModelledPianoUnit.outputLevelDB)
        if let preset = preset ?? ModelledPianoUnit.defaultPreset, !preset.isEmpty {
            var bytes = Array(preset.utf8)
            let status = bytes.withUnsafeMutableBufferPointer { buffer in
                buffer.baseAddress!.withMemoryRebound(to: CChar.self, capacity: buffer.count) {
                    pe_load_preset_toml(engine, $0, buffer.count)
                }
            }
            if status != PE_OK.rawValue {
                // The engine is still the built-in instrument and playable.
                let message = String(cString: pe_last_error(engine))
                ModelledPianoUnit.logger.error("The preset was refused: \(message, privacy: .public)")
            }
        }
        return engine
    }

    /// Blocks until no build is under way. True if an engine is ready.
    func waitForEngine() -> Bool {
        condition.withLock {
            while isBuilding {
                condition.wait()
            }
        }
        return hasEngine
    }
}

/// The modelled piano as an in-process music-device audio unit, played by the sequencer.
final class ModelledPianoUnit: AUAudioUnit {
    /// The engine's own rate: its boundary resampler is bypassed there, and the audio engine
    /// converts to the mixer's rate.
    static let sampleRate = Double(PE_ENGINE_SAMPLE_RATE)
    static let maximumFrames: AUAudioFrameCount = 4096
    /// Release velocity of a note-off without one (the sequencer sends 0); 64 is what the engine
    /// asks for when nothing was measured.
    static let defaultReleaseVelocity: UInt32 = 64

    /// The engine is calibrated for the loudest thing a pianist can do; transcriptions sit far
    /// below that, so they play this much louder (the level piano-emulator measured as leaving
    /// its limiter idle on moderate playing).
    static let outputLevelDB: Float = 12
    /// The instrument the app plays: the preset measured on a Yamaha C5 (Salamander Grand Piano),
    /// whose upper partials last as a real piano's do. Nil (the library's built-in instrument)
    /// only if the file is missing.
    static let defaultPreset: String? = Bundle.main.url(forResource: "salamander-c5", withExtension: "toml")
        .flatMap { try? String(contentsOf: $0, encoding: .utf8) }

    static let componentDescription = AudioComponentDescription(
        componentType: kAudioUnitType_MusicDevice,
        componentSubType: fourCharCode("mpno"),
        componentManufacturer: fourCharCode("PTrn"),
        componentFlags: 0,
        componentFlagsMask: 0)

    nonisolated static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "Emulator")

    private static let registration: Void = {
        AUAudioUnit.registerSubclass(ModelledPianoUnit.self, as: componentDescription, name: "PianoTranscriber: Modelled Piano", version: 1)
    }()

    /// A new instrument node for an `AVAudioEngine`, with its unit. The unit has no engine yet:
    /// call `prepareEngine()`.
    @MainActor
    static func makeInstrument() -> (node: AVAudioUnitMIDIInstrument, unit: ModelledPianoUnit) {
        _ = registration
        let node = AVAudioUnitMIDIInstrument(audioComponentDescription: componentDescription)
        guard let unit = node.auAudioUnit as? ModelledPianoUnit else {
            fatalError("The modelled piano's audio unit did not instantiate in process")
        }
        return (node, unit)
    }

    private let resources = RenderResources()
    private var state: UnsafeMutablePointer<RenderState> { resources.state }
    private let outputBus: AUAudioUnitBus
    private var _inputBusses: AUAudioUnitBusArray!
    private var _outputBusses: AUAudioUnitBusArray!
    /// Seconds per `mach_absolute_time` tick.
    private let secondsPerTick: Double

    override init(componentDescription: AudioComponentDescription, options: AudioComponentInstantiationOptions = []) throws {
        guard pe_abi_version() == PE_ABI_VERSION else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(kAudioUnitErr_FailedInitialization))
        }
        outputBus = try AUAudioUnitBus(format: AVAudioFormat(standardFormatWithSampleRate: Self.sampleRate, channels: 2)!)
        outputBus.maximumChannelCount = 2
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        secondsPerTick = Double(timebase.numer) / Double(timebase.denom) * 1e-9
        try super.init(componentDescription: componentDescription, options: options)
        _inputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [])
        _outputBusses = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
        maximumFramesToRender = Self.maximumFrames
    }

    override var inputBusses: AUAudioUnitBusArray { _inputBusses }
    override var outputBusses: AUAudioUnitBusArray { _outputBusses }
    override var channelCapabilities: [NSNumber]? { [0, 2] }

    /// Stereo at the engine's rate only: the engine is built for exactly that.
    override func shouldChange(to format: AVAudioFormat, for bus: AUAudioUnitBus) -> Bool {
        format.channelCount == 2 && format.sampleRate == Self.sampleRate && super.shouldChange(to: format, for: bus)
    }

    override func allocateRenderResources() throws {
        try super.allocateRenderResources()
        let frames = maximumFramesToRender
        if state.pointee.scratchFrames < frames {
            state.pointee.scratchLeft?.deallocate()
            state.pointee.scratchRight?.deallocate()
            state.pointee.scratchLeft = .allocate(capacity: Int(frames))
            state.pointee.scratchRight = .allocate(capacity: Int(frames))
            state.pointee.scratchFrames = frames
        }
    }

    // MARK: - Control (any thread but the audio thread)

    /// Builds the engine off the main thread unless it is built or being built. `preset` is a
    /// preset's TOML (nil: the built-in instrument); building again with another one replaces the
    /// instrument without stopping the audio.
    func prepareEngine(preset: String? = nil) {
        guard !resources.hasEngine || preset != nil else { return }
        resources.build(preset: preset)
    }

    /// Waits for a build under way (about 0.1 s). True if the piano can play.
    func waitForEngine() -> Bool {
        resources.waitForEngine()
    }

    var hasEngine: Bool { resources.hasEngine }

    /// Releases the pedal and silences every string, before the next buffer's MIDI.
    func allOff() {
        state.pointee.sustainRequest.store(RenderState.noSustain, ordering: .relaxed)
        state.pointee.allOffRequested.store(true, ordering: .releasing)
    }

    /// Sets the sustain pedal (0 up ... 1 down), before the next buffer's MIDI.
    func setSustain(_ position: Float) {
        state.pointee.sustainRequest.store(min(max(position, 0), 1).bitPattern, ordering: .releasing)
    }

    /// The load measured since the last call, which starts a new measurement.
    func takeLoad() -> ModelledPianoLoad {
        let state = state
        return ModelledPianoLoad(
            buffers: Int(state.pointee.buffers.exchange(0, ordering: .relaxed)),
            frames: Int(state.pointee.frames.exchange(0, ordering: .relaxed)),
            renderSeconds: Double(state.pointee.renderTicks.exchange(0, ordering: .relaxed)) * secondsPerTick,
            peakLoad: Double(state.pointee.peakLoadMillionths.exchange(0, ordering: .relaxed)) / 1e6,
            overruns: Int(state.pointee.overruns.exchange(0, ordering: .relaxed)),
            peakVoices: Int(state.pointee.peakVoices.exchange(0, ordering: .relaxed)),
            bufferFrames: Int(state.pointee.bufferFrames.exchange(0, ordering: .relaxed)))
    }

    // MARK: - Render (audio thread)

    override var internalRenderBlock: AUInternalRenderBlock {
        let state = self.state
        let ticksPerFrame = 1 / (Self.sampleRate * secondsPerTick)
        return { _, timestamp, frameCount, _, outputData, events, _ in
            ModelledPianoUnit.render(state: state, ticksPerFrame: ticksPerFrame, timestamp: timestamp,
                                     frameCount: frameCount, outputData: outputData, events: events)
        }
    }

    private static func render(
        state: UnsafeMutablePointer<RenderState>,
        ticksPerFrame: Double,
        timestamp: UnsafePointer<AudioTimeStamp>,
        frameCount: AUAudioFrameCount,
        outputData: UnsafeMutablePointer<AudioBufferList>,
        events: UnsafePointer<AURenderEvent>?
    ) -> AUAudioUnitStatus {
        let start = mach_absolute_time()
        let buffers = UnsafeMutableAudioBufferListPointer(outputData)
        guard buffers.count >= 2 else { return kAudioUnitErr_FormatNotSupported }
        let left: UnsafeMutablePointer<Float>
        let right: UnsafeMutablePointer<Float>
        if let l = buffers[0].mData, let r = buffers[1].mData {
            left = l.assumingMemoryBound(to: Float.self)
            right = r.assumingMemoryBound(to: Float.self)
        } else {
            // The host asks the unit to supply the memory.
            guard let l = state.pointee.scratchLeft, let r = state.pointee.scratchRight,
                  frameCount <= state.pointee.scratchFrames else {
                return kAudioUnitErr_TooManyFramesToProcess
            }
            left = l
            right = r
            buffers[0].mData = UnsafeMutableRawPointer(l)
            buffers[1].mData = UnsafeMutableRawPointer(r)
        }
        let byteCount = frameCount * UInt32(MemoryLayout<Float>.size)
        buffers[0].mDataByteSize = byteCount
        buffers[1].mDataByteSize = byteCount

        guard let engine = state.pointee.engine.load(ordering: .acquiring) else {
            left.update(repeating: 0, count: Int(frameCount))
            right.update(repeating: 0, count: Int(frameCount))
            return noErr
        }

        // Requests from the main thread come before this buffer's MIDI: a seek silences the old
        // position and then the sequencer plays the new one.
        if state.pointee.allOffRequested.exchange(false, ordering: .acquiring) {
            pe_event(engine, pe_event_t(kind: PE_EVENT_ALL_OFF.rawValue, key: 0, vel: 0, value: 0))
        }
        let sustain = state.pointee.sustainRequest.exchange(RenderState.noSustain, ordering: .acquiring)
        if sustain != RenderState.noSustain {
            pe_event(engine, pe_event_t(kind: PE_EVENT_SUSTAIN.rawValue, key: 0, vel: 0, value: Float(bitPattern: sustain)))
        }

        // Each event is applied where it falls in the buffer: the engine renders up to it first,
        // and the event takes effect at the start of the engine's next 128-frame block.
        let now = AUEventSampleTime(timestamp.pointee.mSampleTime)
        var rendered: AUAudioFrameCount = 0
        var cursor = events
        while let event = cursor {
            let head = event.pointee.head
            if head.eventType == .MIDI {
                let offset = AUAudioFrameCount(min(max(head.eventSampleTime - now, 0), AUEventSampleTime(frameCount)))
                if offset > rendered {
                    pe_render(engine, left + Int(rendered), right + Int(rendered), offset - rendered)
                    rendered = offset
                }
                let midi = event.pointee.MIDI
                apply(status: midi.data.0, midi.data.1, midi.length >= 3 ? midi.data.2 : 0, to: engine)
            }
            cursor = UnsafePointer(head.next)
        }
        if rendered < frameCount {
            pe_render(engine, left + Int(rendered), right + Int(rendered), frameCount - rendered)
        }

        let voices = pe_active_voices(engine)
        let ticks = mach_absolute_time() &- start
        let load = Double(ticks) / (Double(frameCount) * ticksPerFrame)
        state.pointee.buffers.wrappingAdd(1, ordering: .relaxed)
        state.pointee.frames.wrappingAdd(UInt64(frameCount), ordering: .relaxed)
        state.pointee.renderTicks.wrappingAdd(ticks, ordering: .relaxed)
        if load > 1 {
            state.pointee.overruns.wrappingAdd(1, ordering: .relaxed)
        }
        let loadMillionths = UInt64(min(load, 1000) * 1e6)
        if loadMillionths > state.pointee.peakLoadMillionths.load(ordering: .relaxed) {
            state.pointee.peakLoadMillionths.store(loadMillionths, ordering: .relaxed)
        }
        if voices > state.pointee.peakVoices.load(ordering: .relaxed) {
            state.pointee.peakVoices.store(voices, ordering: .relaxed)
        }
        if frameCount > state.pointee.bufferFrames.load(ordering: .relaxed) {
            state.pointee.bufferFrames.store(frameCount, ordering: .relaxed)
        }
        return noErr
    }

    /// One MIDI 1.0 channel message: note on and off, CC 64 (sustain), CC 120 and 123 (all off).
    @inline(__always)
    private static func apply(status: UInt8, _ data1: UInt8, _ data2: UInt8, to engine: OpaquePointer) {
        let key = UInt32(data1)
        let value = UInt32(data2)
        switch status & 0xF0 {
        case 0x90 where value > 0:
            pe_event(engine, pe_event_t(kind: PE_EVENT_NOTE_ON.rawValue, key: key, vel: value, value: 0))
        case 0x80, 0x90:
            pe_event(engine, pe_event_t(kind: PE_EVENT_NOTE_OFF.rawValue, key: key,
                                        vel: value > 0 ? value : defaultReleaseVelocity, value: 0))
        case 0xB0 where data1 == 64:
            pe_event(engine, pe_event_t(kind: PE_EVENT_SUSTAIN.rawValue, key: 0, vel: 0, value: Float(value) / 127))
        case 0xB0 where data1 == 120 || data1 == 123:
            pe_event(engine, pe_event_t(kind: PE_EVENT_ALL_OFF.rawValue, key: 0, vel: 0, value: 0))
        default:
            break
        }
    }
}

private func fourCharCode(_ code: StaticString) -> FourCharCode {
    code.withUTF8Buffer { $0.reduce(0) { $0 << 8 | FourCharCode($1) } }
}

private extension Duration {
    var seconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) + Double(attoseconds) * 1e-18
    }
}
