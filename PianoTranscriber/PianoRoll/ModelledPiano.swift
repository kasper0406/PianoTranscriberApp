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
//  The engine plays at its calibrated level (0 dB), where it is clean and its safety clipper
//  is idle; the app's output bus raises it to the sampler's loudness and limits its peaks
//  (`OutputLimiter.swift`).
//
//  The thread contract of the C ABI shapes the code:
//  - `pe_create` and `pe_load_preset_toml` allocate and take about 0.12 s each (Mac), so the
//    engine is built once on a dedicated thread and published to the render block with a release
//    store. An engine replaced by a later build is retired and destroyed with the unit, never under a render.
//  - `pe_render_events`, `pe_event`, `pe_set_pedals_silent` and `pe_active_voices` are
//    audio-thread calls. The render block captures one raw pointer (`RenderState`) and touches
//    no Swift object: no allocation, no lock, no logging. (The bridge from the Swift closure to
//    the AU's render block still retains and releases the closure's context on every call; a
//    render block written in C or Objective-C would not.)
//  - The render block hands a buffer's MIDI to `pe_render_events` with frame offsets (ABI 4).
//    The engine applies events at the starts of its 128-frame blocks; the render block tracks
//    where that grid falls and moves each event to the next block start, so an event takes
//    effect at most 2.7 ms after its frame and the output does not depend on the buffer size.
//  - `pe_reset` must not race a render, so silencing from the main thread (pause, seek) is a
//    request the render block picks up: it sends `PE_EVENT_ALL_OFF` before the block's own events,
//    and restores a requested pedal position with `pe_set_pedals_silent` (no pedal noise: it is
//    the state at the new position, not a pedal being pressed). `pe_post_event` is not used.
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
    /// Main thread → audio thread, applied before the next buffer's events: `allOffBit` (silence
    /// everything, pedals up), then `sustainBit` with a pedal position in the low 32 bits (Float
    /// bits). One word, so a seek's all-off and the pedal restored after it are taken together.
    let request = Atomic<UInt64>(0)
    /// Counts the all-offs the render block has applied, for the output bus (`SilenceCount`).
    let silences: UnsafeMutablePointer<Atomic<UInt64>>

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

    // Audio thread only.
    /// One render call's events for `pe_render_events`.
    let timedEvents = UnsafeMutablePointer<pe_timed_event_t>.allocate(capacity: RenderState.eventCapacity)
    /// Where the next buffer starts within the engine's 128-frame block, and the engine that
    /// holds for (a newly published engine starts on a block boundary).
    var blockPhase: AUAudioFrameCount = 0
    var phaseEngine: OpaquePointer?
    /// Events whose engine block starts after the last buffer, at offsets into the next one.
    let pendingEvents = UnsafeMutablePointer<pe_timed_event_t>.allocate(capacity: RenderState.eventCapacity)
    var pendingCount = 0

    static let allOffBit: UInt64 = 1 << 32
    static let sustainBit: UInt64 = 1 << 33
    /// Events handed to the engine in one call; a buffer with more is rendered in pieces.
    static let eventCapacity = 256
    /// The engine's block (`DECISIONS.md` 55 in piano-emulator): events take effect at its starts.
    static let engineBlock: AUAudioFrameCount = 128
}

/// The render state and the engines, owned jointly by the unit and a build in progress, so
/// neither can free what the other still uses.
private final class RenderResources: @unchecked Sendable {
    let state: UnsafeMutablePointer<RenderState>
    private let condition = NSCondition()
    /// Guarded by `condition`.
    private var isBuilding = false
    private var retired: [OpaquePointer] = []

    /// What the output bus watches to start afresh after a silence.
    let silences = SilenceCount()

    init() {
        state = .allocate(capacity: 1)
        state.initialize(to: RenderState(silences: silences.value))
    }

    deinit {
        // The unit is gone, so no render is in flight, and neither is a build (it holds us).
        if let engine = state.pointee.engine.load(ordering: .acquiring) {
            pe_destroy(engine)
        }
        retired.forEach { pe_destroy($0) }
        state.pointee.scratchLeft?.deallocate()
        state.pointee.scratchRight?.deallocate()
        state.pointee.timedEvents.deallocate()
        state.pointee.pendingEvents.deallocate()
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
    /// The engine's own rate: its boundary resampler is bypassed there. The app's mixer and
    /// output bus run at it too, so the output node converts at most once, at the very end.
    static let sampleRate = Double(PE_ENGINE_SAMPLE_RATE)
    static let maximumFrames: AUAudioFrameCount = 4096
    /// Release velocity of a note-off without one (the sequencer sends 0); 64 is what the engine
    /// asks for when nothing was measured.
    static let defaultReleaseVelocity: UInt32 = 64

    // The engine plays at its calibrated level, 0 dB (its default: `pe_set_output_level` is not
    // called). There its safety limiter, a memoryless tanh soft clipper from -1 dBFS (`soft_clip`
    // in piano-emulator), is idle on everything transcribed so far: Rush E, the densest and
    // loudest transcription measured, peaks at -7.66 dBFS. Raised ahead of it (+9 to +15 dB, as
    // the app did before), dense fortissimo reached the clipper and rattled; the makeup gain and
    // a transparent limiter are on the app's output bus instead (`PeakLimiter.Settings.app`).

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

    /// Raised each time the render block applies an all-off (`allOff`): the output bus watches it.
    var silences: SilenceCount { resources.silences }

    /// Releases the pedal and silences every string, before the next buffer's MIDI: what pause,
    /// seek and a new piece need. `PE_EVENT_ALL_OFF` is MIDI's all sound off (CC 120) with the
    /// pedals up as well; `sustain` is the pedal of the position played from, restored right
    /// after in the same request (nil: leave it up until `setSustain`).
    func allOff(thenSustain sustain: Float? = nil) {
        let pedal = sustain.map { RenderState.sustainBit | UInt64(min(max($0, 0), 1).bitPattern) } ?? 0
        state.pointee.request.store(RenderState.allOffBit | pedal, ordering: .releasing)
    }

    /// Puts the sustain pedal at `position` (0 up ... 1 down) before the next buffer's MIDI,
    /// silently: the pedal state of a position played from, not a pedal being pressed. A pending
    /// all-off is kept and applied first.
    func setSustain(_ position: Float) {
        let sustain = RenderState.sustainBit | UInt64(min(max(position, 0), 1).bitPattern)
        var current = state.pointee.request.load(ordering: .relaxed)
        while true {
            let (exchanged, original) = state.pointee.request.compareExchange(
                expected: current, desired: current & RenderState.allOffBit | sustain, ordering: .releasing)
            if exchanged { return }
            current = original
        }
    }

    /// Sets the built engine's master output level, in dB ahead of its safety limiter, in place
    /// of its calibrated 0 dB (a later build starts at 0 dB again). For measurements.
    func setOutputLevel(_ db: Float) {
        if let engine = state.pointee.engine.load(ordering: .acquiring) {
            _ = pe_set_output_level(engine, db)
        }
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
        // position, restores the pedal of the new one, and then the sequencer plays it.
        let block = RenderState.engineBlock
        if engine != state.pointee.phaseEngine {
            // A new engine starts on a block boundary, and nothing carried over belongs to it.
            state.pointee.phaseEngine = engine
            state.pointee.blockPhase = 0
            state.pointee.pendingCount = 0
        }
        let request = state.pointee.request.exchange(0, ordering: .acquiring)
        if request & RenderState.allOffBit != 0 {
            pe_event(engine, pe_event_t(kind: PE_EVENT_ALL_OFF.rawValue, key: 0, vel: 0, value: 0))
            // The output bus, which pulled this buffer, drops the gain it held for what was cut.
            state.pointee.silences.pointee.add(1, ordering: .releasing)
            // A hard silence empties the engine's block: its next one starts here. Events carried
            // over from the last buffer came before the all-off.
            state.pointee.blockPhase = 0
            state.pointee.pendingCount = 0
        }
        if request & RenderState.sustainBit != 0 {
            pe_set_pedals_silent(engine, Float(bitPattern: UInt32(truncatingIfNeeded: request)), 0, 0)
            // Pedal moves carried over from the last buffer are older than this position's pedal.
            var kept = 0
            for index in 0..<state.pointee.pendingCount where state.pointee.pendingEvents[index].event.kind != PE_EVENT_SUSTAIN.rawValue {
                state.pointee.pendingEvents[kept] = state.pointee.pendingEvents[index]
                kept += 1
            }
            state.pointee.pendingCount = kept
        }

        // The buffer's MIDI goes to the engine with frame offsets in one call. Each event is moved
        // to the next start of an engine block (where the engine would apply it anyway, unless
        // the block is already rendered), so it takes effect at most 2.7 ms after its frame and
        // the output does not depend on the buffer size. An event whose block start lies past the
        // buffer is carried over to the next one. The event list is in time order (the AU
        // contract); a buffer with more events than fit is rendered up to the block start of the
        // event that does not fit, and the rest continue from there.
        let phase = state.pointee.blockPhase
        var batch = EventBatch(frameCount: frameCount)
        // Carried events come first: they are at the first block start of this buffer.
        let carried = state.pointee.pendingCount
        state.pointee.pendingCount = 0
        for index in 0..<carried {
            let event = state.pointee.pendingEvents[index]
            batch.add(event.event, at: event.frame_offset, state: state, engine: engine, left: left, right: right)
        }
        let now = AUEventSampleTime(timestamp.pointee.mSampleTime)
        var cursor = events
        while let event = cursor {
            let head = event.pointee.head
            if head.eventType == .MIDI {
                let midi = event.pointee.MIDI
                if let translated = translate(status: midi.data.0, midi.data.1, midi.length >= 3 ? midi.data.2 : 0) {
                    let frame = AUAudioFrameCount(min(max(head.eventSampleTime - now, 0), AUEventSampleTime(frameCount)))
                    let into = (phase + frame) % block
                    batch.add(translated, at: into == 0 ? frame : frame + block - into,
                              state: state, engine: engine, left: left, right: right)
                }
            }
            cursor = UnsafePointer(head.next)
        }
        batch.finish(state: state, engine: engine, left: left, right: right)
        // A silence the engine applied at the buffer's end (see `EventBatch.add`) starts its next
        // block there.
        state.pointee.blockPhase = batch.silencedAtEnd ? 0 : (phase + frameCount) % block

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

    /// The events of one render call on their way to `pe_render_events` (`RenderState.timedEvents`).
    private struct EventBatch {
        let frameCount: AUAudioFrameCount
        var rendered: AUAudioFrameCount = 0
        var count = 0
        /// An all-sound-off went to the engine at the buffer's end rather than at a block start.
        var silencedAtEnd = false

        /// Adds `event` at frame `offset` of the buffer, which is the start of an engine block;
        /// past the buffer's end it is carried over to the next buffer. If the carry-over list is
        /// full, everything in it and the event go to the engine at the buffer's end instead, in
        /// order (up to a block early, never reordered).
        @inline(__always)
        mutating func add(_ event: pe_event_t, at offset: AUAudioFrameCount, state: UnsafeMutablePointer<RenderState>,
                          engine: OpaquePointer, left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>) {
            if offset > frameCount {
                if state.pointee.pendingCount < RenderState.eventCapacity {
                    state.pointee.pendingEvents[state.pointee.pendingCount] = pe_timed_event_t(frame_offset: offset - frameCount, event: event)
                    state.pointee.pendingCount += 1
                    return
                }
                let pending = state.pointee.pendingCount
                state.pointee.pendingCount = 0
                for index in 0..<pending {
                    append(state.pointee.pendingEvents[index].event, at: frameCount, state: state, engine: engine, left: left, right: right)
                }
            }
            append(event, at: min(offset, frameCount), state: state, engine: engine, left: left, right: right)
        }

        @inline(__always)
        private mutating func append(_ event: pe_event_t, at offset: AUAudioFrameCount, state: UnsafeMutablePointer<RenderState>,
                                     engine: OpaquePointer, left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>) {
            if offset == frameCount, event.kind == PE_EVENT_ALL_SOUND_OFF.rawValue {
                silencedAtEnd = true
            }
            let offset = max(offset, rendered)
            if count == RenderState.eventCapacity {
                pe_render_events(engine, left + Int(rendered), right + Int(rendered), offset - rendered, state.pointee.timedEvents, count)
                rendered = offset
                count = 0
            }
            state.pointee.timedEvents[count] = pe_timed_event_t(frame_offset: offset - rendered, event: event)
            count += 1
        }

        /// Renders the rest of the buffer with the events not yet rendered.
        @inline(__always)
        mutating func finish(state: UnsafeMutablePointer<RenderState>, engine: OpaquePointer,
                             left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>) {
            pe_render_events(engine, left + Int(rendered), right + Int(rendered), frameCount - rendered, state.pointee.timedEvents, count)
            rendered = frameCount
            count = 0
        }
    }

    /// The engine event for one MIDI 1.0 channel message: note on and off, CC 64 (sustain,
    /// continuous), CC 120 (all sound off: silence, pedals kept) and CC 123 (all notes off: keys
    /// released, pedals kept). Nil for anything else.
    @inline(__always)
    private static func translate(status: UInt8, _ data1: UInt8, _ data2: UInt8) -> pe_event_t? {
        let key = UInt32(data1)
        let value = UInt32(data2)
        switch status & 0xF0 {
        case 0x90 where value > 0:
            return pe_event_t(kind: PE_EVENT_NOTE_ON.rawValue, key: key, vel: value, value: 0)
        case 0x80, 0x90:
            return pe_event_t(kind: PE_EVENT_NOTE_OFF.rawValue, key: key,
                              vel: value > 0 ? value : defaultReleaseVelocity, value: 0)
        case 0xB0 where data1 == 64:
            return pe_event_t(kind: PE_EVENT_SUSTAIN.rawValue, key: 0, vel: 0, value: Float(value) / 127)
        case 0xB0 where data1 == 120:
            return pe_event_t(kind: PE_EVENT_ALL_SOUND_OFF.rawValue, key: 0, vel: 0, value: 0)
        case 0xB0 where data1 == 123:
            return pe_event_t(kind: PE_EVENT_ALL_NOTES_OFF.rawValue, key: 0, vel: 0, value: 0)
        default:
            return nil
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
