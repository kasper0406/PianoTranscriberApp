//
//  ModelledPianoTests.swift
//  PianoTranscriberTests
//
//  The modelled piano (piano_emulator/PianoEmulator.xcframework) as a live audio unit: its render
//  block driven directly, and the whole path through `AudioManager`.
//

import AVFoundation
import XCTest
@testable import PianoTranscriber

/// Drives a `ModelledPianoUnit`'s render block directly, the way the audio engine does, with
/// MIDI placed at exact frames in the render event list.
@MainActor
private final class UnitDriver {
    struct Event {
        let frame: Int
        let bytes: (UInt8, UInt8, UInt8)
    }

    let node: AVAudioUnitMIDIInstrument
    let unit: ModelledPianoUnit
    private let block: AUInternalRenderBlock
    private(set) var frame = 0

    init() throws {
        (node, unit) = ModelledPianoUnit.makeInstrument()
        unit.prepareEngine()
        guard unit.waitForEngine() else { throw XCTSkip("the piano could not be built") }
        try unit.allocateRenderResources()
        block = unit.internalRenderBlock
    }

    func finish() {
        unit.deallocateRenderResources()
    }

    /// Renders the next `frames` frames in buffers of `bufferFrames`; `events` are sorted, on the
    /// timeline that `frame` counts.
    func render(frames: Int, bufferFrames: Int = 512, events: [Event] = []) -> (left: [Float], right: [Float]) {
        let format = AVAudioFormat(standardFormatWithSampleRate: ModelledPianoUnit.sampleRate, channels: 2)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(bufferFrames))!
        let list = UnsafeMutablePointer<AURenderEvent>.allocate(capacity: max(events.count, 1))
        defer { list.deallocate() }
        var left: [Float] = [], right: [Float] = []
        left.reserveCapacity(frames)
        right.reserveCapacity(frames)
        var nextEvent = events.firstIndex { $0.frame >= frame } ?? events.count
        let end = frame + frames
        while frame < end {
            let count = min(bufferFrames, end - frame)
            var used = 0
            while nextEvent < events.count, events[nextEvent].frame < frame + count {
                let event = events[nextEvent]
                (list + used).initialize(to: AURenderEvent(MIDI: AUMIDIEvent(
                    next: nil, eventSampleTime: AUEventSampleTime(event.frame), eventType: .MIDI,
                    reserved: 0, length: 3, cable: 0, data: event.bytes)))
                if used > 0 {
                    (list + used - 1).pointee.head.next = list + used
                }
                used += 1
                nextEvent += 1
            }
            var flags = AudioUnitRenderActionFlags()
            var timestamp = AudioTimeStamp()
            timestamp.mSampleTime = Double(frame)
            timestamp.mFlags = .sampleTimeValid
            buffer.frameLength = AVAudioFrameCount(count)
            let status = block(&flags, &timestamp, AUAudioFrameCount(count), 0, buffer.mutableAudioBufferList,
                               used > 0 ? UnsafePointer(list) : nil, nil)
            XCTAssertEqual(status, noErr)
            left += UnsafeBufferPointer(start: buffer.floatChannelData![0], count: count)
            right += UnsafeBufferPointer(start: buffer.floatChannelData![1], count: count)
            frame += count
        }
        return (left, right)
    }

    static func noteOn(_ seconds: Double, _ key: UInt8, _ velocity: UInt8 = 90) -> Event {
        Event(frame: Int(seconds * ModelledPianoUnit.sampleRate), bytes: (0x90, key, velocity))
    }

    static func noteOff(_ seconds: Double, _ key: UInt8) -> Event {
        Event(frame: Int(seconds * ModelledPianoUnit.sampleRate), bytes: (0x80, key, 0))
    }

    static func pedal(_ seconds: Double, down: Bool) -> Event {
        Event(frame: Int(seconds * ModelledPianoUnit.sampleRate), bytes: (0xB0, 64, down ? 127 : 0))
    }
}

@MainActor
final class ModelledPianoTests: XCTestCase {
    private let rate = ModelledPianoUnit.sampleRate

    private func frames(_ seconds: Double) -> Int { Int(seconds * rate) }

    private func rms(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return 0 }
        return (samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
    }

    /// The frequency in `range` (scanned every `step` Hz) where `window` has the most energy.
    private func strongestFrequency(in window: [Float], range: ClosedRange<Double>, step: Double) -> Double {
        func magnitude(_ frequency: Double) -> Double {
            var re = 0.0, im = 0.0
            let w = 2 * Double.pi * frequency / rate
            for (i, v) in window.enumerated() {
                re += Double(v) * cos(w * Double(i)); im += Double(v) * sin(w * Double(i))
            }
            return (re * re + im * im).squareRoot()
        }
        return stride(from: range.lowerBound, through: range.upperBound, by: step).max { magnitude($0) < magnitude($1) }!
    }

    func testUnitPlaysANoteAtItsPitch() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let audio = driver.render(frames: frames(2.5), events: [
            UnitDriver.noteOn(0.1, 60), UnitDriver.noteOff(1.9, 60),
        ])
        XCTAssertEqual(audio.left.count, 120_000)
        // Silent before the strike, sounding after it, on both channels.
        XCTAssertLessThan(rms(audio.left[0..<4_800]), 1e-6)
        XCTAssertGreaterThan(rms(audio.left[9_600..<57_600]), 0.003)
        XCTAssertGreaterThan(rms(audio.right[9_600..<57_600]), 0.003)
        // The strike lands where the event is: within the engine's 128-frame block, plus the
        // hammer's flight.
        let onset = try XCTUnwrap(audio.left.firstIndex { abs($0) > 1e-4 })
        XCTAssertGreaterThanOrEqual(onset, 4_800)
        XCTAssertLessThan(onset, 4_800 + 128 + 960)

        // One second from 0.3 s: the fundamental of C4 within a hertz of 261.63.
        let mono = zip(audio.left, audio.right).map { ($0 + $1) / 2 }
        let fundamental = strongestFrequency(in: Array(mono[14_400..<62_400]), range: 240...285, step: 0.25)
        XCTAssertEqual(fundamental, 261.63, accuracy: 1.0)
        XCTAssertGreaterThanOrEqual(driver.unit.takeLoad().peakVoices, 1)
    }

    /// Events are placed by frame, not by buffer: the same performance rendered in buffers of
    /// another size is the same audio, sample for sample.
    func testOutputDoesNotDependOnTheBufferSize() throws {
        let events = [
            UnitDriver.pedal(0.03, down: true),
            UnitDriver.noteOn(0.05, 60), UnitDriver.noteOn(0.211, 64, 70), UnitDriver.noteOff(0.4, 60),
            UnitDriver.noteOff(0.45, 64), UnitDriver.pedal(0.6, down: false),
        ]
        let first = try UnitDriver()
        defer { first.finish() }
        let second = try UnitDriver()
        defer { second.finish() }
        let a = first.render(frames: frames(1), bufferFrames: 512, events: events)
        let b = second.render(frames: frames(1), bufferFrames: 441, events: events)
        XCTAssertGreaterThan(rms(a.left[...]), 0.001)
        XCTAssertEqual(a.left, b.left)
        XCTAssertEqual(a.right, b.right)
    }

    func testPedalSustainsReleasedNotesAndLiftingItDamps() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        // C4 E4 G4, the pedal holding them past their note-offs, then silence once it lifts.
        let audio = driver.render(frames: frames(3.5), events: [
            UnitDriver.pedal(0.05, down: true),
            UnitDriver.noteOn(0.1, 60, 80), UnitDriver.noteOff(0.3, 60),
            UnitDriver.noteOn(0.4, 64, 80), UnitDriver.noteOff(0.6, 64),
            UnitDriver.noteOn(0.7, 67, 80), UnitDriver.noteOff(0.9, 67),
            UnitDriver.pedal(2.0, down: false),
        ])
        let held = rms(audio.left[frames(1.5)..<frames(1.9)])
        let released = rms(audio.left[frames(3.2)..<frames(3.5)])
        XCTAssertGreaterThan(held, 0.002, "the pedal sustains the released notes")
        XCTAssertLessThan(released, held / 10, "the dampers fall when the pedal lifts")
    }

    /// What pause and seek rely on: silencing from the main thread stops every string and lifts
    /// the pedal; the main thread's pedal request is what play and seek restore.
    func testAllOffSilencesAndThePedalRequestHolds() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let ringing = driver.render(frames: frames(0.5), events: [
            UnitDriver.pedal(0.0, down: true),
            UnitDriver.noteOn(0.05, 48), UnitDriver.noteOn(0.05, 55), UnitDriver.noteOn(0.05, 64),
            UnitDriver.noteOff(0.2, 48), UnitDriver.noteOff(0.2, 55), UnitDriver.noteOff(0.2, 64),
        ])
        XCTAssertGreaterThan(rms(ringing.left[frames(0.4)...]), 0.002)

        driver.unit.allOff()
        let silenced = driver.render(frames: frames(0.3))
        XCTAssertLessThan(rms(silenced.left[frames(0.05)...]), 1e-6, "everything stops")
        XCTAssertLessThan(rms(silenced.right[frames(0.05)...]), 1e-6)

        // The pedal is up after all-off: a released note is damped.
        let start = Double(driver.frame) / rate
        let damped = driver.render(frames: frames(1.5), events: [
            UnitDriver.noteOn(start + 0.05, 60), UnitDriver.noteOff(start + 0.3, 60),
        ])
        // The pedal requested from the main thread holds the next one.
        driver.unit.setSustain(1)
        let start2 = Double(driver.frame) / rate
        let held = driver.render(frames: frames(1.5), events: [
            UnitDriver.noteOn(start2 + 0.05, 60), UnitDriver.noteOff(start2 + 0.3, 60),
        ])
        let dampedTail = rms(damped.left[frames(1.0)...])
        let heldTail = rms(held.left[frames(1.0)...])
        XCTAssertGreaterThan(heldTail, 0.001)
        XCTAssertLessThan(dampedTail, heldTail / 10)
    }

    // MARK: - The reference piece

    private struct Piece {
        var notes: [TranscribedNote] = []
        var pedals: [SustainPedalEvent] = []
        let duration: Double
    }

    /// The 20 s reference piece (dense and pedalled), three times over: 60 s.
    private func referencePiece() throws -> Piece {
        struct Reference: Decodable {
            struct Note: Decodable { let onset_sec: Double; let offset_sec: Double; let midi_note: Int; let midi_velocity: Int }
            struct Pedal: Decodable { let onset_sec: Double; let offset_sec: Double }
            let notes: [Note]
            let pedals: [Pedal]
        }
        guard let url = Bundle(for: Self.self).url(forResource: "reference_events", withExtension: "json", subdirectory: "Fixtures") else {
            throw XCTSkip("Fixtures/reference_events.json is not in the test bundle")
        }
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
        let pieceLength = 20.0
        var piece = Piece(duration: 3 * pieceLength)
        for repeatIndex in 0..<3 {
            let shift = Double(repeatIndex) * pieceLength
            piece.notes += reference.notes.map {
                TranscribedNote(onset: $0.onset_sec + shift, offset: $0.offset_sec + shift, key: $0.midi_note, velocity: $0.midi_velocity)
            }
            piece.pedals += reference.pedals.map { SustainPedalEvent(onset: $0.onset_sec + shift, offset: $0.offset_sec + shift) }
        }
        return piece
    }

    private func log(_ load: ModelledPianoLoad, _ label: String) {
        print(String(format: "[emulator] %@: audio=%.1fs buffers=%d buffer=%d frames average=%.1f%% peak=%.1f%% overruns=%d peakVoices=%d",
                     label, load.audioSeconds, load.buffers, load.bufferFrames, load.averageLoad * 100, load.peakLoad * 100,
                     load.overruns, load.peakVoices))
    }

    /// Plays the 60 s reference piece through the render block as fast as it goes and prints the
    /// load the instrumentation measured. On the simulator this is the Mac's CPU, so it only
    /// bounds what a phone can do.
    func testLoadOnTheReferencePiece() throws {
        let piece = try referencePiece()
        // The events the sequencer would send: notes clamped like the MIDI file, pedals merged.
        var events: [UnitDriver.Event] = []
        for note in piece.notes {
            events.append(UnitDriver.noteOn(note.onset, UInt8(note.key), UInt8(note.velocity)))
            events.append(UnitDriver.noteOff(note.offset, UInt8(note.key)))
        }
        for pedal in StandardMidiFile.mergedPedals(piece.pedals) {
            events.append(UnitDriver.pedal(pedal.onset, down: true))
            events.append(UnitDriver.pedal(pedal.offset, down: false))
        }
        events.sort { $0.frame < $1.frame }

        let driver = try UnitDriver()
        defer { driver.finish() }
        _ = driver.unit.takeLoad()
        _ = driver.render(frames: frames(piece.duration), bufferFrames: 512, events: events)
        let load = driver.unit.takeLoad()
        log(load, "reference piece, render block, 512-frame buffers")
        XCTAssertEqual(load.audioSeconds, 60, accuracy: 1e-9)
        XCTAssertGreaterThan(load.peakVoices, 1)
    }

    /// The same piece played live through `AudioManager` for its whole 60 s, as the app plays it.
    /// Only with `TEST_RUNNER_PT_LIVE_BENCHMARK=1` in xcodebuild's environment: it takes a minute.
    func testLiveLoadOnTheReferencePiece() async throws {
        guard ProcessInfo.processInfo.environment["PT_LIVE_BENCHMARK"] == "1" else {
            throw XCTSkip("set TEST_RUNNER_PT_LIVE_BENCHMARK=1 to play the reference piece live")
        }
        let piece = try referencePiece()
        let audioUrl = try silence(seconds: piece.duration)
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: audioUrl, notes: piece.notes, pedals: piece.pedals), on: audioManager)
        playback.play()
        XCTAssertNil(playback.playbackError)
        try await Task.sleep(for: .seconds(piece.duration))
        playback.pause()
        log(audioManager.playLoad, "reference piece, live")
        XCTAssertGreaterThan(audioManager.playLoad.peakVoices, 1)
    }

    // MARK: - Through AudioManager

    private func silence(seconds: Double) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ModelledPianoTests-\(UUID().uuidString).caf")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 2, interleaved: false)!
        let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let frames = AVAudioFrameCount(44100 * seconds)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        buffer.frameLength = frames
        try file.write(from: buffer)
        return url
    }

    /// The sequencer plays the piano live: Play right after staging waits for the engine, a seek
    /// keeps it playing, pause silences it, and the load is measured meanwhile.
    func testSequencerPlaysThePianoAndPauseSilencesIt() async throws {
        let audioUrl = try silence(seconds: 4)
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        // Long notes under the pedal: they would ring on if pause did not silence them.
        let notes = (0..<8).map { TranscribedNote(onset: Double($0) * 0.4, offset: Double($0) * 0.4 + 0.35, key: 60 + $0, velocity: 100) }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: audioUrl, notes: notes, pedals: [SustainPedalEvent(onset: 0, offset: 4)]), on: audioManager)
        XCTAssertEqual(audioManager.piano.volume, 1)

        final class Collector: @unchecked Sendable { let lock = NSLock(); var peak: Float = 0 }
        let collector = Collector()
        let tap: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            let peak = UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)).map(abs).max() ?? 0
            collector.lock.withLock { collector.peak = max(collector.peak, peak) }
        }
        func takePeak() -> Float { collector.lock.withLock { defer { collector.peak = 0 }; return collector.peak } }

        playback.seek(to: 0.3)
        playback.play()
        XCTAssertNil(playback.playbackError)
        XCTAssertTrue(audioManager.pianoUnit.hasEngine)
        XCTAssertTrue(playback.isPlaying)
        audioManager.piano.installTap(onBus: 0, bufferSize: 4096, format: nil, block: tap)
        try await Task.sleep(for: .seconds(0.8))
        XCTAssertGreaterThan(takePeak(), 0.01, "the piano is heard")

        playback.seek(to: 2.0)
        try await Task.sleep(for: .seconds(0.6))
        XCTAssertGreaterThan(takePeak(), 0.01, "and from the new position")

        playback.pause()
        try await Task.sleep(for: .seconds(0.3))
        _ = takePeak()
        try await Task.sleep(for: .seconds(0.5))
        audioManager.piano.removeTap(onBus: 0)
        XCTAssertLessThan(takePeak(), 1e-4, "nothing rings on after pause")

        let load = audioManager.playLoad
        XCTAssertGreaterThan(load.buffers, 0)
        XCTAssertGreaterThan(load.audioSeconds, 1)
        XCTAssertGreaterThanOrEqual(load.peakVoices, 1)
        XCTAssertGreaterThan(load.bufferFrames, 0)
    }

    /// The audio modes set the piano's volume as they did the sampler's.
    func testAudioModesSetThePianoVolume() {
        let audioManager = AudioManager()
        audioManager.selectAudio(.original)
        XCTAssertEqual(audioManager.piano.volume, 0)
        audioManager.selectAudio(.mix)
        XCTAssertEqual(audioManager.piano.volume, 0.6, accuracy: 1e-6)
        audioManager.selectAudio(.midi)
        XCTAssertEqual(audioManager.piano.volume, 1)
    }
}
