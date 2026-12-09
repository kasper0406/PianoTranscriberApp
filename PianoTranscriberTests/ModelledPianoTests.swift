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

/// Drives an `OutputLimiterUnit`'s render block directly, the way the audio engine does: its
/// pull block hands over the next frames of `input`.
@MainActor
private final class BusDriver {
    let node: AVAudioUnitEffect
    let unit: OutputLimiterUnit
    private let block: AUInternalRenderBlock
    private var frame = 0

    init() throws {
        (node, unit) = OutputLimiterUnit.makeEffect()
        try unit.allocateRenderResources()
        block = unit.internalRenderBlock
    }

    func finish() {
        unit.deallocateRenderResources()
    }

    /// The output for the next `left.count` frames of input, in buffers of `bufferFrames`.
    /// `beforeBuffer` runs ahead of each buffer's render with the buffer's first frame.
    func render(_ left: [Float], _ right: [Float], bufferFrames: Int = 512,
                beforeBuffer: (Int) -> Void = { _ in }) -> (left: [Float], right: [Float]) {
        let format = AVAudioFormat(standardFormatWithSampleRate: ModelledPianoUnit.sampleRate, channels: 2)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(bufferFrames))!
        var outLeft: [Float] = [], outRight: [Float] = []
        var offset = 0
        while offset < left.count {
            let count = min(bufferFrames, left.count - offset)
            let start = offset
            let pull: AURenderPullInputBlock = { _, _, frames, _, list in
                let buffers = UnsafeMutableAudioBufferListPointer(list)
                for (channel, source) in [left, right].enumerated() {
                    let destination = buffers[channel].mData!.assumingMemoryBound(to: Float.self)
                    source.withUnsafeBufferPointer { destination.update(from: $0.baseAddress! + start, count: Int(frames)) }
                }
                return noErr
            }
            beforeBuffer(start)
            var flags = AudioUnitRenderActionFlags()
            var timestamp = AudioTimeStamp()
            timestamp.mSampleTime = Double(frame)
            timestamp.mFlags = .sampleTimeValid
            buffer.frameLength = AVAudioFrameCount(count)
            let status = block(&flags, &timestamp, AUAudioFrameCount(count), 0, buffer.mutableAudioBufferList, nil, pull)
            XCTAssertEqual(status, noErr)
            outLeft += UnsafeBufferPointer(start: buffer.floatChannelData![0], count: count)
            outRight += UnsafeBufferPointer(start: buffer.floatChannelData![1], count: count)
            offset += count
            frame += count
        }
        return (outLeft, outRight)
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
        // The event (frame 4800) applies at the next start of the engine's 128-frame block.
        let block = 38 * 128
        // Silent before the strike, sounding after it, on both channels.
        XCTAssertLessThan(rms(audio.left[0..<block]), 1e-6)
        XCTAssertGreaterThan(rms(audio.left[9_600..<57_600]), 0.003)
        XCTAssertGreaterThan(rms(audio.right[9_600..<57_600]), 0.003)
        // The strike sounds within that block (the hammer is thrown at its start).
        let onset = try XCTUnwrap(audio.left.firstIndex { abs($0) > 1e-4 })
        XCTAssertGreaterThanOrEqual(onset, block)
        XCTAssertLessThan(onset, block + 128)

        // One second from 0.3 s: the fundamental of C4 within a hertz of 261.63.
        let mono = zip(audio.left, audio.right).map { ($0 + $1) / 2 }
        let fundamental = strongestFrequency(in: Array(mono[14_400..<62_400]), range: 240...285, step: 0.25)
        XCTAssertEqual(fundamental, 261.63, accuracy: 1.0)
        XCTAssertGreaterThanOrEqual(driver.unit.takeLoad().peakVoices, 1)
    }

    /// Events are placed by frame, not by buffer: the same performance rendered in buffers of
    /// another size is the same audio, sample for sample. Frame 385 takes effect at 512, the next
    /// engine block: a 441-frame buffer carries it over to the next one, a 100-frame buffer
    /// through two.
    func testOutputDoesNotDependOnTheBufferSize() throws {
        let events = [
            UnitDriver.Event(frame: 385, bytes: (0x90, 72, 60)),
            UnitDriver.pedal(0.03, down: true),
            UnitDriver.noteOn(0.05, 60), UnitDriver.noteOn(0.211, 64, 70), UnitDriver.noteOff(0.4, 60),
            UnitDriver.noteOff(0.45, 64), UnitDriver.pedal(0.6, down: false),
        ]
        let first = try UnitDriver()
        defer { first.finish() }
        let second = try UnitDriver()
        defer { second.finish() }
        let third = try UnitDriver()
        defer { third.finish() }
        let a = first.render(frames: frames(1), bufferFrames: 512, events: events)
        let b = second.render(frames: frames(1), bufferFrames: 441, events: events)
        // Shorter than an engine block: events are carried over more than one buffer.
        let c = third.render(frames: frames(1), bufferFrames: 100, events: events)
        XCTAssertGreaterThan(rms(a.left[...]), 0.001)
        XCTAssertEqual(a.left, b.left)
        XCTAssertEqual(a.right, b.right)
        XCTAssertEqual(a.left, c.left)
        XCTAssertEqual(a.right, c.right)
    }

    /// More events in one buffer than the unit hands the engine at once (256): split at a block
    /// start, so none is lost or moved. 212 pedal moves (ending up), then all 88 keys.
    func testABufferWithManyEventsIsSplitWithoutMovingThem() throws {
        var events = (0..<212).map { UnitDriver.Event(frame: 65, bytes: (0xB0, 64, $0 % 2 == 0 ? 127 : 0)) }
        events += (21...108).map { UnitDriver.Event(frame: 65, bytes: (0x90, UInt8($0), 70)) }
        var outputs: [[Float]] = []
        for bufferFrames in [512, 441, 200] {
            let driver = try UnitDriver()
            defer { driver.finish() }
            outputs.append(driver.render(frames: 4_800, bufferFrames: bufferFrames, events: events).left)
            XCTAssertEqual(driver.unit.takeLoad().peakVoices, 88, "every key is struck")
        }
        XCTAssertEqual(outputs[0], outputs[1])
        XCTAssertEqual(outputs[0], outputs[2])
        let onset = try XCTUnwrap(outputs[0].firstIndex { abs($0) > 1e-4 })
        XCTAssertGreaterThanOrEqual(onset, 128, "frame 65 takes effect at the next engine block")
        XCTAssertLessThan(onset, 256)
    }

    /// More events to carry over than fit (256): they go to the engine early but in order, so a
    /// key's note-off still follows its note-on and nothing is left held.
    func testCarryOverflowKeepsTheOrder() throws {
        let keys = (0..<150).map { UInt8(21 + $0 % 88) }
        let events = keys.map { UnitDriver.Event(frame: 440, bytes: (0x90, $0, 80)) }
            + keys.map { UnitDriver.Event(frame: 440, bytes: (0x80, $0, 0)) }
        let driver = try UnitDriver()
        defer { driver.finish() }
        let audio = driver.render(frames: frames(4), bufferFrames: 441, events: events)
        let struck = rms(audio.left[frames(0.05)..<frames(0.3)])
        XCTAssertGreaterThan(struck, 0.002)
        XCTAssertLessThan(rms(audio.left[frames(3.5)...]), struck / 1000, "no key is left held")
    }

    /// A pedal move carried over from the last buffer is older than a pedal restored after it.
    func testARestoredPedalOverridesACarriedPedalMove() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        // Frame 99 takes effect at 128: carried over from a 100-frame buffer.
        _ = driver.render(frames: 100, bufferFrames: 100, events: [UnitDriver.Event(frame: 99, bytes: (0xB0, 64, 127))])
        driver.unit.setSustain(0)
        let start = Double(driver.frame) / rate
        let audio = driver.render(frames: frames(2), events: [UnitDriver.noteOn(start + 0.05, 60), UnitDriver.noteOff(start + 0.3, 60)])
        let struck = rms(audio.left[frames(0.1)..<frames(0.3)])
        XCTAssertGreaterThan(struck, 0.002)
        XCTAssertLessThan(rms(audio.left[frames(1.5)...]), struck / 100, "the pedal is up: the note is damped")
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

    /// A key-release transcription (audio-to-midi v0.5.0) as the sequencer plays it: the MIDI file the
    /// app loads releases each key at its key-up, not at the pedal's release, and the pedal (CC 64)
    /// holds the string from there until it lifts. So the note rings on under the pedal (not cut short
    /// at key-up), is damped once the pedal lifts (not held on by a note extended to the pedal's end),
    /// and without the pedal stops at the key-up.
    func testKeyReleaseTranscriptionIsHeldByThePedalUntilItLifts() throws {
        let note = TranscribedNote(onset: 0.2, offset: 0.4, key: 60, velocity: 90)
        func play(pedals: [SustainPedalEvent]) throws -> (struck: Double, held: Double, after: Double) {
            var piece = Piece(duration: 3)
            piece.notes = [note]
            piece.pedals = pedals
            let (events, pedalDown) = sequencerEvents(piece)
            XCTAssertFalse(pedalDown)
            let offs = events.filter { $0.bytes.0 & 0xF0 == 0x80 || ($0.bytes.0 & 0xF0 == 0x90 && $0.bytes.2 == 0) }
            XCTAssertEqual(offs.map(\.frame), [frames(0.4)], "the key comes up at its key release, whatever the pedal")
            let driver = try UnitDriver()
            defer { driver.finish() }
            let audio = driver.render(frames: frames(3), events: events)
            return (rms(audio.left[frames(0.25)..<frames(0.4)]), rms(audio.left[frames(1.0)..<frames(1.4)]),
                    rms(audio.left[frames(2.4)..<frames(2.8)]))
        }
        let pedalled = try play(pedals: [SustainPedalEvent(onset: 0.1, offset: 2.0)])
        let unpedalled = try play(pedals: [])
        let liftedEarly = try play(pedals: [SustainPedalEvent(onset: 0.1, offset: 0.6)])
        print(String(format: "[emulator] key-release note RMS struck/held(1.0-1.4 s)/after(2.4-2.8 s): pedal to 2.0 s %.5f/%.5f/%.5f, no pedal %.5f/%.5f/%.5f, pedal to 0.6 s %.5f/%.5f/%.5f",
                     pedalled.struck, pedalled.held, pedalled.after, unpedalled.struck, unpedalled.held, unpedalled.after,
                     liftedEarly.struck, liftedEarly.held, liftedEarly.after))
        XCTAssertGreaterThan(pedalled.struck, 0.002)
        XCTAssertGreaterThan(pedalled.held, pedalled.struck / 10, "the pedal keeps the released key ringing")
        XCTAssertLessThan(pedalled.after, pedalled.held / 10, "the dampers fall when the pedal lifts")
        XCTAssertLessThan(unpedalled.held, pedalled.held / 10, "without the pedal the note stops at the key release")
        XCTAssertLessThan(liftedEarly.held, pedalled.held / 10, "the note stops when the pedal lifts, after the key")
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
        // The pedal requested from the main thread holds the next one, and is put down silently.
        driver.unit.setSustain(1)
        let start2 = Double(driver.frame) / rate
        let held = driver.render(frames: frames(1.5), events: [
            UnitDriver.noteOn(start2 + 0.05, 60), UnitDriver.noteOff(start2 + 0.3, 60),
        ])
        // (What is left is the damped note's tail, below -100 dB; a pedal stamp is ~-60 dB.)
        XCTAssertLessThan(rms(held.left[..<frames(0.04)]), 1e-5, "restoring the pedal makes no pedal noise")
        let dampedTail = rms(damped.left[frames(1.0)...])
        let heldTail = rms(held.left[frames(1.0)...])
        XCTAssertGreaterThan(heldTail, 0.001)
        XCTAssertLessThan(dampedTail, heldTail / 10)
    }

    /// A seek drops the note-offs of the old position: all-off must stop keys still held.
    func testAllOffStopsHeldNotes() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let ringing = driver.render(frames: frames(0.5), events: [
            UnitDriver.noteOn(0.05, 36, 110), UnitDriver.noteOn(0.05, 60, 110), UnitDriver.noteOn(0.05, 84, 110),
        ])
        XCTAssertGreaterThan(rms(ringing.left[frames(0.3)...]), 0.002)
        driver.unit.allOff()
        let after = driver.render(frames: frames(2), bufferFrames: 441)
        let peak = zip(after.left, after.right).map { max(abs($0), abs($1)) }.max() ?? 1
        XCTAssertEqual(peak, 0, "nothing sounds after all-off, and no key is stuck")
    }

    /// CC 120 (all sound off) silences at its frame and leaves the pedal where it was.
    func testAllSoundOffSilencesAndKeepsThePedal() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let audio = driver.render(frames: frames(2.5), events: [
            UnitDriver.pedal(0.0, down: true),
            UnitDriver.noteOn(0.05, 48), UnitDriver.noteOn(0.05, 64), UnitDriver.noteOff(0.2, 48), UnitDriver.noteOff(0.2, 64),
            UnitDriver.Event(frame: frames(0.5), bytes: (0xB0, 120, 0)),
            UnitDriver.noteOn(1.0, 60), UnitDriver.noteOff(1.2, 60),
        ])
        // Frame 24000 is in the engine block 23936-24063: silence from 24064 exactly.
        let boundary = 188 * 128
        XCTAssertGreaterThan(rms(audio.left[frames(0.3)..<boundary]), 0.002)
        XCTAssertGreaterThan(abs(audio.left[boundary - 1]) + abs(audio.right[boundary - 1]), 0)
        XCTAssertEqual(rms(audio.left[boundary..<frames(1.0) - 128]), 0, "silent from CC 120's engine block")
        XCTAssertGreaterThan(rms(audio.left[frames(2.0)...]), 0.001, "the pedal still holds a released note")
    }

    /// CC 123 (all notes off) releases held keys and leaves the pedal: with it up their dampers
    /// fall, with it down they ring on (where an all-sound-off would have silenced them).
    func testAllNotesOffReleasesHeldKeys() throws {
        func render(pedal: Bool) throws -> (held: Double, after: Double) {
            let driver = try UnitDriver()
            defer { driver.finish() }
            let audio = driver.render(frames: frames(2.5), events: (pedal ? [UnitDriver.pedal(0.0, down: true)] : []) + [
                UnitDriver.noteOn(0.05, 48), UnitDriver.noteOn(0.05, 64),
                UnitDriver.Event(frame: frames(0.5), bytes: (0xB0, 123, 0)),
            ])
            return (rms(audio.left[frames(0.3)..<frames(0.5)]), rms(audio.left[frames(2.0)...]))
        }
        let up = try render(pedal: false)
        XCTAssertGreaterThan(up.held, 0.002)
        XCTAssertLessThan(up.after, up.held / 100, "the dampers fall")
        let down = try render(pedal: true)
        XCTAssertGreaterThan(down.after, down.held / 10, "the pedal keeps the released keys ringing")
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

    /// What the sequencer plays for `piece`: the channel events of the Standard MIDI File the app
    /// loads into it (tick rounding, note clamping and same-tick order included), at `rate`; and
    /// whether the pedal is down at 0, which `AudioManager.play()` sets before starting.
    private func sequencerEvents(_ piece: Piece, rate: Double = ModelledPianoUnit.sampleRate) -> (events: [UnitDriver.Event], pedalDown: Bool) {
        let timeBase = MidiTimeBase()
        let bytes = [UInt8](StandardMidiFile.data(notes: piece.notes, pedals: piece.pedals, timeBase: timeBase))
        var index = 22 // MThd (14 bytes), then "MTrk" and the track length
        var tick = 0
        var events: [UnitDriver.Event] = []
        func quantity() -> Int {
            var value = 0
            while true {
                let byte = bytes[index]
                index += 1
                value = value << 7 | Int(byte & 0x7F)
                if byte & 0x80 == 0 { return value }
            }
        }
        while index < bytes.count {
            tick += quantity()
            if bytes[index] == 0xFF {
                index += 2
                index += quantity()
            } else {
                let seconds = timeBase.seconds(fromBeats: Double(tick) / Double(timeBase.ticksPerQuarterNote))
                events.append(UnitDriver.Event(frame: Int((seconds * rate).rounded()),
                                               bytes: (bytes[index], bytes[index + 1], bytes[index + 2])))
                index += 3
            }
        }
        return (events, piece.pedals.contains { $0.contains(0) })
    }

    /// The first 20 s of the reference piece, and the same played loud (every velocity +40,
    /// at most 127): what the output level is measured on.
    private func auditionPassages() throws -> [(name: String, piece: Piece)] {
        let reference = try referencePiece()
        var normal = Piece(duration: 20)
        normal.notes = reference.notes.filter { $0.onset < 20 }
        normal.pedals = reference.pedals.filter { $0.onset < 20 }
        var loud = normal
        loud.notes = normal.notes.map {
            TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.key, velocity: min($0.velocity + 40, 127))
        }
        return [("reference", normal), ("loud", loud)]
    }

    /// What the app hears from `audio`: it through the output bus (`PeakLimiter.Settings.app`) in
    /// buffers of `bufferFrames`, flushed, with the bus's latency taken off so that frame i of the
    /// result is frame i of `audio`; and the limiter's gain on each frame.
    private func throughBus(_ audio: (left: [Float], right: [Float]), settings: PeakLimiter.Settings = .app,
                            bufferFrames: Int = 512) -> (left: [Float], right: [Float], gains: [Float]) {
        var limiter = PeakLimiter(settings: settings, sampleRate: rate)
        let latency = limiter.latency
        let count = audio.left.count + latency
        let inLeft = audio.left + [Float](repeating: 0, count: latency)
        let inRight = audio.right + [Float](repeating: 0, count: latency)
        var left = [Float](repeating: 0, count: count), right = left, gains = left
        inLeft.withUnsafeBufferPointer { il in inRight.withUnsafeBufferPointer { ir in
            left.withUnsafeMutableBufferPointer { ol in right.withUnsafeMutableBufferPointer { or in
                gains.withUnsafeMutableBufferPointer { g in
                    var start = 0
                    while start < count {
                        let n = min(bufferFrames, count - start)
                        limiter.process(left: il.baseAddress! + start, right: ir.baseAddress! + start,
                                        into: ol.baseAddress! + start, or.baseAddress! + start, frames: n, gains: g.baseAddress! + start)
                        start += n
                    }
                }
            }}
        }}
        return (Array(left[latency...]), Array(right[latency...]), Array(gains[latency...]))
    }

    private func peak(_ audio: (left: [Float], right: [Float])) -> Float {
        zip(audio.left, audio.right).map { max(abs($0), abs($1)) }.max() ?? 0
    }

    /// The engine's output for `piece` at the app's settings (its calibrated 0 dB), as the sequencer plays it.
    private func renderEngine(_ piece: Piece, tail: Double = 1, level: Float? = nil) throws -> (left: [Float], right: [Float]) {
        let (events, pedalDown) = sequencerEvents(piece)
        let driver = try UnitDriver()
        defer { driver.finish() }
        if let level { driver.unit.setOutputLevel(level) }
        driver.unit.setSustain(pedalDown ? 1 : 0)
        return driver.render(frames: frames(piece.duration + tail), bufferFrames: 512, events: events)
    }

    private func passage(_ name: String) throws -> Piece {
        guard let piece = try auditionPassages().first(where: { $0.name == name })?.piece else {
            throw XCTSkip("no \(name) passage")
        }
        return piece
    }

    /// The engine plays at its calibrated level, where its safety clipper (`soft_clip` in
    /// piano-emulator's soundboard.rs: a per-sample tanh from -1 dBFS, which distorts whatever it
    /// holds back) is idle: the reference passage with every velocity +40 (up to 127) peaks well
    /// under its threshold. The loudness is made up on the output bus instead.
    func testTheEngineStaysUnderItsClipperAtTheAppsSettings() throws {
        let audio = try renderEngine(try passage("loud"))
        let peak = peak(audio)
        print(String(format: "[emulator] loud passage from the engine at the app's settings: peak %.2f dBFS", 20 * log10(Double(peak))))
        XCTAssertGreaterThan(peak, 0.05, "the passage is played")
        XCTAssertLessThanOrEqual(peak, 0.891_251, "the engine's clipper stays idle on loud playing")
    }

    /// The loud passage through the output bus: raised by the makeup gain past full scale, held
    /// under the ceiling by the limiter, and still loud.
    func testTheOutputBusHoldsLoudPlayingUnderItsCeiling() throws {
        let engine = try renderEngine(try passage("loud"))
        let bus = throughBus(engine)
        let settings = PeakLimiter.Settings.app
        let ceiling = Float(pow(10, Double(settings.ceilingDB) / 20))
        let raised = peak(engine) * Float(pow(10, Double(settings.gainDB) / 20))
        let out = peak((bus.left, bus.right))
        let reduction = -20 * log10(Double(bus.gains.min() ?? 1))
        print(String(format: "[bus] loud passage: %.2f dBFS raised, %.3f dBFS out, at most %.2f dB of limiting, more than 0.1 dB on %.1f %% of frames",
                     20 * log10(Double(raised)), 20 * log10(Double(out)), reduction,
                     100 * Double(bus.gains.filter { $0 < 0.988_553 }.count) / Double(bus.gains.count)))
        XCTAssertGreaterThan(raised, 1, "the makeup gain alone would take the passage past full scale")
        XCTAssertLessThanOrEqual(out, ceiling, "nothing passes the ceiling")
        XCTAssertGreaterThan(out, ceiling * 0.95, "the loudest peak is brought to the ceiling, not below it")
        XCTAssertTrue(bus.left.allSatisfy(\.isFinite) && bus.right.allSatisfy(\.isFinite))
    }

    /// Where nothing nears the ceiling the bus is the makeup gain and nothing else: every frame
    /// of the reference passage comes out as the engine's frame times the gain, bit for bit, `latency` later.
    func testAQuietPassageThroughTheBusIsTheEngineTimesTheGain() throws {
        let engine = try renderEngine(try passage("reference"))
        let bus = throughBus(engine)
        let makeup = Float(pow(10, Double(PeakLimiter.Settings.app.gainDB) / 20))
        print(String(format: "[bus] reference passage: engine peak %.2f dBFS, %.2f dBFS out",
                     20 * log10(Double(peak(engine))), 20 * log10(Double(peak((bus.left, bus.right))))))
        XCTAssertGreaterThan(peak(engine), 0.01, "the passage is played")
        XCTAssertEqual(bus.gains.min(), 1, "the limiter never acts")
        XCTAssertEqual(bus.left, engine.left.map { $0 * makeup })
        XCTAssertEqual(bus.right, engine.right.map { $0 * makeup })
    }

    /// The limiter is a function of its input alone: the same input in buffers of other sizes,
    /// or a second time, gives the same output, sample for sample.
    func testTheLimiterIsDeterministic() throws {
        let engine = try renderEngine(try passage("loud"), tail: 0.5)
        let a = throughBus(engine, bufferFrames: 512)
        let b = throughBus(engine, bufferFrames: 441)
        let c = throughBus(engine, bufferFrames: 100)
        let again = throughBus(engine, bufferFrames: 512)
        XCTAssertLessThan(a.gains.min() ?? 1, 0.9, "the limiter acts on this passage")
        XCTAssertEqual(a.left, b.left)
        XCTAssertEqual(a.right, b.right)
        XCTAssertEqual(a.left, c.left)
        XCTAssertEqual(a.right, c.right)
        XCTAssertEqual(a.left, again.left)
        XCTAssertEqual(a.right, again.right)
    }

    /// The gain comes down ahead of a peak, not at it, and for the peaks between samples too: a
    /// full-scale 6 kHz tone after silence, phased so that its samples reach only 0.924 (-0.69 dB)
    /// and its peaks fall between them, is limited from its first sample to where its true peak,
    /// not its samples, meets the ceiling. (A limiter that looked at samples alone would let the
    /// tone's peaks 0.69 dB over.)
    func testTheLimiterLooksAheadAndCatchesInterSamplePeaks() {
        let count = frames(0.5)
        let onset = frames(0.1)
        let tone = (0..<count).map { $0 < onset ? Float(0) : Float(sin(Double.pi / 4 * Double($0) + .pi / 8)) }
        let bus = throughBus((tone, tone))
        let settings = PeakLimiter.Settings.app
        let ceiling = pow(10, Double(settings.ceilingDB) / 20)
        let makeup = pow(10, Double(settings.gainDB) / 20)
        let steady = Double(bus.gains[onset + frames(0.1)])
        let truePeak = steady * makeup
        print(String(format: "[bus] 6 kHz tone: gain %.4f, true peak out %.3f dBTP, sample peak %.3f dBFS", steady,
                     20 * log10(truePeak), 20 * log10(Double(peak((bus.left, bus.right))))))
        XCTAssertLessThanOrEqual(20 * log10(truePeak), settings.ceilingDB.double + 0.05, "the true peak stays at the ceiling")
        XCTAssertGreaterThan(20 * log10(truePeak), settings.ceilingDB.double - 0.1, "and is not held lower than it needs")
        XCTAssertLessThanOrEqual(Double(bus.gains[onset]), steady * 1.0001, "limited from the first sample")
        XCTAssertEqual(bus.gains[..<(onset - frames(0.004))].min(), 1, "no earlier than the lookahead")
        XCTAssertLessThanOrEqual(Double(peak((bus.left, bus.right))), ceiling * 0.93, "the samples sit 0.69 dB under the ceiling")
    }

    private func writeWAV(_ url: URL, left: [Float], right: [Float], sampleRate: Double) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(left.count))!
        buffer.frameLength = AVAudioFrameCount(left.count)
        left.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: left.count) }
        right.withUnsafeBufferPointer { buffer.floatChannelData![1].update(from: $0.baseAddress!, count: right.count) }
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
    }

    /// Renders the audition passages as the app plays them (the render block, then the output
    /// bus) and writes them as 32-bit float WAVs to `PT_AUDITION_DIR`: `<passage>-<PT_AUDITION_TAG>`
    /// is what the app plays, `-engine` the engine's output ahead of the bus. Only with
    /// `TEST_RUNNER_PT_AUDITION_DIR` set.
    func testAuditionRenders() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["PT_AUDITION_DIR"] else {
            throw XCTSkip("set TEST_RUNNER_PT_AUDITION_DIR to write the audition renders")
        }
        let tag = environment["PT_AUDITION_TAG"] ?? "render"
        let outputDirectory = URL(fileURLWithPath: directory)
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let ceiling = Float(pow(10, Double(PeakLimiter.Settings.app.ceilingDB) / 20))
        for (name, piece) in try auditionPassages() {
            let engine = try renderEngine(piece, tail: 3)
            let again = try renderEngine(piece, tail: 3)
            XCTAssertEqual(engine.left, again.left, "\(name): two runs are identical")
            XCTAssertEqual(engine.right, again.right, "\(name): two runs are identical")
            // -1 dBFS: below it the engine's clipper is bit-transparent.
            XCTAssertLessThanOrEqual(peak(engine), 0.891_251, "\(name): the engine's clipper stays idle")
            let bus = throughBus(engine)
            XCTAssertLessThanOrEqual(peak((bus.left, bus.right)), ceiling, "\(name): nothing passes the bus's ceiling")
            XCTAssertTrue(bus.left.allSatisfy(\.isFinite) && bus.right.allSatisfy(\.isFinite))
            try writeWAV(outputDirectory.appendingPathComponent("\(name)-\(tag).wav"), left: bus.left, right: bus.right, sampleRate: rate)
            try writeWAV(outputDirectory.appendingPathComponent("\(name)-\(tag)-engine.wav"), left: engine.left, right: engine.right, sampleRate: rate)
            print(String(format: "[audition] %@ %@: engine peak %.2f dBFS, %.2f dBFS out of the bus", name, tag,
                         20 * log10(Double(peak(engine))), 20 * log10(Double(peak((bus.left, bus.right))))))
        }
    }

    /// The same passages on main's sampler (`AVAudioUnitSampler` with PianoSamples.sf2 into the
    /// mixer at 44.1 kHz, volume 1), rendered offline with each event at its 32-frame slice, as
    /// `<passage>-sampler.wav`. Only with `TEST_RUNNER_PT_AUDITION_DIR` and `TEST_RUNNER_PT_SAMPLER_SF2`.
    func testSamplerAuditionRenders() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["PT_AUDITION_DIR"], let soundFont = environment["PT_SAMPLER_SF2"] else {
            throw XCTSkip("set TEST_RUNNER_PT_AUDITION_DIR and TEST_RUNNER_PT_SAMPLER_SF2 to render the sampler")
        }
        for (name, piece) in try auditionPassages() {
            let (left, right) = try renderSampler(piece, soundFont: soundFont)
            try writeWAV(URL(fileURLWithPath: directory).appendingPathComponent("\(name)-sampler.wav"), left: left, right: right, sampleRate: 44100)
        }
    }

    /// `piece` on main's sampler at 44.1 kHz (see `testSamplerAuditionRenders`).
    private func renderSampler(_ piece: Piece, soundFont: String) throws -> (left: [Float], right: [Float]) {
        let samplerRate = 44100.0
        let engine = AVAudioEngine()
        let sampler = AVAudioUnitSampler()
        engine.attach(sampler)
        let format = AVAudioFormat(standardFormatWithSampleRate: samplerRate, channels: 2)!
        engine.connect(sampler, to: engine.mainMixerNode, format: format)
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
        try engine.start()
        try sampler.loadInstrument(at: URL(fileURLWithPath: soundFont))
        let (events, pedalDown) = sequencerEvents(piece, rate: samplerRate)
        sampler.sendController(StandardMidiFile.sustainController, withValue: pedalDown ? 127 : 0, onChannel: 0)
        let length = Int((piece.duration + 3) * samplerRate)
        let slice = 32
        let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: AVAudioFrameCount(slice))!
        var left: [Float] = [], right: [Float] = []
        var next = 0
        var frame = 0
        while frame < length {
            while next < events.count, events[next].frame < frame + slice {
                let (status, key, value) = events[next].bytes
                switch status & 0xF0 {
                case 0x90: sampler.startNote(key, withVelocity: value, onChannel: 0)
                case 0x80: sampler.stopNote(key, onChannel: 0)
                default: sampler.sendController(key, withValue: value, onChannel: 0)
                }
                next += 1
            }
            let status = try engine.renderOffline(AVAudioFrameCount(slice), to: buffer)
            XCTAssertEqual(status, .success)
            left += UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
            right += UnsafeBufferPointer(start: buffer.floatChannelData![1], count: Int(buffer.frameLength))
            frame += slice
        }
        engine.stop()
        return (left, right)
    }

    /// Stereo audio at the engine's rate converted to `sampleRate` by `AVAudioConverter`, as the
    /// output node would where the hardware runs at another rate.
    private func convert(_ left: [Float], _ right: [Float], to sampleRate: Double) throws -> (left: [Float], right: [Float]) {
        let from = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        let to = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
        let input = AVAudioPCMBuffer(pcmFormat: from, frameCapacity: AVAudioFrameCount(left.count))!
        input.frameLength = AVAudioFrameCount(left.count)
        left.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: left.count) }
        right.withUnsafeBufferPointer { input.floatChannelData![1].update(from: $0.baseAddress!, count: right.count) }
        let converter = try XCTUnwrap(AVAudioConverter(from: from, to: to))
        let capacity = AVAudioFrameCount(Double(left.count) * sampleRate / rate) + 4096
        let output = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: capacity)!
        var given = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, inputStatus in
            if given {
                inputStatus.pointee = .endOfStream
                return nil
            }
            given = true
            inputStatus.pointee = .haveData
            return input
        }
        if let error { throw error }
        XCTAssertNotEqual(status, .error)
        let count = Int(output.frameLength)
        return (Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: count)),
                Array(UnsafeBufferPointer(start: output.floatChannelData![1], count: count)))
    }

    /// A transcription in the app-events format (`{"notes": [{onset_sec, offset_sec, midi_note,
    /// midi_velocity}], "pedals": [{onset_sec, offset_sec}]}`, what `-PTSheetMusicOutput` writes).
    private func transcriptionPiece(at path: String) throws -> Piece {
        struct Events: Decodable {
            struct Note: Decodable { let onset_sec: Double; let offset_sec: Double; let midi_note: Int; let midi_velocity: Int }
            struct Pedal: Decodable { let onset_sec: Double; let offset_sec: Double }
            let notes: [Note]
            let pedals: [Pedal]
        }
        let events = try JSONDecoder().decode(Events.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let end = max(events.notes.map(\.offset_sec).max() ?? 0, events.pedals.map(\.offset_sec).max() ?? 0)
        var piece = Piece(duration: end)
        piece.notes = events.notes.map {
            TranscribedNote(onset: $0.onset_sec, offset: $0.offset_sec, key: $0.midi_note, velocity: $0.midi_velocity)
        }
        piece.pedals = events.pedals.map { SustainPedalEvent(onset: $0.onset_sec, offset: $0.offset_sec) }
        return piece
    }

    /// Diagnostics for a whole transcription (`TEST_RUNNER_PT_DIAG_EVENTS`, app-events JSON) played
    /// as the app plays it, written to `PT_AUDITION_DIR`: `<PT_AUDITION_TAG>-L0.wav`, the engine at
    /// the app's settings (0 dB); `<tag>-bus.wav`, that through the output bus with its latency
    /// taken off (frame i is the engine's frame i), with the limiter's gain on each frame as raw
    /// float32 in `<tag>-bus.gain` and the bus converted to 44.1 kHz by `AVAudioConverter` in
    /// `<tag>-bus-44k.wav`; `<tag>-L<level>.wav` for each other engine level of `PT_DIAG_LEVELS` (dB,
    /// default none); `<tag>-timing-<frames>.csv` (per buffer: first frame, render time over the
    /// buffer's duration, voices) for each size of `PT_DIAG_BUFFERS` (default 512); and with
    /// `PT_SAMPLER_SF2` also `<tag>-sampler.wav`. 512-frame buffers throughout.
    func testTranscriptionDiagnosticRenders() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["PT_DIAG_EVENTS"], let directory = environment["PT_AUDITION_DIR"] else {
            throw XCTSkip("set TEST_RUNNER_PT_DIAG_EVENTS and TEST_RUNNER_PT_AUDITION_DIR to render a transcription's diagnostics")
        }
        let tag = environment["PT_AUDITION_TAG"] ?? "diag"
        let outputDirectory = URL(fileURLWithPath: directory)
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let piece = try transcriptionPiece(at: path)
        let (events, pedalDown) = sequencerEvents(piece)
        let length = frames(piece.duration + 3)
        // The MIDI file the sequencer plays, for rendering elsewhere (piano-emulator's CLI).
        try StandardMidiFile.data(notes: piece.notes, pedals: piece.pedals, timeBase: MidiTimeBase())
            .write(to: outputDirectory.appendingPathComponent("\(tag).mid"))
        func list(_ key: String, _ fallback: String) -> [String] {
            (environment[key] ?? fallback).split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }

        let engine = try renderEngine(piece, tail: 3)
        print(String(format: "[diag] %@ engine at the app's settings: peak %.3f dBFS", tag, 20 * log10(Double(peak(engine)))))
        try writeWAV(outputDirectory.appendingPathComponent("\(tag)-L0.wav"), left: engine.left, right: engine.right, sampleRate: rate)
        let start = ContinuousClock.now
        let bus = throughBus(engine)
        let busTime = ContinuousClock.now - start
        let busSeconds = Double(busTime.components.seconds) + Double(busTime.components.attoseconds) * 1e-18
        print(String(format: "[diag] %@ bus: peak %.3f dBFS, at most %.2f dB of limiting, more than 0.1 dB on %.2f %% of frames; %.3f s for %.1f s of audio (%.3f %% of real time)",
                     tag, 20 * log10(Double(peak((bus.left, bus.right)))), -20 * log10(Double(bus.gains.min() ?? 1)),
                     100 * Double(bus.gains.filter { $0 < 0.988_553 }.count) / Double(bus.gains.count),
                     busSeconds, Double(length) / rate, 100 * busSeconds / (Double(length) / rate)))
        try writeWAV(outputDirectory.appendingPathComponent("\(tag)-bus.wav"), left: bus.left, right: bus.right, sampleRate: rate)
        try bus.gains.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: outputDirectory.appendingPathComponent("\(tag)-bus.gain"))
        let converted = try convert(bus.left, bus.right, to: 44100)
        try writeWAV(outputDirectory.appendingPathComponent("\(tag)-bus-44k.wav"), left: converted.left, right: converted.right, sampleRate: 44100)

        for name in list("PT_DIAG_LEVELS", "") {
            guard let level = Float(name) else { continue }
            let audio = try renderEngine(piece, tail: 3, level: level)
            print(String(format: "[diag] %@ engine at %g dB: peak %.3f dBFS", tag, level, 20 * log10(Double(peak(audio)))))
            try writeWAV(outputDirectory.appendingPathComponent("\(tag)-L\(name).wav"), left: audio.left, right: audio.right, sampleRate: rate)
        }

        for bufferFrames in list("PT_DIAG_BUFFERS", "512").compactMap(Int.init) {
            let driver = try UnitDriver()
            defer { driver.finish() }
            driver.unit.setSustain(pedalDown ? 1 : 0)
            _ = driver.unit.takeLoad()
            var csv = "frame,load,voices\n"
            var total = ModelledPianoLoad()
            var next = 0
            while driver.frame < length {
                let start = driver.frame
                let count = min(bufferFrames, length - start)
                var end = next
                while end < events.count, events[end].frame < start + count { end += 1 }
                _ = driver.render(frames: count, bufferFrames: count, events: Array(events[next..<end]))
                next = end
                let load = driver.unit.takeLoad()
                total.merge(load)
                csv += String(format: "%d,%.6f,%d\n", start, load.peakLoad, load.peakVoices)
            }
            log(total, "\(tag), render block, \(bufferFrames)-frame buffers")
            try Data(csv.utf8).write(to: outputDirectory.appendingPathComponent("\(tag)-timing-\(bufferFrames).csv"))
        }

        if let soundFont = environment["PT_SAMPLER_SF2"] {
            let (left, right) = try renderSampler(piece, soundFont: soundFont)
            try writeWAV(outputDirectory.appendingPathComponent("\(tag)-sampler.wav"), left: left, right: right, sampleRate: 44100)
        }
    }

    /// Plays the 60 s reference piece through the render block as fast as it goes and prints the
    /// load the instrumentation measured. On the simulator this is the Mac's CPU, so it only
    /// bounds what a phone can do.
    func testLoadOnTheReferencePiece() throws {
        let piece = try referencePiece()
        let (events, pedalDown) = sequencerEvents(piece)
        let driver = try UnitDriver()
        defer { driver.finish() }
        driver.unit.setSustain(pedalDown ? 1 : 0)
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

    // MARK: - The output bus as an audio unit

    /// The unit plays what `PeakLimiter` does with `.app`, `latency` later, and says so.
    func testTheBusUnitIsTheLimiterWithItsLatency() throws {
        let bus = try BusDriver()
        defer { bus.finish() }
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        XCTAssertEqual(bus.unit.latency, Double(latency) / rate, accuracy: 1e-12)
        XCTAssertEqual(bus.unit.latency, 0.003, accuracy: 0.0002, "about 3 ms")
        // A tone that rises past the ceiling after the makeup gain.
        let count = frames(1)
        let tone = (0..<count).map { Float(0.5 * Double($0) / Double(count) * sin(2 * .pi * 440 * Double($0) / rate)) }
        let out = bus.render(tone, tone, bufferFrames: 441)
        let expected = throughBus((tone, tone))
        XCTAssertEqual(Array(out.left[latency...]), Array(expected.left[..<(count - latency)]))
        XCTAssertEqual(Array(out.right[latency...]), Array(expected.right[..<(count - latency)]))
        let statistics = bus.unit.takeStatistics()
        XCTAssertEqual(statistics.frames, count)
        XCTAssertGreaterThan(statistics.maximumReductionDB, 3)
        XCTAssertGreaterThan(statistics.limitedFrames, 0)
        XCTAssertEqual(bus.unit.takeStatistics().frames, 0, "taking the statistics starts a new measurement")
    }

    /// After the piano's all-off (a seek or a pause during loud playing) the bus starts afresh:
    /// what plays next comes out at the makeup gain from its first frame, not at the gain the
    /// cut passage needed. Without the all-off, the gain would still be recovering.
    func testTheBusHoldsNoGainFromAPassageCutByTheAllOff() throws {
        let loud = (0..<frames(0.5)).map { Float(sin(2 * .pi * 110 * Double($0) / rate)) }
        let soft = (0..<frames(0.5)).map { Float(0.01 * sin(2 * .pi * 330 * Double($0) / rate)) }
        let makeup = Float(pow(10, Double(PeakLimiter.Settings.app.gainDB) / 20))
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        func play(cut: Bool) throws -> [Float] {
            let silences = SilenceCount()
            let bus = try BusDriver()
            defer { bus.finish() }
            bus.unit.resetOnSilence(of: silences)
            _ = bus.render(loud, loud)
            // The piano applies the all-off in the render the bus pulls: the next buffer.
            if cut { silences.value.pointee.add(1, ordering: .releasing) }
            return bus.render(soft, soft).left
        }
        let afresh = try play(cut: true)
        XCTAssertEqual(afresh[..<latency].map(abs).max(), 0, "the cut passage's last 3 ms are dropped")
        XCTAssertEqual(Array(afresh[latency...]), soft[..<(soft.count - latency)].map { $0 * makeup },
                       "the next passage at the makeup gain from its first frame")
        let held = try play(cut: false)
        let heldRatio = (held[frames(0.05)..<frames(0.1)].map(abs).max() ?? 0) / (0.01 * makeup)
        XCTAssertLessThan(heldRatio, 0.5, "without the all-off the gain of the loud passage would linger")

        // `reset()` (the audio engine's) starts afresh the same way.
        let bus = try BusDriver()
        defer { bus.finish() }
        _ = bus.render(loud, loud)
        bus.unit.reset()
        let reset = bus.render(soft, soft).left
        XCTAssertEqual(reset, afresh)
    }

    /// The piano's render block raises its silence count once for each all-off it applies.
    func testAllOffRaisesTheSilenceCount() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let silences = driver.unit.silences.value
        let before = silences.pointee.load(ordering: .acquiring)
        _ = driver.render(frames: 512)
        XCTAssertEqual(silences.pointee.load(ordering: .acquiring), before)
        driver.unit.allOff(thenSustain: 1)
        XCTAssertEqual(silences.pointee.load(ordering: .acquiring), before, "applied by the render block, not when requested")
        _ = driver.render(frames: 512)
        XCTAssertEqual(silences.pointee.load(ordering: .acquiring), before + 1)
        driver.unit.setSustain(0)
        _ = driver.render(frames: 512)
        XCTAssertEqual(silences.pointee.load(ordering: .acquiring), before + 1, "a pedal request alone is no silence")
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
        // What is heard: the output bus.
        audioManager.limiter.installTap(onBus: 0, bufferSize: 4096, format: nil, block: tap)
        try await Task.sleep(for: .seconds(0.8))
        XCTAssertGreaterThan(takePeak(), 0.01, "the piano is heard")

        playback.seek(to: 2.0)
        try await Task.sleep(for: .seconds(0.6))
        XCTAssertGreaterThan(takePeak(), 0.01, "and from the new position")

        playback.pause()
        try await Task.sleep(for: .seconds(0.3))
        _ = takePeak()
        try await Task.sleep(for: .seconds(0.5))
        audioManager.limiter.removeTap(onBus: 0)
        XCTAssertLessThan(takePeak(), 1e-4, "nothing rings on after pause")

        let load = audioManager.playLoad
        XCTAssertGreaterThan(load.buffers, 0)
        XCTAssertGreaterThan(load.audioSeconds, 1)
        XCTAssertGreaterThanOrEqual(load.peakVoices, 1)
        XCTAssertGreaterThan(load.bufferFrames, 0)
    }

    /// The audio modes set the piano's volume as they did the sampler's, and the original audio's
    /// so that, after the output bus's makeup gain, it plays at its own level.
    func testAudioModesSetThePianoVolume() {
        let audioManager = AudioManager()
        let makeup = Float(pow(10, Double(PeakLimiter.Settings.app.gainDB) / 20))
        audioManager.selectAudio(.original)
        XCTAssertEqual(audioManager.piano.volume, 0)
        XCTAssertEqual(audioManager.player.volume * makeup, 1, accuracy: 1e-6)
        audioManager.selectAudio(.mix)
        XCTAssertEqual(audioManager.piano.volume, 0.6, accuracy: 1e-6)
        XCTAssertEqual(audioManager.player.volume * makeup, 0.6, accuracy: 1e-6)
        audioManager.selectAudio(.midi)
        XCTAssertEqual(audioManager.piano.volume, 1)
        XCTAssertEqual(audioManager.player.volume, 0)
    }

    /// The graph: piano and original audio into the mixer at the piano engine's rate, the mixer
    /// into the output bus, the bus into the output node; and the roll's latency includes the bus's.
    func testTheOutputBusFollowsTheMixerAtTheEnginesRate() {
        let audioManager = AudioManager()
        let engine = audioManager.engine
        XCTAssertEqual(engine.outputConnectionPoints(for: audioManager.piano, outputBus: 0).first?.node, engine.mainMixerNode)
        XCTAssertEqual(engine.outputConnectionPoints(for: engine.mainMixerNode, outputBus: 0).map(\.node), [audioManager.limiter])
        XCTAssertEqual(engine.outputConnectionPoints(for: audioManager.limiter, outputBus: 0).first?.node, engine.outputNode)
        XCTAssertEqual(audioManager.piano.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate)
        XCTAssertEqual(engine.mainMixerNode.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate)
        XCTAssertEqual(audioManager.limiter.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate)
        XCTAssertEqual(audioManager.outputLatency, 0, "nothing to compensate before the engine starts")
    }
}

private extension Float {
    var double: Double { Double(self) }
}
