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

    /// Loud playing stays under the engine's safety limiter at the app's output level. The
    /// limiter (`soft_clip` in piano-emulator's soundboard.rs) is a per-sample tanh with 1 dB of
    /// headroom and no lookahead or release: whatever it holds back it distorts, and on dense
    /// loud playing that is heard as a rattle rather than as compression. The reference passage
    /// with every velocity +40 (up to 127) must peak under its -1 dBFS threshold, where it is
    /// bit-transparent. (Rush E, denser, still reaches it briefly: see `outputLevelDB`.)
    func testLoudPlayingStaysUnderTheLimiterAtTheAppsLevel() throws {
        guard let loud = try auditionPassages().first(where: { $0.name == "loud" })?.piece else {
            return XCTFail("no loud passage")
        }
        let (events, pedalDown) = sequencerEvents(loud)
        let driver = try UnitDriver()
        defer { driver.finish() }
        driver.unit.setSustain(pedalDown ? 1 : 0)
        let audio = driver.render(frames: frames(loud.duration + 1), bufferFrames: 512, events: events)
        let peak = zip(audio.left, audio.right).map { max(abs($0), abs($1)) }.max() ?? 0
        print(String(format: "[emulator] loud passage at the app's level (%+.1f dB): peak %.2f dBFS",
                     ModelledPianoUnit.outputLevelDB, 20 * log10(Double(peak))))
        XCTAssertGreaterThan(peak, 0.1, "the passage is played")
        XCTAssertLessThanOrEqual(peak, 0.891_251, "the limiter stays idle on loud playing at the app's level")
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

    /// Renders the audition passages through the render block (the app's playback path) and
    /// writes them as 32-bit float WAVs to `PT_AUDITION_DIR`, named `<passage>-<PT_AUDITION_TAG>`:
    /// at the app's output level and at 0 dB (`-trim0`), plus a second run at the app's level
    /// that must be identical to the first. Only with `TEST_RUNNER_PT_AUDITION_DIR` set.
    func testAuditionRenders() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let directory = environment["PT_AUDITION_DIR"] else {
            throw XCTSkip("set TEST_RUNNER_PT_AUDITION_DIR to write the audition renders")
        }
        let tag = environment["PT_AUDITION_TAG"] ?? "render"
        let outputDirectory = URL(fileURLWithPath: directory)
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        for (name, piece) in try auditionPassages() {
            let (events, pedalDown) = sequencerEvents(piece)
            let length = frames(piece.duration + 3)
            func render(level: Float?) throws -> (left: [Float], right: [Float]) {
                let driver = try UnitDriver()
                defer { driver.finish() }
                if let level { driver.unit.setOutputLevel(level) }
                driver.unit.setSustain(pedalDown ? 1 : 0)
                return driver.render(frames: length, bufferFrames: 512, events: events)
            }
            let app = try render(level: nil)
            let again = try render(level: nil)
            XCTAssertEqual(app.left, again.left, "\(name): two runs are identical")
            XCTAssertEqual(app.right, again.right, "\(name): two runs are identical")
            let peak = zip(app.left, app.right).map { max(abs($0), abs($1)) }.max() ?? 0
            XCTAssertLessThanOrEqual(peak, 1, "\(name): no sample past full scale")
            // -1 dBFS: below it the engine's safety limiter is bit-transparent.
            XCTAssertLessThanOrEqual(peak, 0.891_251, "\(name): the limiter stays idle at the app's level")
            XCTAssertTrue(app.left.allSatisfy(\.isFinite) && app.right.allSatisfy(\.isFinite))
            try writeWAV(outputDirectory.appendingPathComponent("\(name)-\(tag).wav"), left: app.left, right: app.right, sampleRate: rate)
            let zero = try render(level: 0)
            try writeWAV(outputDirectory.appendingPathComponent("\(name)-\(tag)-trim0.wav"), left: zero.left, right: zero.right, sampleRate: rate)
            print(String(format: "[audition] %@ %@: peak %.2f dBFS at the app's level", name, tag, 20 * log10(Double(peak))))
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
    /// through the render block as the sequencer plays it, written to `PT_AUDITION_DIR` as
    /// `<PT_AUDITION_TAG>-L<level>.wav` for each level of `PT_DIAG_LEVELS` (dB, or `app` for
    /// `outputLevelDB`; default 0,9,13,15; 512-frame buffers), `<tag>-timing-<frames>.csv` (per buffer: first frame, render time over
    /// the buffer's duration, voices) at the app's level for each size of `PT_DIAG_BUFFERS`
    /// (default 256,512,1024), and with `PT_SAMPLER_SF2` also `<tag>-sampler.wav`.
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

        // "app" is the app's own level (`outputLevelDB`, not set by the test).
        for name in list("PT_DIAG_LEVELS", "0,9,13,15") {
            let level = name == "app" ? nil : Float(name)
            guard name == "app" || level != nil else { continue }
            let driver = try UnitDriver()
            defer { driver.finish() }
            if let level { driver.unit.setOutputLevel(level) }
            driver.unit.setSustain(pedalDown ? 1 : 0)
            _ = driver.unit.takeLoad()
            let audio = driver.render(frames: length, bufferFrames: 512, events: events)
            let peak = zip(audio.left, audio.right).map { max(abs($0), abs($1)) }.max() ?? 0
            let load = driver.unit.takeLoad()
            let label = level.map { String(format: "%g", $0) } ?? "app"
            print(String(format: "[diag] %@ level %@: peak %.3f dBFS, peak voices %d", tag, label, 20 * log10(Double(peak)), load.peakVoices))
            try writeWAV(outputDirectory.appendingPathComponent("\(tag)-L\(label).wav"), left: audio.left, right: audio.right, sampleRate: rate)
        }

        for bufferFrames in list("PT_DIAG_BUFFERS", "256,512,1024").compactMap(Int.init) {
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
