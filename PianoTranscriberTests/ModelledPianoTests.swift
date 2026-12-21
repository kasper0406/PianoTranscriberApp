//
//  ModelledPianoTests.swift
//  PianoTranscriberTests
//
//  The modelled piano (piano_emulator/PianoEmulator.xcframework) as a live audio unit: its render
//  block driven directly, and the whole path through `AudioManager`.
//

import Accelerate
import AVFoundation
import Synchronization
import XCTest
@testable import PianoTranscriber

/// A fixture or an instrument a test needs could not be made: the test fails rather than skips.
private struct RequiredResourceMissing: Error, CustomStringConvertible {
    let description: String
}

/// Keeps a test of live playback to a condition it depends on: the app in the foreground. In the
/// background iOS refuses to start the app's audio (`cannotStartPlaying`, "Session activation
/// failed") and stops audio already playing, and the test's own checks then fail for no reason
/// they can name (someone used the phone, or it locked).
@MainActor
private final class ForegroundWatch {
    private var token: (any NSObjectProtocol)?
    private var leftForeground = false

    /// A Mac running the iPad app plays on with its window behind others.
    private static let applies = !ProcessInfo.processInfo.isiOSAppOnMac

    /// Waits up to 10 s for the app to be in the foreground; throws if it is not by then.
    init() async throws {
        guard Self.applies else { return }
        let deadline = ContinuousClock.now + .seconds(10)
        while UIApplication.shared.applicationState == .background {
            guard ContinuousClock.now < deadline else {
                throw RequiredResourceMissing(description: "The app is in the background, where iOS lets it play nothing: unlock the device and keep the app in front")
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        token = NotificationCenter.default.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.leftForeground = true }
        }
    }

    /// Ends the test if the app was in the background since: before reading what playback left,
    /// which may be next to nothing then.
    func check() throws {
        if leftForeground { throw RequiredResourceMissing(description: "The app went to the background during the test") }
    }

    /// Fails the test if the app was in the background since. Call it in a `defer`, so that it is
    /// said as well when playback threw.
    func finish(file: StaticString = #filePath, line: UInt = #line) {
        token.map(NotificationCenter.default.removeObserver)
        token = nil
        XCTAssertFalse(leftForeground, "The app went to the background during the test, where iOS stops its audio: other failures of this test follow from that. Keep the app in front and run it again",
                       file: file, line: line)
    }
}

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

    init(voicing: PianoVoicing = .app) throws {
        (node, unit) = ModelledPianoUnit.makeInstrument()
        unit.prepareEngine(voicing: voicing)
        guard unit.waitForEngine() else { throw RequiredResourceMissing(description: "the piano could not be built") }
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
    /// `beforeBuffer` runs ahead of each buffer's render with the buffer's first frame, `duringPull`
    /// while the bus pulls the buffer's input. With `hostTime`, each buffer's time stamp carries
    /// the host time of its first frame.
    func render(_ left: [Float], _ right: [Float], bufferFrames: Int = 512,
                hostTime: ((Int) -> UInt64)? = nil,
                beforeBuffer: (Int) -> Void = { _ in }, duringPull: @escaping (Int) -> Void = { _ in }) -> (left: [Float], right: [Float]) {
        let format = AVAudioFormat(standardFormatWithSampleRate: ModelledPianoUnit.sampleRate, channels: 2)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(bufferFrames))!
        var outLeft: [Float] = [], outRight: [Float] = []
        var offset = 0
        while offset < left.count {
            let count = min(bufferFrames, left.count - offset)
            let start = offset
            let pull: AURenderPullInputBlock = { _, _, frames, _, list in
                duringPull(start)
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
            if let hostTime {
                timestamp.mHostTime = hostTime(frame)
                timestamp.mFlags.insert(.hostTimeValid)
            }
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

    /// Pause and Play again before the piano has rendered: the pedal Play restores does not
    /// replace the silencing pause asked for.
    func testAPedalRequestKeepsAPendingAllOff() throws {
        let driver = try UnitDriver()
        defer { driver.finish() }
        let ringing = driver.render(frames: frames(0.5), events: [UnitDriver.noteOn(0.05, 48), UnitDriver.noteOn(0.05, 64)])
        XCTAssertGreaterThan(rms(ringing.left[frames(0.4)...]), 0.002)
        driver.unit.allOff()
        driver.unit.setSustain(1)
        let after = driver.render(frames: frames(0.3))
        XCTAssertLessThan(rms(after.left[frames(0.05)...]), 1e-5, "the old notes stop, although the pedal is down")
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
            throw RequiredResourceMissing(description: "Fixtures/reference_events.json is not in the test bundle")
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

    /// What the app hears from `audio` (the piano's output, or the mix): it through the output
    /// bus's limiter (`PeakLimiter.Settings.app`) in buffers of `bufferFrames`, flushed, with the
    /// bus's latency taken off so that frame i of the result is frame i of `audio`; and the
    /// limiter's gain on each frame.
    private func throughBus(_ audio: (left: [Float], right: [Float]), settings: PeakLimiter.Settings = .app,
                            bufferFrames: Int = 512) -> (left: [Float], right: [Float], gains: [Float]) {
        throughBus(audio, settings: settings, partition: { _ in bufferFrames })
    }

    /// `throughBus` with the n-th buffer `partition(n)` frames long.
    private func throughBus(_ audio: (left: [Float], right: [Float]), settings: PeakLimiter.Settings = .app,
                            partition: (Int) -> Int) -> (left: [Float], right: [Float], gains: [Float]) {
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
                    var buffer = 0
                    while start < count {
                        let n = min(max(partition(buffer), 1), count - start)
                        buffer += 1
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

    /// The piano's output for `piece` as the sequencer plays it: the engine at its calibrated 0 dB
    /// (or `level`), times the gain of `voicing` (the app's; `.app.atEngineLevel`: the engine's own output).
    private func renderEngine(_ piece: Piece, tail: Double = 1, level: Float? = nil,
                              voicing: PianoVoicing = .app) throws -> (left: [Float], right: [Float]) {
        let (events, pedalDown) = sequencerEvents(piece)
        let driver = try UnitDriver(voicing: voicing)
        defer { driver.finish() }
        if let level { driver.unit.setOutputLevel(level) }
        driver.unit.setSustain(pedalDown ? 1 : 0)
        return driver.render(frames: frames(piece.duration + tail), bufferFrames: 512, events: events)
    }

    private func passage(_ name: String) throws -> Piece {
        guard let piece = try auditionPassages().first(where: { $0.name == name })?.piece else {
            throw RequiredResourceMissing(description: "no \(name) passage")
        }
        return piece
    }

    // MARK: - Measuring independently of the limiter

    private func dB(_ x: Double) -> Double { 20 * log10(max(x, 1e-30)) }

    /// The true (reconstructed) peak of `samples` at 48 kHz, measured independently of the
    /// limiter's detector: a Kaiser-windowed sinc (beta 10) 128 samples to each side, flat to
    /// about 23 kHz, evaluated at 32 points in every sample interval near a loud sample (within
    /// 12 dB of the loudest), in Double. The first and last 128 samples are not evaluated: an
    /// excerpt cut out of a signal starts and ends abruptly, which a reconstruction would ring at.
    private func truePeak(_ samples: [Float]) -> Double {
        let half = 128, points = 32, beta = 10.0
        func besselI0(_ x: Double) -> Double {
            var sum = 1.0, term = 1.0, k = 1.0
            while term > 1e-17 * sum { term *= (x / (2 * k)) * (x / (2 * k)); sum += term; k += 1 }
            return sum
        }
        // kernels[p][j]: weight of x[n - half + 1 + j] for the point n + (p + 0.5) / points.
        let kernels: [[Double]] = (0..<points).map { p in
            let offset = (Double(p) + 0.5) / Double(points)
            return (0..<(2 * half)).map { j in
                let t = offset - Double(j - half + 1)
                let r = t / (Double(half) + 0.5)
                return (sin(.pi * t) / (.pi * t)) * besselI0(beta * max(0, 1 - r * r).squareRoot()) / besselI0(beta)
            }
        }
        let x = [Double](repeating: 0, count: half) + samples.map(Double.init) + [Double](repeating: 0, count: half)
        var best = samples.dropFirst(half).dropLast(half).map { abs(Double($0)) }.max() ?? 0
        // An interval is skipped only where no point in it can beat the best so far: no point
        // exceeds the window's largest sample times the kernels' largest sum of magnitudes.
        let reach = kernels.map { $0.reduce(0) { $0 + abs($1) } }.max() ?? 1
        x.withUnsafeBufferPointer { xs in
            for n in (2 * half)..<max(samples.count, 2 * half) {
                var largest = 0.0
                vDSP_maxmgvD(xs.baseAddress! + n - half + 1, 1, &largest, vDSP_Length(2 * half))
                if largest * reach <= best { continue }
                for kernel in kernels {
                    var value = 0.0
                    kernel.withUnsafeBufferPointer { k in
                        vDSP_dotprD(xs.baseAddress! + n - half + 1, 1, k.baseAddress!, 1, &value, vDSP_Length(2 * half))
                    }
                    best = max(best, abs(value))
                }
            }
        }
        return best
    }

    private func truePeak(_ audio: (left: [Float], right: [Float])) -> Double {
        max(truePeak(audio.left), truePeak(audio.right))
    }

    /// Integrated loudness (ITU-R BS.1770-4) of stereo audio at 48 kHz, in LUFS: K-weighting,
    /// 400 ms blocks every 100 ms, absolute gate at -70 LUFS, relative gate 10 LU under.
    private func loudness(_ audio: (left: [Float], right: [Float])) -> Double {
        func kWeighted(_ x: [Float]) -> [Double] {
            // The standard's coefficients at 48 kHz: the head's high shelf, then the RLB high-pass.
            let stages: [(b: [Double], a: [Double])] = [
                ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585]),
                ([1, -2, 1], [1, -1.99004745483398, 0.99007225036621]),
            ]
            var y = x.map(Double.init)
            for (b, a) in stages {
                var x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0
                for i in y.indices {
                    let x0 = y[i]
                    let y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
                    x2 = x1; x1 = x0; y2 = y1; y1 = y0
                    y[i] = y0
                }
            }
            return y
        }
        let left = kWeighted(audio.left), right = kWeighted(audio.right)
        let block = Int(0.4 * rate), hop = Int(0.1 * rate)
        var powers: [Double] = []
        var start = 0
        while start + block <= left.count {
            var sum = 0.0
            for i in start..<(start + block) { sum += left[i] * left[i] + right[i] * right[i] }
            powers.append(sum / Double(block))
            start += hop
        }
        func level(_ power: Double) -> Double { -0.691 + 10 * log10(max(power, 1e-30)) }
        let absolute = powers.filter { level($0) > -70 }
        guard !absolute.isEmpty else { return -.infinity }
        let relative = level(absolute.reduce(0, +) / Double(absolute.count)) - 10
        let gated = absolute.filter { level($0) > relative }
        return level(gated.reduce(0, +) / Double(gated.count))
    }

    /// The output's ceiling, -1 dBTP, as the tests require it: pinned here, not read from the
    /// limiter's settings, so that changing them fails the tests rather than moving their target.
    private let ceiling = -1.0

    func testTheAppsCeilingIsMinusOneDBTP() {
        XCTAssertEqual(PeakLimiter.Settings.app.ceilingDB, Float(ceiling))
    }

    // MARK: - The piano's level

    /// The engine plays at its calibrated level, where its safety clipper (`soft_clip` in
    /// piano-emulator's soundboard.rs: a per-sample tanh from -1 dBFS, which distorts whatever it
    /// holds back) is idle: the reference passage with every velocity +40 (up to 127) peaks well
    /// under its threshold. The loudness is made up after the engine instead.
    func testTheEngineStaysUnderItsClipperAtTheAppsSettings() throws {
        let audio = try renderEngine(try passage("loud"), voicing: PianoVoicing.app.atEngineLevel)
        let peak = peak(audio)
        print(String(format: "[emulator] loud passage from the engine at the app's settings: peak %.2f dBFS", 20 * log10(Double(peak))))
        XCTAssertGreaterThan(peak, 0.05, "the passage is played")
        XCTAssertLessThanOrEqual(peak, 0.891_251, "the engine's clipper stays idle on loud playing")
    }

    /// Dense fortissimo, denser than any transcription so far (the loud passage with every note at
    /// velocity 127 and doubled an octave down), still leaves the engine linear at 0 dB: its output
    /// is the output at -12 dB scaled up by 12 dB, to rounding, so its clipper never acted.
    func testTheEngineIsLinearAtItsCalibratedLevelOnDenseFortissimo() throws {
        var stress = try passage("loud")
        stress.notes = stress.notes.flatMap { note in
            [TranscribedNote(onset: note.onset, offset: note.offset, key: note.key, velocity: 127),
             TranscribedNote(onset: note.onset, offset: note.offset, key: max(note.key - 12, 21), velocity: 127)]
        }
        let full = try renderEngine(stress, voicing: PianoVoicing.app.atEngineLevel)
        let quiet = try renderEngine(stress, level: -12, voicing: PianoVoicing.app.atEngineLevel)
        let scale = Float(pow(10, 12.0 / 20))
        let peak = peak(full)
        var deviation: Float = 0
        for i in full.left.indices {
            deviation = max(deviation, abs(full.left[i] - quiet.left[i] * scale), abs(full.right[i] - quiet.right[i] * scale))
        }
        print(String(format: "[emulator] dense fortissimo at 0 dB: peak %.2f dBFS; largest difference from the -12 dB render scaled up %.2f dB under the peak",
                     dB(Double(peak)), dB(Double(peak)) - dB(Double(deviation))))
        XCTAssertGreaterThan(peak, 0.2, "the passage is loud")
        XCTAssertLessThanOrEqual(peak, 0.891_251, "under the clipper's threshold")
        XCTAssertLessThan(deviation, peak * 1e-4, "0 dB is the -12 dB render scaled up: the clipper never acted")
    }

    /// The voicing's gain is applied after the engine, as a plain multiply: the piano unit's output
    /// is the engine's own output times the gain, sample for sample.
    func testThePianoIsTheEngineTimesItsVoicingGain() throws {
        let piece = try passage("reference")
        let engine = try renderEngine(piece, voicing: PianoVoicing.app.atEngineLevel)
        let piano = try renderEngine(piece)
        let gain = Float(pow(10, Double(PianoVoicing.app.gainDB) / 20))
        XCTAssertGreaterThan(peak(engine), 0.01, "the passage is played")
        XCTAssertEqual(piano.left, engine.left.map { $0 * gain })
        XCTAssertEqual(piano.right, engine.right.map { $0 * gain })
        let driver = try UnitDriver()
        defer { driver.finish() }
        XCTAssertEqual(driver.unit.gainDB ?? 0, PianoVoicing.app.gainDB, accuracy: 1e-4, "the preset loaded, so its gain applies")
    }

    /// What the app plays, pinned by measurement rather than by the gain constant: the reference
    /// passage through the piano and the output bus at the loudness the sampler had (-25.4 LUFS
    /// measured when the gain was chosen, 0.6 LU under the sampler on the eight pieces), and the
    /// loud passage likewise; a quieter preset, a changed engine or a lost gain fails here.
    func testTheReferencePassagesPlayAtTheAppsLoudness() throws {
        for (name, expected) in [("reference", -25.4), ("loud", -15.9)] {
            let bus = throughBus(try renderEngine(try passage(name)))
            let measured = loudness((bus.left, bus.right))
            print(String(format: "[bus] %@ passage: %.2f LUFS out of the bus", name, measured))
            XCTAssertEqual(measured, expected, accuracy: 0.5, "\(name) passage")
        }
    }

    /// A missing or refused preset leaves the engine's built-in instrument, which plays at its own
    /// measured gain: at the app's loudness, not 15 dB off or silent.
    func testWithoutItsPresetThePianoPlaysTheBuiltInInstrumentAtTheAppsLoudness() throws {
        let piece = try passage("reference")
        let app = loudness(try renderEngine(piece))
        for (label, preset) in [("refused", "this is not [a preset"), ("missing", nil) as (String, String?)] {
            let voicing = PianoVoicing(preset: preset, gainDB: PianoVoicing.app.gainDB, builtInGainDB: PianoVoicing.app.builtInGainDB)
            let driver = try UnitDriver(voicing: voicing)
            XCTAssertEqual(driver.unit.gainDB ?? 0, PianoVoicing.app.builtInGainDB, accuracy: 1e-4, "\(label): the built-in instrument's gain")
            driver.finish()
            let audio = try renderEngine(piece, voicing: voicing)
            let measured = loudness(audio)
            print(String(format: "[emulator] reference passage, preset %@: %.2f LUFS (with the preset %.2f), peak %.2f dBFS",
                         label, measured, app, dB(Double(peak(audio)))))
            XCTAssertEqual(measured, app, accuracy: 1.0, "\(label): the built-in instrument plays at the app's loudness")
            XCTAssertLessThan(peak(audio), 1, "\(label): and under full scale on its own")
        }
    }

    // MARK: - The output bus's limiter

    /// The loud passage through the output bus: the piano's gain takes it past full scale, and the
    /// limiter holds its true peak, reconstructed independently, under the ceiling, still loud.
    func testTheOutputBusHoldsLoudPlayingUnderItsCeiling() throws {
        let piano = try renderEngine(try passage("loud"))
        let bus = throughBus(piano)
        let ceiling = Float(pow(10, self.ceiling / 20))
        let raised = peak(piano)
        let out = peak((bus.left, bus.right))
        let reconstructed = truePeak((bus.left, bus.right))
        let reduction = -20 * log10(Double(bus.gains.min() ?? 1))
        print(String(format: "[bus] loud passage: %.2f dBFS from the piano, %.3f dBFS (%.3f dBTP) out, at most %.2f dB of limiting, more than 0.1 dB on %.1f %% of frames",
                     dB(Double(raised)), dB(Double(out)), dB(reconstructed), reduction,
                     100 * Double(bus.gains.filter { $0 < 0.988_553 }.count) / Double(bus.gains.count)))
        XCTAssertGreaterThan(raised, 1, "the piano's gain alone takes the passage past full scale")
        XCTAssertLessThanOrEqual(out, ceiling, "nothing passes the ceiling")
        XCTAssertLessThanOrEqual(dB(reconstructed), self.ceiling + 0.01, "between samples either")
        XCTAssertGreaterThan(out, ceiling * 0.95, "the loudest peak is brought to the ceiling, not below it")
        XCTAssertTrue(bus.left.allSatisfy(\.isFinite) && bus.right.allSatisfy(\.isFinite))
        // How much limiting this takes, pinned (measured 1.72 dB at most, 11.1 % of frames by more
        // than 0.1 dB): a louder voicing or a harder limiter shows here before it is heard.
        let limited = Double(bus.gains.filter { $0 < 0.988_553 }.count) / Double(bus.gains.count)
        XCTAssertEqual(reduction, 1.72, accuracy: 0.5, "the deepest limiting")
        XCTAssertEqual(limited, 0.111, accuracy: 0.03, "the share of the passage limited")
    }

    /// Where nothing nears the ceiling the bus does nothing: every frame of the reference passage
    /// comes out as the piano played it, bit for bit, `latency` later.
    func testAQuietPassageThroughTheBusIsUnchanged() throws {
        let piano = try renderEngine(try passage("reference"))
        let bus = throughBus(piano)
        print(String(format: "[bus] reference passage: %.2f dBFS from the piano, %.2f dBFS out",
                     dB(Double(peak(piano))), dB(Double(peak((bus.left, bus.right))))))
        XCTAssertGreaterThan(peak(piano), 0.1, "the passage is played")
        XCTAssertEqual(bus.gains.min(), 1, "the limiter never acts")
        XCTAssertEqual(bus.left, piano.left)
        XCTAssertEqual(bus.right, piano.right)
    }

    /// The limiter is a function of its input alone: the same input in buffers of other sizes,
    /// regular or not (1 frame, either side of its 512-frame chunk, a mix), or a second time,
    /// gives the same output, sample for sample.
    func testTheLimiterIsDeterministic() throws {
        let piano = try renderEngine(try passage("loud"), tail: 0.5)
        let a = throughBus(piano, bufferFrames: 512)
        let b = throughBus(piano, bufferFrames: 441)
        let c = throughBus(piano, bufferFrames: 100)
        let again = throughBus(piano, bufferFrames: 512)
        XCTAssertLessThan(a.gains.min() ?? 1, 0.9, "the limiter acts on this passage")
        XCTAssertEqual(a.left, b.left)
        XCTAssertEqual(a.right, b.right)
        XCTAssertEqual(a.left, c.left)
        XCTAssertEqual(a.right, c.right)
        XCTAssertEqual(a.left, again.left)
        XCTAssertEqual(a.right, again.right)

        // Around the loudest moment, 0.4 s, in irregular partitions.
        let loudest = a.gains.indices.min { a.gains[$0] < a.gains[$1] }!
        let range = max(loudest - frames(0.3), 0)..<min(loudest + frames(0.1), piano.left.count)
        let excerpt = (Array(piano.left[range]), Array(piano.right[range]))
        let reference = throughBus(excerpt, bufferFrames: 512)
        XCTAssertLessThan(reference.gains.min() ?? 1, 0.9, "the excerpt is limited")
        let sizes = [1, 511, 512, 513, 2, 1023, 1024, 1025, 7]
        for (label, partition) in [("1", { (_: Int) in 1 }), ("511", { _ in 511 }), ("513", { _ in 513 }),
                                   ("1/511/512/513/...", { sizes[$0 % sizes.count] })] as [(String, (Int) -> Int)] {
            let out = throughBus(excerpt, partition: partition)
            XCTAssertEqual(out.left, reference.left, "buffers of \(label)")
            XCTAssertEqual(out.right, reference.right, "buffers of \(label)")
        }
    }

    /// The gain comes down ahead of a peak, not at it, and for the peaks between samples too: a
    /// 6 kHz tone after silence, 15 dB over full scale and phased so that its samples reach only
    /// 0.924 of its amplitude (-0.69 dB) and its peaks fall between them, is limited from its
    /// first sample to where its true peak, not its samples, meets the ceiling. (A limiter that
    /// looked at samples alone would let the tone's peaks 0.69 dB over.)
    func testTheLimiterLooksAheadAndCatchesInterSamplePeaks() {
        let count = frames(0.5)
        let onset = frames(0.1)
        let amplitude = pow(10, 15.0 / 20)
        let tone = (0..<count).map { $0 < onset ? Float(0) : Float(amplitude * sin(Double.pi / 4 * Double($0) + .pi / 8)) }
        let bus = throughBus((tone, tone))
        let ceiling = pow(10, self.ceiling / 20)
        let steady = Double(bus.gains[onset + frames(0.1)])
        let expectedPeak = steady * amplitude
        let steadyOut = Array(bus.left[(onset + frames(0.1))..<(onset + frames(0.15))])
        print(String(format: "[bus] 6 kHz tone: gain %.4f, true peak out %.3f dBTP (reconstructed %.3f), sample peak %.3f dBFS", steady,
                     dB(expectedPeak), dB(truePeak(steadyOut)), dB(Double(peak((bus.left, bus.right))))))
        XCTAssertLessThanOrEqual(dB(expectedPeak), self.ceiling + 0.05, "the true peak stays at the ceiling")
        XCTAssertGreaterThan(dB(expectedPeak), self.ceiling - 0.1, "and is not held lower than it needs")
        XCTAssertLessThanOrEqual(dB(truePeak(steadyOut)), self.ceiling + 0.01, "reconstructed independently too")
        XCTAssertLessThanOrEqual(Double(bus.gains[onset]), steady * 1.0001, "limited from the first sample")
        XCTAssertEqual(bus.gains[..<(onset - frames(0.004))].min(), 1, "no earlier than the lookahead")
        XCTAssertLessThanOrEqual(Double(peak((bus.left, bus.right))), ceiling * 0.93, "the samples sit 0.69 dB under the ceiling")
    }

    /// The ceiling's contract, measured on the output by an independent reconstruction: for input
    /// band-limited to 20 kHz, the true peak stays at the ceiling (within 0.01 dB). The cases are
    /// the detector's hardest: two equal tones whose maxima coincide halfway between samples (16
    /// and 20 kHz, the review's case; 18 and 20 kHz, the worst under 20 kHz), steady and as a 3 ms
    /// burst after silence (the gain still settling), and a 12 kHz tone at phase π/4, all well over
    /// the ceiling. Above 20 kHz the contract promises nothing: two cases there are measured and
    /// printed, one (equal tones at 18 and 22 kHz) pinned under full scale as it stands, the other
    /// (22 kHz with 0.14 of 18 kHz, the re-review's case) shown to go over it.
    func testTheTruePeakStaysUnderTheCeilingOnTonesBetweenSamples() {
        let count = frames(0.3)
        let centre = Double(frames(0.2)) + 0.5
        func tones(_ a: Double, _ b: Double, amplitude: Double, burst: Bool) -> [Float] {
            (0..<count).map { i in
                let t = (Double(i) - centre) / rate
                let envelope = burst ? exp(-pow((Double(i) - centre) / 60, 2)) : 1
                return Float(amplitude * envelope * (cos(2 * .pi * a * t) + cos(2 * .pi * b * t)))
            }
        }
        let window = frames(0.15)..<frames(0.25)
        var cases: [(String, [Float], Double)] = [
            ("16 + 20 kHz, steady", tones(16_000, 20_000, amplitude: 1, burst: false), ceiling + 0.01),
            ("16 + 20 kHz, burst", tones(16_000, 20_000, amplitude: 1, burst: true), ceiling + 0.01),
            ("18 + 20 kHz, burst", tones(18_000, 20_000, amplitude: 1, burst: true), ceiling + 0.01),
            ("18 + 22 kHz, burst (outside the contract)", tones(18_000, 22_000, amplitude: 1, burst: true), 0),
        ]
        cases.append(("12 kHz at π/4", (0..<count).map { Float(2 * sin(2 * .pi * 12_000 * Double($0) / rate + .pi / 4)) }, ceiling + 0.01))
        // Outside the contract, and over full scale: printed, not asserted.
        let nearNyquist = (0..<count).map { i -> Float in
            let t = (Double(i) - centre) / rate
            return Float(4 * (cos(2 * .pi * 22_000 * t) + 0.14 * cos(2 * .pi * 18_000 * t)))
        }
        cases.append(("22 + 0.14 × 18 kHz, steady (outside the contract)", nearNyquist, .infinity))
        for (label, signal, limit) in cases {
            let bus = throughBus((signal, signal))
            let input = truePeak(Array(signal[window]))
            let output = truePeak(Array(bus.left[window]))
            print(String(format: "[bus] %@: %.2f dBTP in, %.3f dBTP out (sample peak %.3f dBFS)", label, dB(input), dB(output),
                         dB(Double(bus.left[window].map(abs).max() ?? 0))))
            XCTAssertGreaterThan(dB(input), 4, "\(label): the input is far over the ceiling")
            XCTAssertLessThanOrEqual(dB(output), limit, label)
        }
    }

    /// One gain for both channels: a loud transient on the right alone lowers the quiet left with
    /// it, by the same gain on the same frames, so the stereo image does not move.
    func testTheLimiterIsStereoLinked() {
        let count = frames(0.5)
        let onset = frames(0.2)
        let left = (0..<count).map { Float(0.03 * sin(2 * .pi * 440 * Double($0) / rate)) }
        let right = (0..<count).map { i -> Float in
            i < onset ? 0 : Float(3 * exp(-Double(i - onset) / 2400) * sin(2 * .pi * 220 * Double(i - onset) / rate))
        }
        let bus = throughBus((left, right))
        let limited = bus.gains.indices.filter { bus.gains[$0] < 0.999 && abs(left[$0]) > 0.005 }
        XCTAssertGreaterThan(limited.count, 1000, "the transient lowers the gain")
        for i in limited {
            XCTAssertEqual(bus.left[i], left[i] * bus.gains[i], "frame \(i): the quiet left takes the right's gain")
        }
        XCTAssertLessThanOrEqual(dB(truePeak(bus.right)), ceiling + 0.01)
        XCTAssertEqual(bus.left[..<(onset - frames(0.004))], left[..<(onset - frames(0.004))], "untouched before the lookahead")
    }

    /// After one loud peak and seconds of quiet: the gain stays down for `hold` (20 ms), recovers
    /// with its 300 ms time constant, and comes back to exactly 1, so the quiet signal is again
    /// passed through bit for bit (in Float the recovery stalled at 0.99957, -0.0037 dB).
    func testAfterAPeakTheGainHoldsRecoversAndReturnsToExactlyUnity() {
        let count = frames(6)
        let peakFrame = frames(0.1)
        var signal = (0..<count).map { Float(0.01 * sin(2 * .pi * 440 * Double($0) / rate)) }
        signal[peakFrame] = 4
        let bus = throughBus((signal, signal))
        let lowest = bus.gains.min()!
        let lowestFrame = bus.gains.firstIndex(of: lowest)!
        let settings = PeakLimiter.Settings.app
        XCTAssertEqual(Double(lowest), pow(10, (ceiling - 0.04) / 20) / 4, accuracy: 0.01, "the peak is brought to the ceiling")
        XCTAssertLessThanOrEqual(lowestFrame, peakFrame, "the gain is down when the peak is played")
        let held = bus.gains[peakFrame..<(peakFrame + frames(settings.hold) - 20)]
        XCTAssertEqual(held.max(), lowest, "it holds for 20 ms after the peak")
        // A time constant after the hold, the reduction in dB has fallen to about 1/e of its value
        // (the two averages smooth the start of the recovery by 3 ms).
        let afterRelease = bus.gains[peakFrame + frames(settings.hold + settings.release)]
        let fraction = Foundation.log(Double(afterRelease)) / Foundation.log(Double(lowest))
        XCTAssertEqual(fraction, exp(-1.0) * 1.0, accuracy: 0.2, "recovers with its time constant")
        let firstUnity = (bus.gains.lastIndex { $0 != 1 } ?? 0) + 1
        print(String(format: "[bus] impulse: gain %.4f, back to exactly 1 after %.2f s", lowest, Double(firstUnity - peakFrame) / rate))
        XCTAssertLessThan(firstUnity, peakFrame + frames(5), "back to exactly 1 within 5 s")
        XCTAssertEqual(Array(bus.left[firstUnity...]), Array(signal[firstUnity...]), "and the quiet signal passes bit for bit again")
    }

    /// A NaN or an infinity in the input is silence to the limiter: it never reaches the output
    /// and leaves nothing behind in its state (the gain, the delay line).
    func testNonFiniteInputNeverReachesTheOutput() {
        var signal = (0..<frames(7)).map { Float(0.01 * sin(2 * .pi * 440 * Double($0) / rate)) }
        signal[1000] = .nan
        signal[2000] = .infinity
        signal[3000] = -.infinity
        signal[4000] = .greatestFiniteMagnitude
        let bus = throughBus((signal, signal))
        XCTAssertTrue(bus.left.allSatisfy(\.isFinite) && bus.right.allSatisfy(\.isFinite), "no NaN or infinity out")
        XCTAssertEqual(bus.left[1000], 0)
        XCTAssertEqual(bus.left[2000], 0)
        XCTAssertEqual(Array(bus.left[..<1000]), Array(signal[..<1000]), "nothing before it is touched but the lookahead's")
        let firstUnity = (bus.gains.lastIndex { $0 != 1 } ?? 0) + 1
        print(String(format: "[bus] after a sample of %g: back to exactly unity after %.2f s", Double(Float.greatestFiniteMagnitude),
                     Double(firstUnity - 4000) / rate))
        XCTAssertLessThan(firstUnity, 4000 + frames(6.5), "even the gain for a huge finite sample (held to 1e6) recovers")
        XCTAssertEqual(Array(bus.left[max(firstUnity, 4001)...]), Array(signal[max(firstUnity, 4001)...]), "afterwards the signal passes bit for bit")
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

    /// The engine's output times the app's voicing gain: what the piano unit plays
    /// (`testThePianoIsTheEngineTimesItsVoicingGain`).
    private func withVoicingGain(_ engine: (left: [Float], right: [Float])) -> (left: [Float], right: [Float]) {
        let gain = Float(pow(10, Double(PianoVoicing.app.gainDB) / 20))
        return (engine.left.map { $0 * gain }, engine.right.map { $0 * gain })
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
        let ceiling = Float(pow(10, self.ceiling / 20))
        for (name, piece) in try auditionPassages() {
            let engine = try renderEngine(piece, tail: 3, voicing: PianoVoicing.app.atEngineLevel)
            let again = try renderEngine(piece, tail: 3, voicing: PianoVoicing.app.atEngineLevel)
            XCTAssertEqual(engine.left, again.left, "\(name): two runs are identical")
            XCTAssertEqual(engine.right, again.right, "\(name): two runs are identical")
            // -1 dBFS: below it the engine's clipper is bit-transparent.
            XCTAssertLessThanOrEqual(peak(engine), 0.891_251, "\(name): the engine's clipper stays idle")
            let bus = throughBus(withVoicingGain(engine))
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
    /// its calibrated 0 dB with no gain after it; `<tag>-bus.wav`, that times the voicing's gain
    /// through the output bus with its latency taken off (frame i is the engine's frame i), with the limiter's gain on each frame as raw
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

        let engine = try renderEngine(piece, tail: 3, voicing: PianoVoicing.app.atEngineLevel)
        print(String(format: "[diag] %@ engine at the app's settings: peak %.3f dBFS", tag, 20 * log10(Double(peak(engine)))))
        try writeWAV(outputDirectory.appendingPathComponent("\(tag)-L0.wav"), left: engine.left, right: engine.right, sampleRate: rate)
        let piano = withVoicingGain(engine)
        let start = ContinuousClock.now
        let bus = throughBus(piano)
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
            let audio = try renderEngine(piece, tail: 3, level: level, voicing: PianoVoicing.app.atEngineLevel)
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

    /// The unit plays what `PeakLimiter` does with `.app`, `latency` later, and says so; an
    /// impulse comes out exactly the reported latency later, unchanged.
    func testTheBusUnitIsTheLimiterWithItsLatency() throws {
        let bus = try BusDriver()
        defer { bus.finish() }
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        XCTAssertEqual(latency, 148, "the latency the roll compensates")
        XCTAssertEqual(bus.unit.latency, Double(latency) / rate, accuracy: 1e-12)
        // A tone that rises past the ceiling.
        let count = frames(1)
        let tone = (0..<count).map { Float(3 * Double($0) / Double(count) * sin(2 * .pi * 440 * Double($0) / rate)) }
        let out = bus.render(tone, tone, bufferFrames: 441)
        let expected = throughBus((tone, tone))
        XCTAssertEqual(Array(out.left[latency...]), Array(expected.left[..<(count - latency)]))
        XCTAssertEqual(Array(out.right[latency...]), Array(expected.right[..<(count - latency)]))
        let statistics = bus.unit.takeStatistics()
        XCTAssertEqual(statistics.frames, count)
        XCTAssertGreaterThan(statistics.maximumReductionDB, 3)
        XCTAssertGreaterThan(statistics.limitedFrames, 0)
        XCTAssertGreaterThan(statistics.renderSeconds, 0, "the render time is measured")
        XCTAssertEqual(statistics.buffers, (count + 440) / 441)
        XCTAssertEqual(bus.unit.takeStatistics().frames, 0, "taking the statistics starts a new measurement")

        // The measured delay of an impulse is the reported latency.
        let impulseBus = try BusDriver()
        defer { impulseBus.finish() }
        var impulse = [Float](repeating: 0, count: 2048)
        impulse[300] = 0.5
        let delayed = impulseBus.render(impulse, impulse, bufferFrames: 256).left
        XCTAssertEqual(delayed.firstIndex { $0 != 0 }, 300 + latency)
        XCTAssertEqual(delayed[300 + latency], 0.5)
        XCTAssertEqual(delayed.filter { $0 != 0 }.count, 1)
    }

    private func steps(_ samples: ArraySlice<Float>) -> Float {
        zip(samples.dropFirst(), samples).map { abs($0 - $1) }.max() ?? 0
    }

    /// A cut (a seek, a pause or a change of what is heard, during loud playing): the bus fades out
    /// over its 148 frames exactly what it had committed, limited as it would have been, plays
    /// nothing of its input while the cut lasts, and afterwards plays the next passage from a
    /// fresh start, bit for bit, without the gain reduction the loud passage needed; and with
    /// `fadeIn`, faded in from that passage's first sound. Nothing in it steps more than the
    /// signals themselves do.
    func testACutFadesOutWhatWasCommittedAndStartsAfresh() throws {
        let loud = (0..<frames(0.5)).map { Float(3 * sin(2 * .pi * 110 * Double($0) / rate)) }
        let soft = (0..<frames(0.5)).map { Float(0.01 * sin(2 * .pi * 330 * Double($0) / rate)) }
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        let ceiling = Float(pow(10, self.ceiling / 20))

        // Uncut: what the delay line holds at the cut, as it would have been played.
        let reference = try BusDriver()
        let uncut = reference.render(loud + [Float](repeating: 0, count: latency), loud + [Float](repeating: 0, count: latency))
        reference.finish()
        let committed = Array(uncut.left[loud.count..<(loud.count + latency)])

        let bus = try BusDriver()
        defer { bus.finish() }
        _ = bus.render(loud, loud)
        bus.unit.beginCut()
        // The sources change meanwhile; whatever they render is not played.
        let during = bus.render(loud, loud, bufferFrames: 256).left
        bus.unit.endCut(fadeIn: false)
        let after = bus.render(soft, soft).left

        for i in 0..<latency {
            let ramp = Float(0.5 + 0.5 * cos(Double.pi * (Double(i) + 0.5) / Double(latency)))
            XCTAssertEqual(during[i], committed[i] * ramp, accuracy: 1e-6, "frame \(i) of the fade-out")
        }
        XCTAssertEqual(during[latency...].map(abs).max(), 0, "nothing of the input while the cut lasts")
        XCTAssertEqual(after[..<latency].map(abs).max(), 0, "the fresh delay line")
        XCTAssertEqual(Array(after[latency...]), Array(soft[..<(soft.count - latency)]),
                       "the next passage from a fresh start, bit for bit, at unity")
        XCTAssertLessThanOrEqual(during.map(abs).max() ?? 0, ceiling)
        XCTAssertLessThan(steps(during[...]), steps(uncut.left[...]) * 1.1, "the fade steps no more than the loud signal")

        // Without the cut, the gain of the loud passage would linger on the soft one.
        let lingering = try BusDriver()
        defer { lingering.finish() }
        _ = lingering.render(loud, loud)
        let held = lingering.render(soft, soft).left
        let heldRatio = (held[frames(0.05)..<frames(0.1)].map(abs).max() ?? 0) / 0.01
        XCTAssertLessThan(heldRatio, 0.5, "without the cut the loud passage's gain would linger")

        // A cut ended with a fade-in: a signal that starts mid-way (a recording, from a seek) is
        // faded in from its first frame that is not silent.
        let faded = try BusDriver()
        defer { faded.finish() }
        _ = faded.render(loud, loud)
        faded.unit.beginCut()
        faded.unit.endCut(fadeIn: true)
        let quiet = [Float](repeating: 0, count: 100)
        let midway = quiet + (0..<frames(0.2)).map { Float(0.5 * cos(2 * .pi * 880 * Double($0) / rate)) }
        let started = faded.render(midway, midway).left
        let start = latency + 100
        for i in 0..<latency {
            let ramp = Float(0.5 - 0.5 * cos(Double.pi * (Double(i) + 0.5) / Double(latency)))
            XCTAssertEqual(started[start + i], midway[100 + i] * ramp, accuracy: 1e-6, "frame \(i) of the fade-in")
        }
        XCTAssertEqual(Array(started[(start + latency)...]), Array(midway[(100 + latency)..<(midway.count - latency)]))
        XCTAssertLessThan(steps(started[latency...]), Float(0.5 * 2 * .pi * 880 / rate) * 1.01, "no click where it starts")

        // `reset()` (the audio engine's) also starts afresh, without a fade: nothing is playing.
        let resetBus = try BusDriver()
        defer { resetBus.finish() }
        _ = resetBus.render(loud, loud)
        resetBus.unit.reset()
        let reset = resetBus.render(soft, soft).left
        XCTAssertEqual(Array(reset[latency...]), Array(soft[..<(soft.count - latency)]))
    }

    /// A cut that begins while the bus pulls its input (the transport changing its sources in the
    /// middle of that render): none of the input pulled then is played, as if the cut had begun
    /// before the buffer. The input of that buffer is a marker the sources never play otherwise.
    func testACutThatBeginsDuringThePullPlaysNothingOfThatBuffer() throws {
        let tone = (0..<frames(0.2)).map { Float(0.5 * sin(2 * .pi * 220 * Double($0) / rate)) }
        var input = tone
        let marked = 4 * 512
        for i in marked..<(marked + 512) { input[i] = 0.9 }
        func run(beginDuringPull: Bool) throws -> [Float] {
            let bus = try BusDriver()
            defer { bus.finish() }
            return bus.render(input, input, beforeBuffer: { start in
                if start == marked, !beginDuringPull { bus.unit.beginCut() }
                if start == marked + 2 * 512 { bus.unit.endCut(fadeIn: true) }
            }, duringPull: { start in
                if start == marked, beginDuringPull { bus.unit.beginCut() }
            }).left
        }
        let straddled = try run(beginDuringPull: true)
        XCTAssertEqual(straddled, try run(beginDuringPull: false))
        XCTAssertLessThan(straddled.map(abs).max() ?? 1, 0.51, "nothing of the marker")
    }

    /// A cut that ends at a host time ends on the frame rendered for it, within the buffer (the
    /// sources' common start): nothing of the input before it, the input from it faded in over
    /// the bus's fade length, and the rest bit for bit.
    func testACutEndingAtAHostTimeEndsOnItsFrame() throws {
        let tone = (0..<frames(0.2)).map { Float(0.5 * sin(2 * .pi * 330 * Double($0) / rate) + 0.1) }
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        let ticksPerFrame = 1e9 / rate * Double(timebase.denom) / Double(timebase.numer)
        let base = mach_absolute_time() + UInt64(10 * 1e9 * Double(timebase.denom) / Double(timebase.numer))
        func hostTime(_ frame: Int) -> UInt64 { base + UInt64((Double(frame) * ticksPerFrame).rounded()) }
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        let opening = 3 * 512 + 300
        let bus = try BusDriver()
        defer { bus.finish() }
        let out = bus.render(tone, tone, hostTime: hostTime, beforeBuffer: { start in
            if start == 0 {
                bus.unit.beginCut()
                bus.unit.endCut(fadeIn: true, atHostTime: base + UInt64((Double(opening) + 0.25) * ticksPerFrame))
            }
        }).left
        XCTAssertEqual(out[..<(opening + latency)].map(abs).max(), 0, "nothing before the frame")
        for i in 0..<latency {
            let ramp = Float(0.5 - 0.5 * cos(Double.pi * (Double(i) + 0.5) / Double(latency)))
            XCTAssertEqual(out[opening + latency + i], tone[opening + i] * ramp, accuracy: 1e-6, "frame \(i) of the fade-in")
        }
        XCTAssertEqual(Array(out[(opening + 2 * latency)...]), Array(tone[(opening + latency)..<(tone.count - latency)]))
    }

    /// A cut whose begin and end both fall between two buffers is one cut: the fade-out and the
    /// fresh start in the same buffer. Cuts in quick succession each fade what is left.
    func testCutsBetweenBuffersAndInQuickSuccession() throws {
        let tone = (0..<frames(0.3)).map { Float(0.5 * sin(2 * .pi * 220 * Double($0) / rate)) }
        let latency = PeakLimiter.latency(settings: .app, sampleRate: rate)
        let bus = try BusDriver()
        defer { bus.finish() }
        var cutAt = Set([frames(0.1), frames(0.1) + 64, frames(0.2)])
        let out = bus.render(tone, tone, bufferFrames: 64, beforeBuffer: { start in
            if cutAt.remove(start) != nil {
                bus.unit.beginCut()
                bus.unit.endCut(fadeIn: true)
            }
        }).left
        XCTAssertTrue(cutAt.isEmpty)
        XCTAssertLessThan(steps(out[...]), Float(0.5 * 2 * .pi * 220 / rate) * 1.1, "no step much larger than the tone's own")
        let second = frames(0.1) + 64
        XCTAssertEqual(Array(out[(second + 2 * latency)..<frames(0.2)]), Array(tone[(second + latency)..<(frames(0.2) - latency)]),
                       "after the second cut's fade-in, the tone bit for bit")
        XCTAssertGreaterThan(out[(frames(0.15))...].map(abs).max() ?? 0, 0.49, "and the tone plays on")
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
        let foreground = try await ForegroundWatch()
        defer { foreground.finish() }
        let audioUrl = try silence(seconds: 4)
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        // Long notes under the pedal: they would ring on if pause did not silence them.
        let notes = (0..<8).map { TranscribedNote(onset: Double($0) * 0.4, offset: Double($0) * 0.4 + 0.35, key: 60 + $0, velocity: 100) }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: audioUrl, notes: notes, pedals: [SustainPedalEvent(onset: 0, offset: 4)]), on: audioManager)
        XCTAssertEqual(audioManager.pianoUnit.volume, 1)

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

    /// The two sources start on the same frame, at Play and at a seek, wherever the render cycle
    /// is, and from the position asked for: a click in the recording and a note in the
    /// transcription at the same moment of the piece (0.75 s and 2.25 s) are rendered within the
    /// piano's block quantisation (up to 128 frames, 2.7 ms, later) of each other, by host time
    /// at each source's output; the recording starts at the host time the sequencer reaches the
    /// position; and a click 5 ms after the position (240 frames) is rendered by the player and
    /// heard out of the bus, its lookahead (148 frames) later, nothing of it lost to the start.
    /// From the start of the piece, the piano alone is heard from its first beat (a note 5 ms in,
    /// out of the bus within the block quantisation); and a seek to 10 ms before the recording's
    /// end starts too.
    func testPlayAndSeekStartTheOriginalAudioWithThePiano() async throws {
        let foreground = try await ForegroundWatch()
        defer { foreground.finish() }
        let rate = 48000.0
        let starts = [0.5, 2.0, 0.6, 0.55]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ModelledPianoTests-\(UUID().uuidString).caf")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(rate * 4))!
            buffer.frameLength = buffer.frameCapacity
            for click in [0.75, 2.25] + starts.map({ $0 + 0.005 }) {
                buffer.floatChannelData![0][Int((click * rate).rounded())] = 0.5
                buffer.floatChannelData![1][Int((click * rate).rounded())] = 0.5
            }
            try file.write(from: buffer)
        }
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        let notes = [0.005, 0.75, 2.25].map { TranscribedNote(onset: $0, offset: $0 + 0.3, key: 72, velocity: 110) }
        try audioManager.stage(Transcription(audioFileUrl: url, notes: notes))
        audioManager.selectAudio(.mix)

        final class Onsets: @unchecked Sendable {
            let lock = NSLock()
            var piano: [UInt64] = []
            var original: [UInt64] = []
            var bus: [UInt64] = []
            /// Every frame over the threshold out of the bus, while `recordsHeard`.
            var heard: [UInt64] = []
            var recordsHeard = false
        }
        let onsets = Onsets()
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        let ticksPerFrame = 1e9 / rate * Double(timebase.denom) / Double(timebase.numer)
        // The taps run on an audio thread: their blocks must not be main-actor isolated.
        func tap(_ which: ReferenceWritableKeyPath<Onsets, [UInt64]>, threshold: Float, apart: Double) -> @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void {
            nonisolated(unsafe) let which = which
            let block: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, when in
                guard when.isHostTimeValid, let channel = buffer.floatChannelData?[0] else { return }
                var frame = 0
                while frame < Int(buffer.frameLength) {
                    if abs(channel[frame]) > threshold {
                        let time = when.hostTime + UInt64(Double(frame) * ticksPerFrame)
                        onsets.lock.withLock {
                            if which == \.bus, onsets.recordsHeard { onsets.heard.append(time) }
                            // One onset per event: later frames of the same sound are skipped.
                            if let last = onsets[keyPath: which].last, time < last + UInt64(apart * rate * ticksPerFrame) { return }
                            onsets[keyPath: which].append(time)
                        }
                    }
                    frame += 1
                }
            }
            return block
        }
        audioManager.piano.installTap(onBus: 0, bufferSize: 512, format: nil, block: tap(\.piano, threshold: 0.002, apart: 0.2))
        audioManager.player.installTap(onBus: 0, bufferSize: 512, format: nil, block: tap(\.original, threshold: 0.25, apart: 0.02))
        audioManager.limiter.installTap(onBus: 0, bufferSize: 512, format: nil, block: tap(\.bus, threshold: 0.002, apart: 0.02))
        defer {
            audioManager.piano.removeTap(onBus: 0)
            audioManager.player.removeTap(onBus: 0)
            audioManager.limiter.removeTap(onBus: 0)
        }
        let latency = Double(PeakLimiter.latency(settings: .app, sampleRate: rate))
        var differences: [Double] = []
        for start in starts {
            onsets.lock.withLock { onsets.piano = []; onsets.original = []; onsets.bus = [] }
            // Play from 0.5 s, seek to 2.0 s and 0.6 s, pause, play from 0.55 s.
            if start == 0.55 { audioManager.pause() }
            audioManager.setPlaybackTime(start)
            if !audioManager.isPlaying { try audioManager.play() }
            try await Task.sleep(for: .seconds(0.7))
            let alignment = try XCTUnwrap(audioManager.lastStartAlignment, "from \(start) s: an aligned start")
            // The piano node renders the old position's strings until its all-off, and the
            // sequencer's lead after it: only what is rendered from the position on counts.
            let (piano, original, bus) = onsets.lock.withLock {
                (onsets.piano.filter { $0 >= alignment.sequencer }, onsets.original.filter { $0 >= alignment.sequencer },
                 onsets.bus.filter { $0 >= alignment.sequencer })
            }
            func frames(_ time: UInt64) -> Double { (Double(time) - Double(alignment.sequencer)) / ticksPerFrame }
            func list(_ times: [UInt64]) -> String { times.map { String(format: "%.0f", frames($0)) }.joined(separator: " ") }
            print(String(format: "[transport] from %.2f s: the recording started %.0f frames after the sequencer reached it; frames after that: piano onsets %@, clicks %@, out of the bus %@",
                         start, frames(alignment.original), list(piano), list(original), list(bus)))
            XCTAssertEqual(alignment.original, alignment.sequencer, "from \(start) s: the recording starts where the sequencer reaches the position")
            XCTAssertTrue(original.contains { abs(frames($0) - 240) <= 2 }, "from \(start) s: the click 5 ms in is played")
            XCTAssertTrue(bus.contains { abs(frames($0) - 240 - latency) <= 2 }, "from \(start) s: and heard")
            guard let p = piano.first, let o = original.min(by: { abs(Double($0) - Double(p)) < abs(Double($1) - Double(p)) }) else {
                XCTFail("from \(start) s: no onset heard (piano \(piano.count), original \(original.count))")
                continue
            }
            differences.append((Double(p) - Double(o)) / ticksPerFrame)
        }
        print(String(format: "[transport] latencies, frames: output node presentation %.0f, session output %.0f, piano presentation %.0f, player presentation %.0f, I/O buffer %.0f",
                     audioManager.engine.outputNode.presentationLatency * rate, AVAudioSession.sharedInstance().outputLatency * rate,
                     audioManager.piano.outputPresentationLatency * rate, audioManager.player.outputPresentationLatency * rate,
                     AVAudioSession.sharedInstance().ioBufferDuration * rate))
        audioManager.pause()
        print("[transport] piano onset after the recording's click, in frames, from 0.5 s, 2.0 s, 0.6 s, 0.55 s: \(differences.map { String(format: "%.0f", $0) })")

        // From the start of the piece, the piano alone.
        audioManager.selectAudio(.midi)
        audioManager.setPlaybackTime(0)
        // The strings are silenced by the piano's next render after the pause. Without a lead the
        // bus is open from the start, so playing before that render lets a little of them through,
        // which would be taken for the note.
        try await Task.sleep(for: .seconds(0.1))
        // Every loud frame, not `bus`: an onset there hides those of the next 20 ms.
        onsets.lock.withLock { onsets.heard = []; onsets.recordsHeard = true }
        try audioManager.play()
        try await Task.sleep(for: .seconds(0.3))
        let fromZero = try XCTUnwrap(audioManager.lastStartAlignment, "from 0 s: an aligned start")
        let (before, heard) = onsets.lock.withLock {
            onsets.recordsHeard = false
            return (onsets.heard.filter { $0 < fromZero.sequencer }, onsets.heard.filter { $0 >= fromZero.sequencer })
        }
        let firstHeard = try XCTUnwrap(heard.first, "from 0 s: the piano is heard")
        let attack = (Double(firstHeard) - Double(fromZero.sequencer)) / ticksPerFrame
        print(String(format: "[transport] from 0 s, the piano alone: its note 5 ms in heard %.0f frames after its first beat; the last loud frame before the beat %@", attack,
                     before.last.map { String(format: "%.0f", (Double($0) - Double(fromZero.sequencer)) / ticksPerFrame) } ?? "none"))
        XCTAssertEqual(attack, 240 + latency + 64, accuracy: 70, "from 0 s: the note 5 ms in is heard, after the lookahead and within the block quantisation")
        // To 10 ms before the recording's end.
        audioManager.setPlaybackTime(3.99)
        try await Task.sleep(for: .seconds(0.2))
        XCTAssertTrue(audioManager.isPlaying)
        XCTAssertNotNil(audioManager.lastStartAlignment, "near the end: an aligned start")
        audioManager.pause()
        XCTAssertEqual(differences.count, starts.count)
        for difference in differences {
            XCTAssertGreaterThanOrEqual(difference, -2, "the piano does not start before the recording")
            XCTAssertLessThanOrEqual(difference, 132, "nor later than its block quantisation")
        }
    }

    /// The transport live, through the whole graph and the output bus as the app plays: loud piano
    /// (chords every 0.25 s, far over the ceiling at the piano's gain) and a recording (a 330 Hz
    /// tone at 0.4); play, seek while hearing the piano, switch to the original during the loud
    /// playing, seek there, switch to the mix, seek, pause, resume, pause. The output, captured
    /// after the bus: no buffer missing, nothing over the ceiling, around every action no step
    /// larger than the playing itself makes, no gain reduction carried into the original alone;
    /// and no render overrun.
    func testLiveTransportIsCleanThroughTheBus() async throws {
        let foreground = try await ForegroundWatch()
        defer { foreground.finish() }
        let rate = 48000.0
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ModelledPianoTests-\(UUID().uuidString).caf")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(rate * 6))!
            buffer.frameLength = buffer.frameCapacity
            for i in 0..<Int(buffer.frameLength) {
                let value = Float(0.4 * sin(2 * .pi * 330 * Double(i) / rate))
                buffer.floatChannelData![0][i] = value
                buffer.floatChannelData![1][i] = value
            }
            try file.write(from: buffer)
        }
        let notes = (0..<24).flatMap { step in
            [36, 48, 55, 60, 64, 67, 72, 79, 84].map {
                TranscribedNote(onset: Double(step) * 0.25, offset: Double(step) * 0.25 + 0.2, key: $0, velocity: 120)
            }
        }
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        try audioManager.stage(Transcription(audioFileUrl: url, notes: notes, pedals: [SustainPedalEvent(onset: 0, offset: 6)]))
        audioManager.selectAudio(.midi)

        final class Capture: @unchecked Sendable {
            let lock = NSLock()
            var samples: [Float] = []
            var firstFrame: AVAudioFramePosition?
            var gaps = 0
            var next: AVAudioFramePosition = 0
        }
        let capture = Capture()
        // The tap runs on an audio thread: its block must not be main-actor isolated.
        let tap: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, when in
            guard let channel = buffer.floatChannelData?[0] else { return }
            capture.lock.withLock {
                if capture.firstFrame == nil { capture.firstFrame = when.sampleTime; capture.next = when.sampleTime }
                if when.sampleTime != capture.next { capture.gaps += 1 }
                capture.next = when.sampleTime + AVAudioFramePosition(buffer.frameLength)
                capture.samples += UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))
            }
        }
        audioManager.limiter.installTap(onBus: 0, bufferSize: 512, format: nil, block: tap)
        defer { audioManager.limiter.removeTap(onBus: 0) }
        /// Where the capture is now, in frames.
        func now() -> Int { capture.lock.withLock { capture.samples.count } }
        var actions: [(String, Int)] = []
        func act(_ label: String, _ action: () throws -> Void) rethrows {
            actions.append((label, now()))
            try action()
        }

        try audioManager.play()
        try await Task.sleep(for: .seconds(1.2))
        let steadyEnd = now()
        act("seek, piano") { audioManager.setPlaybackTime(3.1) }
        try await Task.sleep(for: .seconds(0.6))
        act("to the original, during loud playing") { audioManager.selectAudio(.original) }
        try await Task.sleep(for: .seconds(0.15))
        _ = audioManager.limiterUnit.takeStatistics()
        try await Task.sleep(for: .seconds(0.4))
        let originalReduction = audioManager.limiterUnit.takeStatistics().maximumReductionDB
        act("seek, original") { audioManager.setPlaybackTime(1.05) }
        try await Task.sleep(for: .seconds(0.6))
        act("to the mix") { audioManager.selectAudio(.mix) }
        try await Task.sleep(for: .seconds(0.6))
        act("seek, mix") { audioManager.setPlaybackTime(2.3) }
        try await Task.sleep(for: .seconds(0.6))
        act("pause") { audioManager.pause() }
        var bus = audioManager.playBus
        try await Task.sleep(for: .seconds(0.4))
        try act("resume") { try audioManager.play() }
        try await Task.sleep(for: .seconds(0.6))
        act("pause again") { audioManager.pause() }
        try await Task.sleep(for: .seconds(0.3))
        bus.merge(audioManager.playBus)

        try foreground.check()
        let (samples, gaps) = capture.lock.withLock { (capture.samples, capture.gaps) }
        func step(_ range: Range<Int>) -> Float {
            let range = max(range.lowerBound, 1)..<min(range.upperBound, samples.count)
            var largest: Float = 0
            for i in range { largest = max(largest, abs(samples[i] - samples[i - 1])) }
            return largest
        }
        let steady = step(Int(0.3 * rate)..<steadyEnd)
        let ceiling = Float(pow(10, self.ceiling / 20))
        var report = String(format: "[transport] live: largest step while playing %.4f", steady)
        for (label, frame) in actions {
            // Each action reaches the output within a few render cycles, plus the bus's lookahead.
            let around = step((frame - Int(0.05 * rate))..<(frame + Int(0.25 * rate)))
            report += String(format: "; %@ %.4f", label, around)
            XCTAssertLessThanOrEqual(around, steady * 1.1, "\(label): no step larger than the playing makes")
        }
        report += String(format: "; reduction on the original alone %.2f dB; graph load average %.1f %%, peak %.1f %%, %d overruns in %d buffers",
                         originalReduction, bus.averageLoad * 100, bus.peakLoad * 100, bus.overruns, bus.buffers)
        print(report)
        XCTAssertGreaterThan(steady, 0.01, "the piano is heard")
        XCTAssertEqual(gaps, 0, "no buffer missing from the output")
        XCTAssertLessThanOrEqual(samples.map(abs).max() ?? 0, ceiling, "nothing over the ceiling")
        XCTAssertEqual(originalReduction, 0, "no gain reduction carried into the original alone")
        XCTAssertGreaterThan(bus.buffers, 100, "the graph's load is measured")
        XCTAssertEqual(bus.overruns, 0, "no render overrun")
    }

    /// The audio modes set the piano's volume as they did the sampler's, and the original audio's
    /// as given: nothing after the mixer changes its level (the piano's gain is on its own branch).
    /// The piano's volume is its unit's (applied at a buffer boundary, not ramped by the mixer),
    /// so its mixer input stays at 1.
    func testAudioModesSetThePianoVolume() {
        let audioManager = AudioManager()
        audioManager.selectAudio(.original)
        XCTAssertEqual(audioManager.pianoUnit.volume, 0)
        XCTAssertEqual(audioManager.player.volume, 1)
        audioManager.selectAudio(.mix)
        XCTAssertEqual(audioManager.pianoUnit.volume, 0.6, accuracy: 1e-6)
        XCTAssertEqual(audioManager.player.volume, 0.6, accuracy: 1e-6)
        audioManager.selectAudio(.midi)
        XCTAssertEqual(audioManager.pianoUnit.volume, 1)
        XCTAssertEqual(audioManager.player.volume, 0)
        XCTAssertEqual(audioManager.piano.volume, 1)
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
        XCTAssertEqual(audioManager.player.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate,
                       "the original audio is converted once, by its player, straight to the bus's rate")
        XCTAssertEqual(engine.mainMixerNode.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate)
        XCTAssertEqual(audioManager.limiter.outputFormat(forBus: 0).sampleRate, ModelledPianoUnit.sampleRate)
        XCTAssertEqual(audioManager.outputLatency, 0, "nothing to compensate before the engine starts")
    }
}

private extension Float {
    var double: Double { Double(self) }
}

// MARK: - Real-time safety

/// Counts the heap allocations made on the thread that installs it, by hooking every malloc
/// zone's allocation functions (malloc, calloc, valloc, realloc, memalign and their typed
/// variants), so that allocations by Swift, Objective-C, the C library and the Rust engine are
/// all seen. Only for a test's duration.
private enum AllocationCounter {
    typealias Malloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int) -> UnsafeMutableRawPointer?
    typealias Calloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int, Int) -> UnsafeMutableRawPointer?
    typealias Realloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, UnsafeMutableRawPointer?, Int) -> UnsafeMutableRawPointer?
    typealias Memalign = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int, Int) -> UnsafeMutableRawPointer?
    typealias TypedMalloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int, UInt64) -> UnsafeMutableRawPointer?
    typealias TypedCalloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int, Int, UInt64) -> UnsafeMutableRawPointer?
    typealias TypedRealloc = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, UnsafeMutableRawPointer?, Int, UInt64) -> UnsafeMutableRawPointer?
    typealias TypedMemalign = @convention(c) (UnsafeMutablePointer<malloc_zone_t>?, Int, Int, UInt64) -> UnsafeMutableRawPointer?

    struct Saved {
        var zone: UnsafeMutablePointer<malloc_zone_t>
        /// The protection of the zone's page before the hooks.
        var protection: vm_prot_t = VM_PROT_READ
        var malloc: Malloc?, calloc: Calloc?, valloc: Malloc?, realloc: Realloc?, memalign: Memalign?
        var typedMalloc: TypedMalloc?, typedCalloc: TypedCalloc?, typedRealloc: TypedRealloc?, typedMemalign: TypedMemalign?
    }

    /// The original functions, by zone: raw memory, so that the hooks touch no Swift runtime
    /// (exclusivity checks set up thread-local state, which allocates).
    nonisolated(unsafe) static let saved = UnsafeMutablePointer<Saved>.allocate(capacity: 64)
    nonisolated(unsafe) static let savedCount: UnsafeMutablePointer<Int> = {
        let count = UnsafeMutablePointer<Int>.allocate(capacity: 1)
        count.initialize(to: 0)
        return count
    }()
    /// The allocations counted (written by the counted thread only).
    nonisolated(unsafe) static let shared: UnsafeMutablePointer<Int> = {
        let shared = UnsafeMutablePointer<Int>.allocate(capacity: 1)
        shared.initialize(to: 0)
        return shared
    }()
    /// The thread whose allocations are counted (0: none), read by the hooks on every thread.
    static let thread = Atomic<Int>(0)

    /// Return addresses of the first allocations counted (`traceDepth` each), for a report.
    static let traceCount = 6, traceDepth = 14
    nonisolated(unsafe) static let traces = UnsafeMutablePointer<UnsafeMutableRawPointer?>.allocate(capacity: traceCount * traceDepth)

    @inline(__always) static func note() {
        if Int(bitPattern: pthread_self()) == thread.load(ordering: .relaxed) {
            if shared[0] < traceCount {
                _ = backtrace(traces + shared[0] * traceDepth, Int32(traceDepth))
            }
            shared[0] += 1
        }
    }

    /// Where the first allocations counted were made: symbol names of their call stacks.
    static func report() -> String {
        (0..<min(count, traceCount)).map { i in
            (3..<traceDepth).compactMap { d -> String? in
                guard let address = traces[i * traceDepth + d] else { return nil }
                var info = Dl_info()
                guard dladdr(address, &info) != 0, let name = info.dli_sname else { return "?" }
                return String(cString: name)
            }.joined(separator: " < ")
        }.joined(separator: "\n")
    }

    static func original(_ zone: UnsafeMutablePointer<malloc_zone_t>?) -> UnsafeMutablePointer<Saved> {
        var i = 0
        while i < savedCount.pointee {
            if saved[i].zone == zone { return saved + i }
            i += 1
        }
        return saved
    }

    static var count: Int { shared[0] }

    /// Runs `body` with the hooks installed and returns the allocations made on this thread inside
    /// its calls to `counting(_:)` (and nothing else: unoptimised test code allocates itself).
    static func count(_ body: () -> Void) -> Int {
        traces.initialize(repeating: nil, count: traceCount * traceDepth)
        install()
        body()
        remove()
        return count
    }

    /// Calls `body`, counting the allocations it makes on this thread.
    static func counting(_ body: () -> AUAudioUnitStatus) -> AUAudioUnitStatus {
        thread.store(Int(bitPattern: pthread_self()), ordering: .relaxed)
        let status = body()
        thread.store(0, ordering: .relaxed)
        return status
    }

    private static func install() {
        shared[0] = 0
        thread.store(0, ordering: .relaxed)
        var addresses: UnsafeMutablePointer<vm_address_t>?
        var zoneCount: UInt32 = 0
        malloc_get_all_zones(mach_task_self_, nil, &addresses, &zoneCount)
        var zones = (0..<Int(zoneCount)).compactMap { UnsafeMutablePointer<malloc_zone_t>(bitPattern: UInt(addresses![$0])) }
        if let zone = malloc_default_zone(), !zones.contains(zone) { zones.append(zone) }
        precondition(zones.count <= 64)
        _ = savedCount
        savedCount.pointee = 0
        for zone in zones {
            let typed = zone.pointee.version >= 16
            (saved + savedCount.pointee).initialize(to: Saved(zone: zone, malloc: zone.pointee.malloc, calloc: zone.pointee.calloc, valloc: zone.pointee.valloc,
                         realloc: zone.pointee.realloc, memalign: zone.pointee.version >= 5 ? zone.pointee.memalign : nil,
                         typedMalloc: typed ? zone.pointee.malloc_type_malloc : nil,
                         typedCalloc: typed ? zone.pointee.malloc_type_calloc : nil,
                         typedRealloc: typed ? zone.pointee.malloc_type_realloc : nil,
                         typedMemalign: typed ? zone.pointee.malloc_type_memalign : nil))
            saved[savedCount.pointee].protection = protection(ofPageAt: zone)
            savedCount.pointee += 1
        }
        for entry in UnsafeBufferPointer(start: saved, count: savedCount.pointee) {
            let zone = entry.zone
            let pageSize = Int(getpagesize())
            let page = vm_address_t(UInt(bitPattern: zone)) & ~vm_address_t(pageSize - 1)
            vm_protect(mach_task_self_, page, vm_size_t(pageSize), 0, VM_PROT_READ | VM_PROT_WRITE)
            zone.pointee.malloc = { zone, size in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.malloc!(zone, size) }
            zone.pointee.calloc = { zone, n, size in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.calloc!(zone, n, size) }
            zone.pointee.valloc = { zone, size in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.valloc!(zone, size) }
            zone.pointee.realloc = { zone, p, size in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.realloc!(zone, p, size) }
            if entry.memalign != nil {
                zone.pointee.memalign = { zone, a, size in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.memalign!(zone, a, size) }
            }
            if entry.typedMalloc != nil {
                zone.pointee.malloc_type_malloc = { zone, size, t in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.typedMalloc!(zone, size, t) }
                zone.pointee.malloc_type_calloc = { zone, n, size, t in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.typedCalloc!(zone, n, size, t) }
                zone.pointee.malloc_type_realloc = { zone, p, size, t in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.typedRealloc!(zone, p, size, t) }
                zone.pointee.malloc_type_memalign = { zone, a, size, t in AllocationCounter.note(); return AllocationCounter.original(zone).pointee.typedMemalign!(zone, a, size, t) }
            }
        }
    }

    private static func protection(ofPageAt address: UnsafeMutablePointer<malloc_zone_t>) -> vm_prot_t {
        var region = vm_address_t(UInt(bitPattern: address))
        var size: vm_size_t = 0
        var info = vm_region_basic_info_data_64_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_region_basic_info_data_64_t>.size / MemoryLayout<Int32>.size)
        var object: mach_port_t = 0
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: Int32.self, capacity: Int(count)) {
                vm_region_64(mach_task_self_, &region, &size, VM_REGION_BASIC_INFO_64, $0, &count, &object)
            }
        }
        return result == KERN_SUCCESS ? info.protection : VM_PROT_READ | VM_PROT_WRITE
    }

    private static func remove() {
        for entry in UnsafeBufferPointer(start: saved, count: savedCount.pointee) {
            let zone = entry.zone
            zone.pointee.malloc = entry.malloc
            zone.pointee.calloc = entry.calloc
            zone.pointee.valloc = entry.valloc
            zone.pointee.realloc = entry.realloc
            if entry.memalign != nil { zone.pointee.memalign = entry.memalign }
            if entry.typedMalloc != nil {
                zone.pointee.malloc_type_malloc = entry.typedMalloc
                zone.pointee.malloc_type_calloc = entry.typedCalloc
                zone.pointee.malloc_type_realloc = entry.typedRealloc
                zone.pointee.malloc_type_memalign = entry.typedMemalign
            }
        }
        // Then the pages' protections as they were, once each (zones can share a page).
        let pageSize = Int(getpagesize())
        var restored: [vm_address_t] = []
        for entry in UnsafeBufferPointer(start: saved, count: savedCount.pointee) {
            let page = vm_address_t(UInt(bitPattern: entry.zone)) & ~vm_address_t(pageSize - 1)
            if restored.contains(page) { continue }
            restored.append(page)
            vm_protect(mach_task_self_, page, vm_size_t(pageSize), 0, entry.protection)
        }
        thread.store(0, ordering: .relaxed)
    }
}

/// `malloc`, called so that the optimiser cannot see it and drop a malloc/free pair.
@inline(never) private func opaqueMalloc(_ size: Int) -> UnsafeMutableRawPointer? {
    systemMalloc(size)
}

nonisolated(unsafe) private let systemMalloc = unsafeBitCast(dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc")!,
                                                             to: (@convention(c) (Int) -> UnsafeMutableRawPointer?).self)

/// The render blocks as the audio engine holds them: Objective-C blocks, called from C.
private typealias PullBlock = @convention(block) (UnsafeMutablePointer<AudioUnitRenderActionFlags>, UnsafePointer<AudioTimeStamp>,
                                                  AUAudioFrameCount, Int, UnsafeMutablePointer<AudioBufferList>) -> AUAudioUnitStatus
private typealias RenderBlock = @convention(block) (UnsafeMutablePointer<AudioUnitRenderActionFlags>, UnsafePointer<AudioTimeStamp>,
                                                    AUAudioFrameCount, Int, UnsafeMutablePointer<AudioBufferList>,
                                                    UnsafePointer<AURenderEvent>?, PullBlock?) -> AUAudioUnitStatus

/// The Objective-C block behind `unit.internalRenderBlock`, as the host gets it (not re-bridged
/// through Swift's function type).
private func objectiveCRenderBlock(of unit: AUAudioUnit) -> RenderBlock {
    unsafeBitCast(unit.value(forKey: "internalRenderBlock")! as AnyObject, to: RenderBlock.self)
}

/// An effect whose render block is a Swift closure: what the units were before, and what the
/// counter has to catch (the bridge from the Objective-C block to Swift's function type, and of
/// the pull block back, allocates on every call).
private final class SwiftClosureUnit: AUAudioUnit {
    let context = NSObject()
    override var internalRenderBlock: AUInternalRenderBlock {
        let context = context
        return { _, timestamp, frames, _, output, _, pull in
            _ = context
            var flags = AudioUnitRenderActionFlags()
            return pull?(&flags, timestamp, frames, 0, output) ?? noErr
        }
    }
}

@MainActor
final class AudioRenderRealTimeSafetyTests: XCTestCase {
    /// The render blocks of both units allocate nothing: the piano with MIDI (notes, pedal,
    /// all-off and pedal requests) and the output bus pulling its input, limiting, and cutting.
    /// The counter is shown to work first: it sees `malloc`, Swift's allocation, and the
    /// allocations of a Swift-closure render block called the way the host calls it.
    func testTheRenderBlocksAllocateNothing() throws {
        // The counter sees what it must, and only inside `counting`.
        free(opaqueMalloc(16))
        XCTAssertTrue(AllocationCounter.count {
            var small: UnsafeMutableRawPointer?
            var large: UnsafeMutableRawPointer?
            _ = AllocationCounter.counting { small = opaqueMalloc(16); return noErr }
            _ = AllocationCounter.counting { large = opaqueMalloc(5000); return noErr }
            free(small)
            free(large)
        } >= 2, "malloc")
        XCTAssertEqual(AllocationCounter.count { free(opaqueMalloc(16)) }, 0, "nothing outside `counting`")
        XCTAssertGreaterThanOrEqual(AllocationCounter.count {
            _ = AllocationCounter.counting { UnsafeMutablePointer<Int>.allocate(capacity: 4).deallocate(); return noErr }
        }, 1, "Swift's allocation")
        let frames: AUAudioFrameCount = 512
        let format = AVAudioFormat(standardFormatWithSampleRate: ModelledPianoUnit.sampleRate, channels: 2)!
        let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        output.frameLength = frames
        let outputList = output.mutableAudioBufferList
        let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        source.frameLength = frames
        for i in 0..<Int(frames) {
            source.floatChannelData![0][i] = Float(3 * sin(Double(i) * 0.05))
            source.floatChannelData![1][i] = Float(2 * sin(Double(i) * 0.07))
        }
        let sourceList = UnsafePointer(source.mutableAudioBufferList)
        // The pull is called inside the counted render: it must not allocate itself.
        let pull: PullBlock = { _, _, count, _, list in copyAudio(from: sourceList, to: list, frames: count) }
        var flags = AudioUnitRenderActionFlags()
        var timestamp = AudioTimeStamp()
        timestamp.mFlags = .sampleTimeValid

        let control = try SwiftClosureUnit(componentDescription: OutputLimiterUnit.componentDescription, options: [])
        let controlBlock = objectiveCRenderBlock(of: control)
        _ = controlBlock(&flags, &timestamp, frames, 0, outputList, nil, pull)
        let controlAllocations = AllocationCounter.count {
            for _ in 0..<10 {
                _ = AllocationCounter.counting { controlBlock(&flags, &timestamp, frames, 0, outputList, nil, pull) }
            }
        }
        print("[rt] a Swift-closure render block: \(controlAllocations) allocations in 10 calls")
        XCTAssertGreaterThan(controlAllocations, 0, "the counter sees a Swift-closure render block allocate")

        // The piano, with MIDI in every buffer and the main thread's requests.
        let (pianoNode, piano) = ModelledPianoUnit.makeInstrument()
        _ = pianoNode
        piano.prepareEngine()
        XCTAssertTrue(piano.waitForEngine())
        try piano.allocateRenderResources()
        defer { piano.deallocateRenderResources() }
        let pianoBlock = objectiveCRenderBlock(of: piano)
        let events = UnsafeMutablePointer<AURenderEvent>.allocate(capacity: 6)
        defer { events.deallocate() }
        func prepareEvents(_ buffer: Int) {
            let start = AUEventSampleTime(buffer) * AUEventSampleTime(frames)
            let messages: [(UInt8, UInt8, UInt8)] = [(0x90, UInt8(40 + buffer % 40), 100), (0x90, UInt8(60 + buffer % 20), 80),
                                                       (0xB0, 64, UInt8(buffer % 2 * 127)), (0x80, UInt8(40 + (buffer + 39) % 40), 0),
                                                       (0xB0, 64, 40), (0x90, 100, 127)]
            for (index, bytes) in messages.enumerated() {
                (events + index).initialize(to: AURenderEvent(MIDI: AUMIDIEvent(
                    next: index + 1 < messages.count ? events + index + 1 : nil, eventSampleTime: start + AUEventSampleTime(index * 90),
                    eventType: .MIDI, reserved: 0, length: 3, cable: 0, data: bytes)))
            }
            timestamp.mSampleTime = Double(start)
        }
        prepareEvents(0)
        XCTAssertEqual(pianoBlock(&flags, &timestamp, frames, 0, outputList, events, nil), noErr)
        var pianoStatus = noErr
        let pianoAllocations = AllocationCounter.count {
            for buffer in 1..<200 {
                if buffer % 50 == 0 { piano.allOff(thenSustain: 1) }
                if buffer % 70 == 0 { piano.setSustain(0.5) }
                prepareEvents(buffer)
                let status = AllocationCounter.counting { pianoBlock(&flags, &timestamp, frames, 0, outputList, events, nil) }
                if status != noErr { pianoStatus = status }
            }
        }
        XCTAssertEqual(pianoStatus, noErr)
        XCTAssertEqual(pianoAllocations, 0, "the piano's render block allocates nothing")
        if pianoAllocations > 0 { print("[rt] piano allocations:\n\(AllocationCounter.report())") }
        XCTAssertGreaterThan(piano.takeLoad().peakVoices, 10, "while it plays")

        // The output bus, limiting and cutting.
        let (busNode, bus) = OutputLimiterUnit.makeEffect()
        _ = busNode
        try bus.allocateRenderResources()
        defer { bus.deallocateRenderResources() }
        let busBlock = objectiveCRenderBlock(of: bus)
        XCTAssertEqual(busBlock(&flags, &timestamp, frames, 0, outputList, nil, pull), noErr)
        var busStatus = noErr
        let busAllocations = AllocationCounter.count {
            for buffer in 1..<200 {
                // A cut over buffers 30-31, 60-61, ...; every other one with a fade-in.
                if buffer % 30 == 0 { bus.beginCut() }
                if buffer % 30 == 2, buffer > 30 { bus.endCut(fadeIn: buffer % 60 == 2) }
                let status = AllocationCounter.counting { busBlock(&flags, &timestamp, frames, 0, outputList, nil, pull) }
                if status != noErr { busStatus = status }
            }
        }
        XCTAssertEqual(busStatus, noErr)
        XCTAssertEqual(busAllocations, 0, "the output bus's render block allocates nothing")
        if busAllocations > 0 { print("[rt] bus allocations:\n\(AllocationCounter.report())") }
        XCTAssertGreaterThan(bus.takeStatistics().maximumReductionDB, 6, "while it limits")
    }
}

/// Copies two channels of `frames` frames between buffer lists, without allocating in any build.
@_optimize(speed)
private func copyAudio(from source: UnsafePointer<AudioBufferList>, to destination: UnsafeMutablePointer<AudioBufferList>,
                       frames: AUAudioFrameCount) -> AUAudioUnitStatus {
    let from = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: source))
    let to = UnsafeMutableAudioBufferListPointer(destination)
    // No loop: unoptimised generic iteration (`for in 0..<2`) allocates in the test module.
    memcpy(to[0].mData!, from[0].mData!, Int(frames) * MemoryLayout<Float>.size)
    memcpy(to[1].mData!, from[1].mData!, Int(frames) * MemoryLayout<Float>.size)
    return noErr
}
