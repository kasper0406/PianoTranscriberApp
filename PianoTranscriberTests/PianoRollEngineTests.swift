//
//  PianoRollEngineTests.swift
//  PianoTranscriberTests
//
//  The shared piano roll engine without audio hardware: the visible-window index, the hand
//  heuristic, keyboard geometry and labelling, the key range fit, and the playback clock
//  (against a fake engine whose position the test moves).
//

import CoreGraphics
import XCTest
@testable import PianoTranscriber

// MARK: - Fakes

@MainActor
private final class FakePlaybackEngine: PlaybackEngine {
    weak var transport: PlaybackTransport?
    var isPlaying = false
    var isStaged = false
    /// The audio session is active: from the first play until the engine is released.
    var isActive = false
    var originalAudioDuration: Double = 10
    var playbackPosition: TimeInterval = 0
    var outputLatency: TimeInterval = 0
    var stageError: Error?
    var seeks: [TimeInterval] = []

    func stage(_ transcription: Transcription) throws {
        isStaged = false
        if let stageError { throw stageError }
        isStaged = true
        playbackPosition = 0
    }

    func releaseResources() {
        isPlaying = false
        isStaged = false
        isActive = false
        playbackPosition = 0
    }

    func play() throws {
        isPlaying = true
        isActive = true
    }

    func pause() { isPlaying = false }

    func setPlaybackTime(_ time: TimeInterval) {
        playbackPosition = time
        seeks.append(time)
    }

    /// The audio advances by `seconds`.
    func advance(_ seconds: Double) { if isPlaying { playbackPosition += seconds } }
}

@MainActor
private final class TestClock {
    var now: TimeInterval = 1000
}

private struct StageFailure: Error {}

private func note(_ onset: Double, _ offset: Double, _ key: Int, _ velocity: Int = 80) -> TranscribedNote {
    TranscribedNote(onset: onset, offset: offset, key: key, velocity: velocity)
}

private let dummyURL = URL(fileURLWithPath: "/dev/null")

// MARK: - Model

final class RollModelTests: XCTestCase {
    func testVisibleWindowQueryMatchesBruteForce() {
        var generator = SystemRandomNumberGenerator()
        var notes: [TranscribedNote] = []
        for i in 0..<600 {
            let onset = Double(i) * 0.1 + Double.random(in: 0..<0.05, using: &generator)
            // Mostly short notes, a few very long ones (held through many windows).
            let length = i % 97 == 0 ? Double.random(in: 5..<20, using: &generator) : Double.random(in: 0.05..<1.5, using: &generator)
            notes.append(note(onset, onset + length, Int.random(in: 21...108, using: &generator)))
        }
        let model = RollModel(notes: notes, pedals: [], duration: 80)
        XCTAssertEqual(model.notes.count, 600)

        for _ in 0..<300 {
            let start = Double.random(in: -2..<80, using: &generator)
            let end = start + Double.random(in: 0.001..<6, using: &generator)
            var found: [Int] = []
            model.forEachNote(from: start, to: end) { index, _ in found.append(index) }
            let expected = model.notes.indices.filter { model.notes[$0].onset < end && model.notes[$0].offset > start }
            XCTAssertEqual(found, expected, "window \(start)..<\(end)")
        }
    }

    func testQueriesSkipReleasedNotes() {
        let notes = (0..<100).map { note(Double($0), Double($0) + 0.5, 60) }
        let model = RollModel(notes: notes, pedals: [], duration: 100)
        XCTAssertLessThanOrEqual(model.keyIndex.examinedCount(from: 50.2, to: 52), 3, "The index should start near the window, not at the first note")
        var found: [Int] = []
        model.forEachNote(from: 50.2, to: 52) { index, _ in found.append(index) }
        XCTAssertEqual(found, [50, 51])
    }

    func testOneLongNoteDoesNotMakeLaterQueriesRescanExpiredAttacks() {
        // A bass note held for the whole piece under 1000 short notes.
        var notes = [note(0, 99.5, 30)]
        notes += (0..<1000).map { note(Double($0) * 0.1 + 0.01, Double($0) * 0.1 + 0.06, 72) }
        let model = RollModel(notes: notes, pedals: [], duration: 100)
        XCTAssertLessThanOrEqual(model.keyIndex.examinedCount(from: 90.02, to: 90.5), 20,
                                 "Only the long note and the window's own attacks should be examined")
        var found: [Int] = []
        model.forEachNote(from: 90.02, to: 90.5) { index, _ in found.append(index) }
        let expected = model.notes.indices.filter { model.notes[$0].onset < 90.5 && model.notes[$0].offset > 90.02 }
        XCTAssertEqual(found, expected)
        XCTAssertEqual(found.first, 0, "The held note comes first (onset order)")
    }

    func testRingingQueryMatchesBruteForce() {
        var generator = SystemRandomNumberGenerator()
        let notes = (0..<400).map { i -> TranscribedNote in
            let onset = Double(i) * 0.15
            return note(onset, onset + Double.random(in: 0.05..<1, using: &generator), Int.random(in: 21...108, using: &generator))
        }
        let pedals = stride(from: 0.0, to: 60, by: 4).map { SustainPedalEvent(onset: $0 + 0.2, offset: $0 + 3.5) }
        let model = RollModel(notes: notes, pedals: pedals, duration: 62)
        for _ in 0..<200 {
            let start = Double.random(in: -1..<62, using: &generator)
            let end = start + Double.random(in: 0.01..<8, using: &generator)
            var found: [Int] = []
            model.forEachRingingNote(from: start, to: end) { index, _ in found.append(index) }
            let expected = model.notes.indices.filter { model.notes[$0].onset < end && model.notes[$0].release > start }
            XCTAssertEqual(found, expected, "window \(start)..<\(end)")
        }
    }

    func testNotesOutsideThePianoAreDroppedAndOrderIsByOnset() {
        let model = RollModel(notes: [note(1, 2, 64), note(0.5, 1, 12), note(0.2, 0.4, 72), note(0.2, 0.4, 60)], pedals: [], duration: 3)
        XCTAssertEqual(model.notes.map(\.key), [60, 72, 64])
        XCTAssertEqual(model.keyRange, 60...72)
        XCTAssertEqual(model.onsets, [0.2, 0.2, 1])
    }

    func testPedalQueriesAndRelease() {
        let pedals = [SustainPedalEvent(onset: 1, offset: 3), SustainPedalEvent(onset: 2.5, offset: 4), SustainPedalEvent(onset: 6, offset: 7)]
        let model = RollModel(notes: [note(1.5, 2, 40), note(5, 5.5, 40)], pedals: pedals, duration: 8)
        XCTAssertEqual(model.pedals.count, 2, "Overlapping presses merge")
        XCTAssertNil(model.pedalDown(at: 0.5))
        XCTAssertEqual(model.pedalDown(at: 3.5)?.offset, 4)
        XCTAssertNil(model.pedalDown(at: 5))
        XCTAssertEqual(model.pedalIndex(at: 5), 0)
        XCTAssertEqual(model.notes[0].release, 4, accuracy: 1e-9, "Held by the pedal until it lifts")
        XCTAssertEqual(model.notes[1].release, 5.5, "No pedal: rings until the key is released")
    }

    /// As in the MIDI the player plays (note-off before CC64 on the same tick), a pedal pressed
    /// exactly at the key release, also a re-pedal, does not catch the note.
    func testAPedalPressedAtTheKeyReleaseDoesNotHoldTheNote() {
        let pedals = [SustainPedalEvent(onset: 1, offset: 2), SustainPedalEvent(onset: 2, offset: 3)]
        let notes = [note(1.5, 2, 40), note(1.5, 1.8, 52), note(2.5, 2.6, 64)]
        let model = RollModel(notes: notes, pedals: pedals, duration: 4)
        let byKey = Dictionary(uniqueKeysWithValues: model.notes.map { ($0.key, $0) })
        XCTAssertEqual(byKey[40]?.release, 2, "Released as the first press lifts; the re-pedal is too late")
        XCTAssertEqual(byKey[52]?.release ?? 0, 2, accuracy: 1e-9, "Held until the first press lifts")
        XCTAssertEqual(byKey[64]?.release ?? 0, 3, accuracy: 1e-9)
        // Earlier (sound-end) records keep the old computation.
        let legacy = RollModel(notes: notes, pedals: pedals, duration: 4, noteEnd: .soundEnd)
        XCTAssertEqual(legacy.notes.first { $0.key == 40 }?.release ?? 0, 3, accuracy: 1e-9)
    }

    func testDensityBins() {
        let model = RollModel(notes: [note(0.1, 0.2, 60, 50), note(0.3, 0.4, 62, 90), note(2.2, 2.3, 64, 70)], pedals: [], duration: 3)
        XCTAssertEqual(model.density.counts, [2, 0, 0, 0, 1, 0])
        XCTAssertEqual(model.density.maxVelocities[0], 90)
        XCTAssertEqual(model.density.maxCount, 2)
    }

    func testHandHeuristicSplitsAtTheWidestGapNearMiddleC() {
        // Bass chords around C3 and a melody around C5: a wide gap straddling middle C.
        var notes: [TranscribedNote] = []
        for beat in 0..<8 {
            let t = Double(beat) * 0.5
            notes.append(note(t, t + 0.4, 48))
            notes.append(note(t, t + 0.4, 52))
            notes.append(note(t + 0.25, t + 0.5, 74 + beat % 3))
        }
        let model = RollModel(notes: notes, pedals: [], duration: 5)
        for n in model.notes {
            XCTAssertEqual(n.hand, n.key >= 60 ? .right : .left, "key \(n.key) at \(n.onset)")
        }
    }

    func testHandHeuristicFollowsTheGapAwayFromMiddleC() {
        // Both hands below middle C: left around E2–G2, right around F3–A♭3. Middle C alone would
        // call everything left-hand; the gap (G2…F3, midpoint 48) splits them.
        var notes: [TranscribedNote] = []
        for beat in 0..<8 {
            let t = Double(beat) * 0.5
            notes.append(note(t, t + 0.4, 40))
            notes.append(note(t, t + 0.4, 43))
            notes.append(note(t + 0.1, t + 0.4, 53 + beat % 4))
        }
        let model = RollModel(notes: notes, pedals: [], duration: 5)
        for n in model.notes {
            XCTAssertEqual(n.hand, n.key > 48 ? .right : .left, "key \(n.key) at \(n.onset)")
        }
    }

    func testHandHeuristicWithoutAGapUsesMiddleC() {
        // A chromatic run has no gap of 4 semitones: split just below middle C.
        let notes = (0..<12).map { note(Double($0) * 0.1, Double($0) * 0.1 + 0.1, 54 + $0) }
        let model = RollModel(notes: notes, pedals: [], duration: 2)
        for n in model.notes {
            XCTAssertEqual(n.hand, n.key >= 60 ? .right : .left)
        }
    }
}

// MARK: - Keyboard geometry

final class KeyboardGeometryTests: XCTestCase {
    func testWhiteKeyCoordinates() {
        XCTAssertEqual(PianoKeys.whiteCenter(21), 0.5)   // A0
        XCTAssertEqual(PianoKeys.whiteCenter(24), 2.5)   // C1
        XCTAssertEqual(PianoKeys.whiteCenter(60), 23.5)  // C4
        XCTAssertEqual(PianoKeys.whiteCenter(108), 51.5) // C8
        XCTAssertEqual(PianoKeys.whiteCenter(61), 23.9, accuracy: 1e-9) // C♯4 sits right of the C/D boundary
        XCTAssertEqual(PianoKeys.whiteKeys.count, 52)
        XCTAssertEqual(PianoKeys.whiteKeys[23], 60)
        XCTAssertEqual(PianoKeys.name(60), "C4")
        XCTAssertEqual(PianoKeys.name(70), "B♭4")
        XCTAssertEqual(PianoKeys.name(21), "A0")
        XCTAssertEqual(PianoKeys.span(of: 60...72), 23...30.5 + 0.5)
    }

    func testHorizontalKeyRectsForARange() {
        // C4…B4 (white coordinates 23…30) across 700 pt: 100 pt per white key.
        let keyboard = KeyboardGeometry(axis: .horizontal, visibleRange: 23...30, origin: 0, length: 700)
        XCTAssertEqual(keyboard.whiteKeyExtent, 100)
        XCTAssertEqual(keyboard.visibleKeys, 60...71)
        let c = keyboard.keyRect(60, depthStart: 10, depth: 80)
        XCTAssertEqual(c, CGRect(x: 0, y: 10, width: 100, height: 80))
        let cSharp = keyboard.keyRect(61, depthStart: 10, depth: 80)
        XCTAssertEqual(cSharp.midX, 90, accuracy: 1e-9)
        XCTAssertEqual(cSharp.width, 58, accuracy: 1e-9)
        XCTAssertEqual(cSharp.height, 80 * 0.63, accuracy: 1e-9)
        // Black keys win in their length; below it the white key.
        XCTAssertEqual(keyboard.key(along: 90, across: 20, depth: 80), 61)
        XCTAssertEqual(keyboard.key(along: 90, across: 70, depth: 80), 60)
        XCTAssertEqual(keyboard.key(along: 150, across: 70, depth: 80), 62)
    }

    func testVerticalAxisPutsTrebleOnTop() {
        let keyboard = KeyboardGeometry(axis: .vertical, visibleRange: 23...30, origin: 50, length: 700)
        XCTAssertEqual(keyboard.center(of: 71), 100, accuracy: 1e-9) // B4 at the top
        XCTAssertEqual(keyboard.center(of: 60), 700, accuracy: 1e-9) // C4 at the bottom
        let rect = keyboard.keyRect(60, depthStart: 0, depth: 40)
        XCTAssertEqual(rect, CGRect(x: 0, y: 650, width: 40, height: 100))
        XCTAssertEqual(keyboard.whiteCoordinate(at: 50), 30)
    }

    func testCPositionsAndLabelling() {
        // All 88 keys on a 402 pt phone: an octave is ~54 pt, so every C is labelled.
        let all = KeyboardGeometry(visibleRange: 0...52, length: 402)
        XCTAssertEqual(all.labelledCs(labelExtent: OctaveLabels.defaultLabelExtent), [24, 36, 48, 60, 72, 84, 96, 108])
        for c in [24, 36, 48, 60, 72, 84, 96, 108] {
            XCTAssertEqual(all.center(of: c), CGFloat(PianoKeys.whiteCenter(c)) * 402 / 52, accuracy: 1e-9)
        }
        // Squeezed: every 2nd and 3rd C, always aligned on (and including) middle C.
        XCTAssertEqual(OctaveLabels.stride(octaveExtent: 30), 1)
        XCTAssertEqual(OctaveLabels.stride(octaveExtent: 20), 2)
        XCTAssertEqual(OctaveLabels.stride(octaveExtent: 10), 3)
        XCTAssertEqual(OctaveLabels.labelledCs(in: 21...108, octaveExtent: 20), [36, 60, 84, 108])
        XCTAssertEqual(OctaveLabels.labelledCs(in: 21...108, octaveExtent: 10), [24, 60, 96])
        // Larger text needs more room: fewer labels instead of smaller ones.
        XCTAssertEqual(OctaveLabels.stride(octaveExtent: 30, labelExtent: 40), 2)
        XCTAssertTrue(OctaveLabels.isLabelled(60, stride: 5))
        XCTAssertFalse(OctaveLabels.isLabelled(61, stride: 1))
    }

    func testLocatorWindow() {
        let locator = KeyLocator(axis: .horizontal, rect: CGRect(x: 14, y: 0, width: 520, height: 8))
        XCTAssertEqual(locator.whiteKeyExtent, 10)
        XCTAssertEqual(locator.window(10...25), CGRect(x: 114, y: 0, width: 150, height: 8))
        XCTAssertEqual(locator.whiteCoordinate(at: CGPoint(x: 264, y: 4)), 25)
        XCTAssertEqual(locator.center(of: 60), 14 + 235, accuracy: 1e-9)
    }
}

// MARK: - Key range fit

final class KeyRangeFitterTests: XCTestCase {
    private let model = RollModel(notes: [
        // 0–4 s: a narrow passage around middle C; 10–14 s: wide, both ends of the keyboard.
        note(0, 2, 60), note(0.5, 2, 64), note(1, 3, 67), note(2, 4, 62),
        note(10, 12, 30), note(10, 12, 100), note(12, 14, 64),
    ], pedals: [], duration: 20)

    func testPassageFitUsesTheNotesOnScreenWithAMinimumSpan() {
        let range = KeyRangeFitter.target(mode: .passage, position: 0, lookahead: 4, model: model, minimumSpan: 15, current: 0...52)
        XCTAssertEqual(range.upperBound - range.lowerBound, 15)
        // C4…G4 = white keys 23…27 sit inside, roughly centred.
        XCTAssertLessThanOrEqual(range.lowerBound, 23)
        XCTAssertGreaterThanOrEqual(range.upperBound, 28)
        XCTAssertEqual((range.lowerBound + range.upperBound) / 2, 25.5, accuracy: 1)

        let wide = KeyRangeFitter.target(mode: .passage, position: 10, lookahead: 3, model: model, minimumSpan: 15, current: 0...52)
        XCTAssertLessThanOrEqual(wide.lowerBound, PianoKeys.whiteCenter(30) - 0.5)
        XCTAssertGreaterThanOrEqual(wide.upperBound, PianoKeys.whiteCenter(100) + 0.5)

        // Nothing on screen: keep the current range.
        XCTAssertEqual(KeyRangeFitter.target(mode: .passage, position: 6, lookahead: 2, model: model, minimumSpan: 15, current: 5...20), 5...20)
        // A wider screen asks for more keys.
        let landscape = KeyRangeFitter.target(mode: .passage, position: 0, lookahead: 2, model: model, minimumSpan: 31.4, current: 0...52)
        XCTAssertEqual(landscape.upperBound - landscape.lowerBound, 32)
    }

    func testPieceAndAllModes() {
        XCTAssertEqual(KeyRangeFitter.target(mode: .all, position: 0, lookahead: 4, model: model, minimumSpan: 15, current: 3...9), 0...52)
        let piece = KeyRangeFitter.target(mode: .piece, position: 0, lookahead: 4, model: model, minimumSpan: 15, current: 0...52)
        XCTAssertLessThanOrEqual(piece.lowerBound, PianoKeys.whiteCenter(30) - 0.5)
        XCTAssertGreaterThanOrEqual(piece.upperBound, PianoKeys.whiteCenter(100) + 0.5)
        XCTAssertGreaterThanOrEqual(piece.lowerBound, 0)
        XCTAssertLessThanOrEqual(piece.upperBound, 52)
    }

    func testFollowWidensAtOnceAndNarrowsAfterADelay() {
        // A narrow passage, a wide moment at 2.5–3.5 s, then narrow again.
        let model = RollModel(notes: [
            note(0, 3, 60), note(0, 3, 64), note(2.5, 3.5, 30), note(2.5, 3.5, 100), note(3.5, 8, 62),
        ], pedals: [], duration: 10)
        var fitter = KeyRangeFitter()
        func step(_ position: Double, _ deltaTime: Double) {
            fitter.update(position: position, deltaTime: deltaTime, lookahead: 1, model: model, minimumSpan: 15, reduceMotion: true)
        }
        step(0, 0)
        XCTAssertEqual(fitter.span, 15)
        step(1, 0.1)
        XCTAssertEqual(fitter.span, 15)
        // The wide notes come on screen: widens at once.
        step(1.6, 0.1)
        XCTAssertGreaterThan(fitter.span, 30)
        XCTAssertTrue(fitter.isSettled, "Reduce Motion snaps instead of easing")
        let wideSpan = fitter.span
        step(2.6, 0.1)
        step(3.5, 0.1)
        // Past them: stays wide for a moment, then narrows.
        for i in 0..<10 {
            step(3.9 + Double(i) * 0.01, 0.1)
        }
        XCTAssertEqual(fitter.span, wideSpan, "Still wide after 1 s")
        XCTAssertFalse(fitter.isSettled, "A pending narrowing keeps the animation running")
        step(4, 0.2)
        XCTAssertEqual(fitter.span, 15)
        XCTAssertTrue(fitter.isSettled)
    }

    func testAJumpSnapsTheFit() {
        let model = RollModel(notes: [note(0, 1, 60), note(10, 11, 30), note(10, 11, 100)], pedals: [], duration: 12)
        var fitter = KeyRangeFitter()
        fitter.update(position: 9.5, deltaTime: 0, lookahead: 1, model: model, minimumSpan: 15, reduceMotion: false)
        let wide = fitter.span
        XCTAssertGreaterThan(wide, 30)
        // Seek back to the start: no shrink delay.
        fitter.update(position: 0, deltaTime: 1 / 60, lookahead: 1, model: model, minimumSpan: 15, reduceMotion: false)
        XCTAssertEqual(fitter.targetHigh - fitter.targetLow, 15)
    }

    func testEasingAndJumps() {
        var fitter = KeyRangeFitter()
        fitter.update(position: 0, deltaTime: 0, lookahead: 4, model: model, minimumSpan: 15, reduceMotion: false)
        XCTAssertTrue(fitter.isSettled, "The first frame snaps")
        fitter.setMode(.all)
        fitter.update(position: 0, deltaTime: 1 / 60, lookahead: 4, model: model, minimumSpan: 15, reduceMotion: false)
        XCTAssertFalse(fitter.isSettled)
        XCTAssertGreaterThan(fitter.span, 15)
        XCTAssertLessThan(fitter.span, 52)
        for _ in 0..<240 {
            fitter.update(position: 0, deltaTime: 1 / 60, lookahead: 4, model: model, minimumSpan: 15, reduceMotion: false)
        }
        XCTAssertEqual(fitter.visibleRange, 0...52)
        XCTAssertTrue(fitter.isSettled)
    }

    func testManualRangeIsClamped() {
        var fitter = KeyRangeFitter()
        fitter.setManual(-5...10)
        XCTAssertEqual(fitter.visibleRange, 0...15)
        XCTAssertEqual(fitter.mode, .manual)
        fitter.setManual(48...50)
        XCTAssertEqual(fitter.visibleRange, 45...52, "Narrower than the minimum zoom widens, and stays on the keyboard")
        fitter.update(position: 10, deltaTime: 0.1, lookahead: 4, model: model, minimumSpan: 15, reduceMotion: false)
        XCTAssertEqual(fitter.visibleRange, 45...52, "Manual ranges do not follow the music")
    }
}

// MARK: - Palette

final class RollPaletteTests: XCTestCase {
    func testVelocityRampEndsAreTheAnchors() {
        let ramp = VelocityRamp(anchors: [0xE7D1B0, 0xC7943C, 0x94680F, 0x5F4106])
        func hex(_ c: RollColor) -> UInt32 {
            (UInt32((c.red * 255).rounded()) << 16) | (UInt32((c.green * 255).rounded()) << 8) | UInt32((c.blue * 255).rounded())
        }
        XCTAssertEqual(hex(ramp[1]), 0xE7D1B0)
        XCTAssertEqual(hex(ramp[18]), 0xE7D1B0)
        XCTAssertEqual(hex(ramp[116]), 0x5F4106)
        XCTAssertEqual(hex(ramp[127]), 0x5F4106)
        // Light theme: louder is darker.
        XCTAssertGreaterThan(ramp[30].luminance, ramp[100].luminance)
        // Dark theme: louder is brighter.
        let dark = RollPalette.dark.waterfall.hands.right
        XCTAssertLessThan(dark[30].luminance, dark[100].luminance)
    }
}

// MARK: - Playback clock

@MainActor
final class RollPlaybackClockTests: XCTestCase {
    private var engine: FakePlaybackEngine!
    private var clock: TestClock!
    private var playback: RollPlayback!

    override func setUp() async throws {
        engine = FakePlaybackEngine()
        clock = TestClock()
        let clock = clock!
        playback = RollPlayback(now: { clock.now })
        try playback.load(Transcription(audioFileUrl: dummyURL, notes: [note(1, 2, 60)]), on: engine)
    }

    func testPositionComesFromTheEngineWhilePlaying() {
        playback.seek(to: 2)
        XCTAssertEqual(playback.position, 2)
        playback.play()
        XCTAssertTrue(engine.isPlaying)
        XCTAssertEqual(engine.playbackPosition, 2, "Playback starts where the transport held it")
        engine.advance(1.25)
        XCTAssertEqual(playback.position, 3.25, accuracy: 1e-9)
        XCTAssertTrue(engine.transport === playback)
    }

    func testLatencyIsCompensatedButNeverJumpsBackBeforeTheStart() {
        engine.outputLatency = 0.1
        playback.seek(to: 4)
        playback.play()
        XCTAssertEqual(playback.position, 4, "Not 3.9: the roll does not jump back on play")
        engine.advance(0.05)
        XCTAssertEqual(playback.position, 4)
        engine.advance(0.5)
        XCTAssertEqual(playback.position, 4.45, accuracy: 1e-9)
    }

    func testPauseHoldsThePositionAndPlayResumesFromIt() {
        playback.play()
        engine.advance(3)
        playback.pause()
        XCTAssertFalse(engine.isPlaying)
        XCTAssertEqual(playback.position, 3, accuracy: 1e-9)
        engine.playbackPosition = 7 // whatever the engine reports while paused is ignored
        XCTAssertEqual(playback.position, 3, accuracy: 1e-9)
        playback.play()
        XCTAssertEqual(engine.playbackPosition, 3, accuracy: 1e-9)
    }

    func testSeekWhilePlayingMovesTheAudioAndReanchors() {
        playback.play()
        engine.advance(1)
        playback.seek(to: 8)
        XCTAssertEqual(engine.playbackPosition, 8)
        XCTAssertTrue(playback.isPlaying)
        XCTAssertEqual(playback.position, 8)
        engine.advance(0.5)
        XCTAssertEqual(playback.position, 8.5, accuracy: 1e-9)
        playback.seek(to: -3)
        XCTAssertEqual(playback.position, 0, "Seeks clamp to the piece")
    }

    func testEndOfPieceStopsAtTheEndAndPlayRestarts() {
        playback.seek(to: 9.5)
        playback.play()
        engine.advance(0.7)
        XCTAssertEqual(playback.position, 10, "Clamped to the duration")
        playback.tick()
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 10)
        playback.play()
        XCTAssertEqual(engine.playbackPosition, 0, "Play at the end starts over")
    }

    func testScrubbingHoldsPlaybackAndResumesWhereItLeftOff() {
        playback.play()
        engine.advance(2)
        playback.beginScrub()
        XCTAssertFalse(engine.isPlaying, "Audio holds while the finger scrubs")
        XCTAssertTrue(playback.showsPause, "…but the transport still reads as playing")
        playback.scrub(by: 1.5)
        XCTAssertEqual(playback.position, 3.5, accuracy: 1e-9)
        playback.endScrub(velocity: 0)
        XCTAssertTrue(playback.isPlaying)
        XCTAssertEqual(engine.playbackPosition, 3.5, accuracy: 1e-9)
    }

    func testFlickCoastsThenSettlesAndResumes() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 4)
        XCTAssertTrue(playback.isCoasting)
        XCTAssertFalse(playback.isPlaying)
        clock.now += 0.25
        let midway = playback.position
        XCTAssertGreaterThan(midway, 2.5)
        clock.now += 0.25
        XCTAssertGreaterThan(playback.position, midway, "Still coasting")
        clock.now += 10
        let final = 2 + 4 / 3.2 // v / k: where an exponentially decaying coast ends up
        XCTAssertEqual(playback.position, final, accuracy: 0.05)
        playback.tick()
        XCTAssertFalse(playback.isCoasting)
        XCTAssertTrue(playback.isPlaying, "Playback resumes after the coast")
        XCTAssertEqual(engine.playbackPosition, final, accuracy: 0.05)
    }

    func testCatchingACoastStopsIt() {
        playback.beginScrub()
        playback.scrub(to: 5)
        playback.endScrub(velocity: -10)
        clock.now += 0.1
        let caught = playback.position
        playback.beginScrub()
        XCTAssertFalse(playback.isCoasting)
        clock.now += 1
        XCTAssertEqual(playback.position, caught, accuracy: 1e-9)
        playback.endScrub()
        XCTAssertFalse(playback.isPlaying, "It was paused before; it stays paused")
    }

    func testReduceMotionShortensTheCoast() {
        let normal = ScrubInertia(position: 0, velocity: 5, at: 0, reduceMotion: false)!
        let reduced = ScrubInertia(position: 0, velocity: 5, at: 0, reduceMotion: true)!
        XCTAssertLessThan(reduced.position(at: 100), normal.position(at: 100))
        XCTAssertLessThan(reduced.duration, normal.duration)
        XCTAssertNil(ScrubInertia(position: 0, velocity: 0.1, at: 0, reduceMotion: false), "Slow releases do not coast")
    }

    func testSeekDuringACoastEndsItThereAndResumes() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 5)
        XCTAssertTrue(playback.isCoasting)
        XCTAssertTrue(playback.showsPause)
        playback.restart()
        XCTAssertFalse(playback.isCoasting)
        XCTAssertFalse(playback.hasPendingResume, "The pending resume is consumed")
        XCTAssertTrue(playback.isPlaying, "Playback resumes from the seek target, as the transport showed")
        XCTAssertEqual(engine.playbackPosition, 0)
        XCTAssertEqual(playback.position, 0)
    }

    func testSeekDuringACoastWhilePausedStaysPaused() {
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 5)
        playback.seek(to: 6)
        XCTAssertFalse(playback.isCoasting)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertFalse(playback.showsPause)
        XCTAssertEqual(playback.position, 6)
        XCTAssertEqual(engine.playbackPosition, 6)
    }

    func testScrubbingToTheEndWhilePlayingStaysPausedAtTheEnd() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 10)
        playback.endScrub(velocity: 0)
        XCTAssertFalse(playback.isPlaying, "An automatic resume at the end must not restart the piece")
        XCTAssertFalse(playback.showsPause)
        XCTAssertEqual(playback.position, 10)
        playback.play()
        XCTAssertEqual(engine.playbackPosition, 0, "Only an explicit Play rewinds")
    }

    func testFlickingToTheEndWhilePlayingStaysPausedAtTheEnd() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 9)
        playback.endScrub(velocity: 20)
        clock.now += 5
        playback.tick()
        XCTAssertFalse(playback.isCoasting)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 10)
    }

    func testInterruptionDuringACoastCancelsTheAutomaticResume() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 4)
        XCTAssertTrue(playback.hasPendingResume)
        playback.pausePlayback() // what the audio manager calls when an interruption begins
        XCTAssertFalse(playback.isCoasting)
        XCTAssertFalse(playback.hasPendingResume)
        clock.now += 10
        playback.tick()
        XCTAssertFalse(playback.isPlaying, "The coast must not restart audio during the interruption")
        playback.resumePlayback()
        XCTAssertTrue(playback.isPlaying, "The interruption's outcome decides")
    }

    func testRouteChangeRefreshesLatencyWithoutJumpingBack() {
        engine.outputLatency = 0.01
        playback.play()
        engine.advance(2)
        XCTAssertEqual(playback.position, 1.99, accuracy: 1e-9)
        engine.outputLatency = 0.25 // e.g. speaker to Bluetooth
        playback.outputRouteChanged()
        XCTAssertEqual(playback.position, 1.99, accuracy: 1e-9, "The roll waits rather than jumping back")
        engine.advance(0.1)
        XCTAssertEqual(playback.position, 1.99, accuracy: 1e-9)
        engine.advance(0.5)
        XCTAssertEqual(playback.position, 2.6 - 0.25, accuracy: 1e-9, "Then it follows with the new compensation")
    }

    func testInterruptionPausesThroughTheTransportAndResumes() {
        playback.play()
        engine.advance(1)
        engine.transport?.pausePlayback()
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 1, accuracy: 1e-9)
        engine.transport?.resumePlayback()
        XCTAssertTrue(playback.isPlaying)
        XCTAssertEqual(engine.playbackPosition, 1, accuracy: 1e-9)
    }

    func testEngineStoppingUnderneathPausesTheRoll() {
        playback.play()
        engine.advance(1)
        engine.isPlaying = false
        playback.tick()
        XCTAssertFalse(playback.isPlaying)
    }

    func testFailedLoadClearsTheRoll() {
        engine.stageError = StageFailure()
        XCTAssertThrowsError(try playback.load(Transcription(audioFileUrl: dummyURL, notes: [note(0, 1, 60)]), on: engine))
        XCTAssertTrue(playback.model.notes.isEmpty)
        XCTAssertEqual(playback.duration, 0)
        playback.seek(to: 3)
        XCTAssertEqual(playback.position, 0)
    }

    // MARK: Staging and release

    private func transcription() -> Transcription { Transcription(audioFileUrl: dummyURL, notes: [note(1, 2, 60)]) }

    func testLeavingDuringAFlickStopsTheCoastForGood() async throws {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 4)
        clock.now += 0.2
        let position = playback.position
        XCTAssertGreaterThan(position, 2, "Coasting")
        engine.seeks = []
        playback.release()
        XCTAssertFalse(playback.isMoving)
        XCTAssertFalse(playback.hasPendingResume)
        XCTAssertEqual(playback.position, position, accuracy: 1e-9)
        XCTAssertFalse(engine.isStaged)
        XCTAssertNil(engine.transport)
        // Past the end of the coast, with the monitor's interval really elapsed.
        clock.now += 10
        try await Task.sleep(for: RollPlayback.monitorInterval * 3)
        playback.tick()
        XCTAssertEqual(engine.seeks, [], "A released engine is left alone")
        XCTAssertFalse(engine.isPlaying)
        XCTAssertEqual(playback.position, position, accuracy: 1e-9)
    }

    func testLeavingWhileScrubbingAbandonsTheScrub() {
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 3)
        playback.release()
        engine.seeks = []
        playback.endScrub(velocity: 5) // the gesture is cancelled after the player has gone
        XCTAssertFalse(playback.isMoving)
        XCTAssertFalse(engine.isPlaying)
        XCTAssertEqual(engine.seeks, [])
        XCTAssertEqual(playback.position, 3)
    }

    func testComingBackStagesAgainAtTheSamePosition() {
        let transcription = transcription()
        playback.stage(transcription, on: engine)
        playback.play()
        engine.advance(4)
        playback.release()
        XCTAssertEqual(playback.position, 4, accuracy: 1e-9, "Where it was when the player went away")

        playback.stage(transcription, on: engine)
        XCTAssertTrue(engine.isStaged)
        XCTAssertTrue(engine.transport === playback)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 4, accuracy: 1e-9)
        XCTAssertEqual(engine.playbackPosition, 4, accuracy: 1e-9)
        playback.play()
        engine.advance(1)
        XCTAssertEqual(playback.position, 5, accuracy: 1e-9)

        // Appearing again with the audio still staged changes nothing.
        let generation = playback.loadGeneration
        playback.stage(transcription, on: engine)
        XCTAssertTrue(playback.isPlaying)
        XCTAssertEqual(playback.loadGeneration, generation)

        // Another transcription starts from the top.
        playback.stage(self.transcription(), on: engine)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 0)
    }

    func testAPlayerThatLostTheEngineLeavesItToTheNewOne() throws {
        // The old player coasts, and would resume afterwards, as the new one stages.
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 2)
        playback.endScrub(velocity: 4)
        let clock = clock!
        let new = RollPlayback(now: { clock.now })
        new.stage(transcription(), on: engine)
        XCTAssertTrue(engine.transport === new)
        XCTAssertTrue(engine.isStaged)
        XCTAssertFalse(engine.isActive, "Nothing plays now, so other apps' audio may go on")
        XCTAssertFalse(playback.isMoving)
        XCTAssertFalse(playback.hasPendingResume)

        new.seek(to: 6)
        new.play()
        engine.seeks = []
        clock.now += 10
        playback.tick()
        playback.seek(to: 1)
        playback.pause()
        playback.play()
        XCTAssertFalse(playback.isPlaying, "It has nothing to play on")
        playback.release()
        XCTAssertTrue(engine.isPlaying, "The new player goes on")
        XCTAssertTrue(engine.isStaged)
        XCTAssertTrue(engine.transport === new)
        XCTAssertEqual(engine.seeks, [])
        engine.advance(1)
        XCTAssertEqual(new.position, 7, accuracy: 1e-9)
    }

    func testAFailureToStageIsPublishedAndComingBackTriesAgain() {
        let transcription = transcription()
        engine.stageError = StageFailure()
        playback.stage(transcription, on: engine)
        XCTAssertNotNil(playback.playbackError)
        XCTAssertTrue(playback.model.notes.isEmpty)
        playback.playbackError = nil
        engine.stageError = nil // the player still has the engine, with nothing staged
        playback.stage(transcription, on: engine)
        XCTAssertNil(playback.playbackError)
        XCTAssertTrue(engine.isStaged)
        XCTAssertEqual(playback.model.notes.count, 1)
    }

    func testNoteNavigationVisitsNotesInOrder() {
        let model = RollModel(notes: [note(1, 2, 60), note(1, 2, 64), note(3, 4, 67)], pedals: [], duration: 6)
        XCTAssertEqual(RollNoteNavigation.next(in: model, current: nil, position: 0), 0)
        XCTAssertEqual(RollNoteNavigation.next(in: model, current: 0, position: 1), 1, "Chord notes are visited one by one")
        XCTAssertEqual(RollNoteNavigation.next(in: model, current: 1, position: 1), 2)
        XCTAssertNil(RollNoteNavigation.next(in: model, current: 2, position: 3))
        XCTAssertEqual(RollNoteNavigation.previous(in: model, current: nil, position: 3.5), 2, "From between notes: the last one before")
        XCTAssertEqual(RollNoteNavigation.previous(in: model, current: 2, position: 3), 1)
        XCTAssertNil(RollNoteNavigation.previous(in: model, current: 0, position: 1))
        XCTAssertNil(RollNoteNavigation.previous(in: model, current: nil, position: 0.5))
        XCTAssertEqual(RollNoteNavigation.validated(1, in: model, position: 1, isPlaying: false), 1)
        XCTAssertNil(RollNoteNavigation.validated(1, in: model, position: 2.5, isPlaying: false), "The roll moved away")
        XCTAssertNil(RollNoteNavigation.validated(1, in: model, position: 1, isPlaying: true))
        XCTAssertTrue(model.notes[0].spokenDescription.hasPrefix("C4, mezzo forte, possibly "), model.notes[0].spokenDescription)
    }

    func testFirstDynamicIndexIsABinarySearch() {
        var notes: [TranscribedNote] = []
        for block in 0..<10 {
            let velocity = block % 2 == 0 ? 40 : 110
            notes.append(note(Double(block) * 2, Double(block) * 2 + 1, 60, velocity))
            notes.append(note(Double(block) * 2 + 0.5, Double(block) * 2 + 1, 64, velocity))
        }
        let model = RollModel(notes: notes, pedals: [], duration: 20)
        XCTAssertGreaterThan(model.dynamics.count, 4)
        for time in stride(from: -1.0, through: 21, by: 0.37) {
            let expected = model.dynamics.firstIndex { $0.time >= time } ?? model.dynamics.count
            XCTAssertEqual(model.firstDynamicIndex(atOrAfter: time), expected, "time \(time)")
        }
    }
}

// MARK: - ••• menu

/// The ••• menu is rebuilt only when something it shows changes: a `Menu` whose content is
/// invalidated while it is open (the transport bar redraws ~10x a second during playback) drops taps.
@MainActor
final class TransportMoreMenuTests: XCTestCase {
    private func menu(_ playback: RollPlayback, design: any RollDesign, audio: AudioSelector = .midi,
                      selected: RollDesignID = .waterfall) -> TransportMoreMenu {
        TransportMoreMenu(
            model: .init(inlineAudio: false, isSlim: false, sections: design.accessorySections,
                         audioSelection: audio, designSelection: selected),
            setAudio: { _ in }, setDesign: { _ in }, selectOption: { _, _ in }
        )
    }

    func testMenuIsUnchangedWhileOnlyThePlaybackPositionAdvances() throws {
        let engine = FakePlaybackEngine()
        let clock = TestClock()
        let playback = RollPlayback(now: { clock.now })
        try playback.load(Transcription(audioFileUrl: dummyURL, notes: [note(1, 2, 60), note(3, 4, 64)]), on: engine)
        let designs: [any RollDesign] = [WaterfallDesign(playback: playback), EditorDesign(playback: playback), RibbonDesign(playback: playback)]
        playback.play()
        for design in designs {
            let before = menu(playback, design: design, selected: design.id)
            let positionBefore = playback.position
            engine.advance(1.5)
            clock.now += 1.5
            XCTAssertNotEqual(playback.position, positionBefore)
            let after = menu(playback, design: design, selected: design.id)
            XCTAssertTrue(before == after, "\(design.id) menu changed with the position")
        }
    }

    func testMenuChangesWhenWhatItShowsChanges() throws {
        let engine = FakePlaybackEngine()
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: dummyURL, notes: [note(1, 2, 60)]), on: engine)
        let waterfall = WaterfallDesign(playback: playback)
        let base = menu(playback, design: waterfall)
        XCTAssertFalse(base == menu(playback, design: waterfall, audio: .mix))
        XCTAssertFalse(base == menu(playback, design: waterfall, selected: .editor))
        waterfall.setRangeMode(.all)
        XCTAssertFalse(base == menu(playback, design: waterfall), "The checked Keys option is part of the menu")
    }
}
