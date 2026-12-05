//
//  ModelledPianoTests.swift
//  PianoTranscriberTests
//
//  EXPERIMENT: the physically modelled piano (piano_emulator/PianoEmulator.xcframework) as a
//  playback instrument.
//

import AVFoundation
import XCTest
@testable import PianoTranscriber

@MainActor
final class ModelledPianoTests: XCTestCase {
    private var tempDir: URL!

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ModelledPianoTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    private func readStereo(_ url: URL) throws -> (left: [Float], right: [Float], sampleRate: Double) {
        let file = try AVAudioFile(forReading: url)
        XCTAssertEqual(file.processingFormat.channelCount, 2)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let count = Int(buffer.frameLength)
        let channels = try XCTUnwrap(buffer.floatChannelData)
        return (Array(UnsafeBufferPointer(start: channels[0], count: count)),
                Array(UnsafeBufferPointer(start: channels[1], count: count)),
                file.processingFormat.sampleRate)
    }

    private func rms(_ samples: ArraySlice<Float>) -> Double {
        guard !samples.isEmpty else { return 0 }
        return (samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
    }

    /// The frequency in `range` (scanned every `step` Hz) where `window` has the most energy.
    private func strongestFrequency(in window: [Float], sampleRate: Double, range: ClosedRange<Double>, step: Double) -> Double {
        func magnitude(_ frequency: Double) -> Double {
            var re = 0.0, im = 0.0
            let w = 2 * Double.pi * frequency / sampleRate
            for (i, v) in window.enumerated() {
                re += Double(v) * cos(w * Double(i)); im += Double(v) * sin(w * Double(i))
            }
            return (re * re + im * im).squareRoot()
        }
        return stride(from: range.lowerBound, through: range.upperBound, by: step).max { magnitude($0) < magnitude($1) }!
    }

    func testRendersAudibleStereoOfTheRequestedLengthWithC4AtItsPitch() async throws {
        let url = tempDir.appendingPathComponent("c4.caf")
        let notes = [TranscribedNote(onset: 0.1, offset: 1.9, key: 60, velocity: 90)]
        let stats = try await ModelledPianoRenderer.render(notes: notes, pedals: [], duration: 2.5, to: url)
        let audio = try readStereo(url)

        XCTAssertEqual(audio.sampleRate, 48_000)
        XCTAssertEqual(audio.left.count, 120_000, "2.5 s at 48 kHz")
        XCTAssertEqual(stats.audioSeconds, 2.5, accuracy: 1e-9)
        XCTAssertGreaterThanOrEqual(stats.peakVoices, 1)
        // Silent before the strike, sounding after it, on both channels.
        XCTAssertLessThan(rms(audio.left[0..<2_400]), 1e-4)
        XCTAssertGreaterThan(rms(audio.left[9_600..<57_600]), 0.003)
        XCTAssertGreaterThan(rms(audio.right[9_600..<57_600]), 0.003)

        // One second from 0.3 s: the fundamental of C4 within a hertz of 261.63.
        let mono = zip(audio.left, audio.right).map { ($0 + $1) / 2 }
        let window = Array(mono[14_400..<62_400])
        let fundamental = strongestFrequency(in: window, sampleRate: audio.sampleRate, range: 240...285, step: 0.25)
        XCTAssertEqual(fundamental, 261.63, accuracy: 1.0)
    }

    func testRenderPlaysEveryNoteAndThePedal() async throws {
        let url = tempDir.appendingPathComponent("phrase.caf")
        // C4 E4 G4, the pedal holding them past their note-offs, then silence once it lifts.
        let notes = [
            TranscribedNote(onset: 0.1, offset: 0.3, key: 60, velocity: 80),
            TranscribedNote(onset: 0.4, offset: 0.6, key: 64, velocity: 80),
            TranscribedNote(onset: 0.7, offset: 0.9, key: 67, velocity: 80),
        ]
        let pedals = [SustainPedalEvent(onset: 0.05, offset: 2.0)]
        _ = try await ModelledPianoRenderer.render(notes: notes, pedals: pedals, duration: 3.5, to: url)
        let audio = try readStereo(url)
        XCTAssertEqual(audio.left.count, 168_000)
        let held = rms(audio.left[72_000..<91_200])   // 1.5-1.9 s: notes released, pedal down
        let released = rms(audio.left[153_600..<168_000]) // 3.2-3.5 s: pedal up for 1.2 s
        XCTAssertGreaterThan(held, 0.002, "the pedal sustains the released notes")
        XCTAssertLessThan(released, held / 10, "the dampers fall when the pedal lifts")
    }

    func testCancellingStopsTheRender() async throws {
        let url = tempDir.appendingPathComponent("cancel.caf")
        let notes = (0..<200).map { TranscribedNote(onset: Double($0) * 0.5, offset: Double($0) * 0.5 + 0.4, key: 48 + $0 % 24, velocity: 80) }
        let task = Task {
            try await ModelledPianoRenderer.render(notes: notes, pedals: [], duration: 100, to: url)
        }
        try await Task.sleep(for: .milliseconds(300))
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("the render should have been cancelled")
        } catch is CancellationError {
        }
    }

    /// Renders the 20 s reference piece (3 times over, 60 s) and prints the speed. On the
    /// simulator this is the Mac's CPU, so it only bounds what a phone can do.
    func testRenderSpeedOnTheReferencePiece() async throws {
        struct Reference: Decodable {
            struct Note: Decodable { let onset_sec: Double; let offset_sec: Double; let midi_note: Int; let midi_velocity: Int }
            struct Pedal: Decodable { let onset_sec: Double; let offset_sec: Double }
            let notes: [Note]
            let pedals: [Pedal]
        }
        let bundle = Bundle(for: Self.self)
        guard let referenceUrl = bundle.url(forResource: "reference_events", withExtension: "json", subdirectory: "Fixtures") else {
            throw XCTSkip("Fixtures/reference_events.json is not in the test bundle")
        }
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: referenceUrl))
        let pieceLength = 20.0
        var notes: [TranscribedNote] = []
        var pedals: [SustainPedalEvent] = []
        for repeatIndex in 0..<3 {
            let shift = Double(repeatIndex) * pieceLength
            notes += reference.notes.map {
                TranscribedNote(onset: $0.onset_sec + shift, offset: $0.offset_sec + shift, key: $0.midi_note, velocity: $0.midi_velocity)
            }
            pedals += reference.pedals.map { SustainPedalEvent(onset: $0.onset_sec + shift, offset: $0.offset_sec + shift) }
        }
        let url = tempDir.appendingPathComponent("reference.caf")
        let stats = try await ModelledPianoRenderer.render(notes: notes, pedals: pedals, duration: 3 * pieceLength, to: url)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        print(String(format: "[emulator] notes=%d pedals=%d audio=%.1fs setup=%.2fs render=%.2fs realtime=%.2fx peakVoices=%d file=%.1fMB",
                     notes.count, pedals.count, stats.audioSeconds, stats.setupSeconds, stats.renderSeconds,
                     stats.realtimeFactor, stats.peakVoices, Double(size) / 1_000_000))
        XCTAssertEqual(stats.audioSeconds, 60, accuracy: 1e-9)
        XCTAssertGreaterThan(stats.peakVoices, 1)
    }

    /// Once the render is ready the modelled piano is heard in place of the sampler, from the
    /// transport's position, and switching back to the sampler is immediate.
    func testModelledInstrumentReplacesTheSamplerOnceRendered() async throws {
        let audioUrl = tempDir.appendingPathComponent("silence.caf")
        do {
            let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 2, interleaved: false)!
            let file = try AVAudioFile(forWriting: audioUrl, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44100 * 3)!
            buffer.frameLength = 44100 * 3
            try file.write(from: buffer)
        }
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        audioManager.setInstrument(.modelled)
        let notes = (0..<6).map { TranscribedNote(onset: Double($0) * 0.5, offset: Double($0) * 0.5 + 0.45, key: 60 + $0, velocity: 90) }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: audioUrl, notes: notes), on: audioManager)

        // The sampler plays while the render runs.
        XCTAssertFalse(audioManager.playsModelledPiano)
        XCTAssertEqual(audioManager.sampler.volume, 1)
        let deadline = Date().addingTimeInterval(30)
        while audioManager.modelledPiano.state != .ready, Date() < deadline {
            if case .failed(let message) = audioManager.modelledPiano.state { XCTFail(message); return }
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertEqual(audioManager.modelledPiano.state, .ready)
        XCTAssertTrue(audioManager.playsModelledPiano)
        XCTAssertEqual(audioManager.sampler.volume, 0)
        XCTAssertEqual(audioManager.modelPlayer.volume, 1)

        final class Collector: @unchecked Sendable { let lock = NSLock(); var peak: Float = 0 }
        let collector = Collector()
        let tap: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            let peak = UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)).map(abs).max() ?? 0
            collector.lock.withLock { collector.peak = max(collector.peak, peak) }
        }
        playback.seek(to: 1.0)
        playback.play()
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.modelPlayer.isPlaying)
        audioManager.modelPlayer.installTap(onBus: 0, bufferSize: 4096, format: nil, block: tap)
        try await Task.sleep(for: .seconds(0.8))
        audioManager.modelPlayer.removeTap(onBus: 0)
        XCTAssertGreaterThan(collector.lock.withLock { collector.peak }, 0.01, "the modelled piano is heard")

        // Seeking while playing keeps the render playing from the new position.
        playback.seek(to: 0.5)
        XCTAssertTrue(audioManager.modelPlayer.isPlaying)
        playback.pause()
        XCTAssertFalse(audioManager.modelPlayer.isPlaying)

        audioManager.setInstrument(.sampled)
        XCTAssertFalse(audioManager.playsModelledPiano)
        XCTAssertEqual(audioManager.sampler.volume, 1)
        XCTAssertEqual(audioManager.modelPlayer.volume, 0)
    }
}
