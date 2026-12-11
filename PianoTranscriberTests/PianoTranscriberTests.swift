//
//  PianoTranscriberTests.swift
//  PianoTranscriberTests
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import XCTest
import AVFoundation
@testable import PianoTranscriber

@MainActor
final class PianoTranscriberTests: XCTestCase {

    private var tempDir: URL!

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PianoTranscriberTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    private func makeSineWav(
        filename: String,
        sampleRate: Double,
        channels: AVAudioChannelCount,
        frequency: Double = 440.0,
        duration: Double = 0.5
    ) throws -> URL {
        let url = tempDir.appendingPathComponent(filename)
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: channels,
            interleaved: false
        )!
        let frameCount = AVAudioFrameCount(sampleRate * duration)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount

        for channel in 0..<Int(channels) {
            let samples = buffer.floatChannelData![channel]
            for frame in 0..<Int(frameCount) {
                samples[frame] = Float(0.5 * sin(2.0 * Double.pi * frequency * Double(frame) / sampleRate))
            }
        }

        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: channels,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        let file = try AVAudioFile(
            forWriting: url,
            settings: settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try file.write(from: buffer)
        return url
    }

    private func estimateFrequency(samples: [Float], sampleRate: Double) -> Double {
        let start = samples.count / 4
        let end = (samples.count * 3) / 4
        var crossings: [Int] = []
        for i in start..<(end - 1) {
            if samples[i] <= 0 && samples[i + 1] > 0 {
                crossings.append(i)
            }
        }
        guard crossings.count >= 2 else { return 0 }
        let cycles = Double(crossings.count - 1)
        let elapsedSamples = Double(crossings.last! - crossings.first!)
        return cycles * sampleRate / elapsedSamples
    }

    func testRollPlaybackHandlesZeroEventsWithoutCrashing() throws {
        let audioUrl = try makeSineWav(filename: "zero_events.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let playback = RollPlayback()

        try playback.load(Transcription(audioFileUrl: audioUrl, notes: []), on: audioManager)
        XCTAssertEqual(playback.duration, 1.0, accuracy: 0.01)
        XCTAssertTrue(playback.model.notes.isEmpty)

        playback.play()
        _ = playback.position
        playback.tick()
        playback.seek(to: 0.25)
        playback.tick()
        playback.pause()
        XCTAssertEqual(playback.position, 0.25, accuracy: 0.1)
    }

    func testRollPlaybackPlaysAndSeeksNonEmptyEvents() throws {
        let audioUrl = try makeSineWav(filename: "with_events.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let playback = RollPlayback()
        let notes = [
            TranscribedNote(onset: 0.1, offset: 0.3, key: 61, velocity: 100),
            TranscribedNote(onset: 0.4, offset: 0.6, key: 65, velocity: 90)
        ]
        let pedals = [SustainPedalEvent(onset: 0.05, offset: 0.5)]

        try playback.load(Transcription(audioFileUrl: audioUrl, notes: notes, pedals: pedals), on: audioManager)
        XCTAssertEqual(playback.model.notes.count, 2)
        playback.play()
        playback.tick()
        playback.seek(to: 0.0)
        playback.tick()
        playback.pause()
        XCTAssertFalse(playback.isPlaying)
    }

    /// End to end through the player's audio path (MIDI file → sequencer → modelled piano): since
    /// v0.5.0 notes end at the key release, so a note under the sustain pedal must keep sounding
    /// after its note-off, and stop without the pedal or once the pedal has lifted. Plays in real
    /// time and records the piano's output 0.5–0.9 s after the key comes up.
    func testPlaybackSustainsReleasedNotesWithThePedal() async throws {
        let silence = try makeSineWav(filename: "silence.wav", sampleRate: 44100, channels: 2, frequency: 0, duration: 2.5)
        let notes = [TranscribedNote(onset: 0.2, offset: 0.4, key: 60, velocity: 100)]

        final class TapRecorder: @unchecked Sendable {
            private let lock = NSLock()
            private var recording = false
            private var samples: [Float] = []
            func setRecording(_ on: Bool) { lock.lock(); recording = on; lock.unlock() }
            func append(_ buffer: AVAudioPCMBuffer) {
                lock.lock()
                defer { lock.unlock() }
                guard recording, let data = buffer.floatChannelData else { return }
                samples.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
            }
            var level: (rms: Float, count: Int) {
                lock.lock()
                defer { lock.unlock() }
                let rms = samples.isEmpty ? 0 : sqrt(samples.reduce(0) { $0 + $1 * $1 } / Float(samples.count))
                return (rms, samples.count)
            }
        }

        func levelAfterKeyRelease(pedals: [SustainPedalEvent]) async throws -> (rms: Float, count: Int) {
            let audioManager = AudioManager()
            defer { audioManager.releaseResources() }
            try audioManager.stage(Transcription(audioFileUrl: silence, notes: notes, pedals: pedals))
            let recorder = TapRecorder()
            // What is heard: the output bus, where the piano is raised to the app's level (the
            // engine itself plays 15 dB lower, at its calibrated level).
            let bus = audioManager.limiter
            // @Sendable: the tap runs on an audio thread, so it must not inherit the test's main actor.
            bus.installTap(onBus: 0, bufferSize: 1024, format: bus.outputFormat(forBus: 0)) { @Sendable buffer, _ in
                recorder.append(buffer)
            }
            defer { bus.removeTap(onBus: 0) }
            try audioManager.play()
            func wait(until position: Double) async throws {
                let deadline = Date().addingTimeInterval(5)
                while audioManager.playbackPosition < position {
                    guard Date() < deadline else { throw XCTSkip("playback did not advance in real time") }
                    try await Task.sleep(for: .milliseconds(5))
                }
            }
            try await wait(until: 0.9)
            recorder.setRecording(true)
            try await wait(until: 1.3)
            recorder.setRecording(false)
            audioManager.pause()
            return recorder.level
        }

        let sustained = try await levelAfterKeyRelease(pedals: [SustainPedalEvent(onset: 0.1, offset: 2.0)])
        let released = try await levelAfterKeyRelease(pedals: [])
        let lifted = try await levelAfterKeyRelease(pedals: [SustainPedalEvent(onset: 0.1, offset: 0.6)])
        print(String(format: "[playback] piano RMS out of the bus 0.5-0.9 s after the key release: pedal held %.5f (%d samples), no pedal %.5f (%d samples), pedal lifted 0.2 s after the key %.5f (%d samples)",
                     sustained.rms, sustained.count, released.rms, released.count, lifted.rms, lifted.count))
        // At least 0.1 s of audio each, at the piano's and the bus's rate (the sampler's was 44.1 kHz).
        let minimumSamples = Int(0.1 * ModelledPianoUnit.sampleRate)
        XCTAssertGreaterThan(sustained.count, minimumSamples)
        XCTAssertGreaterThan(released.count, minimumSamples)
        XCTAssertGreaterThan(lifted.count, minimumSamples)
        XCTAssertGreaterThan(sustained.rms, 0.005, "the pedal must keep the released note sounding")
        XCTAssertGreaterThan(sustained.rms, 4 * released.rms)
        XCTAssertGreaterThan(sustained.rms, 4 * lifted.rms, "the note must stop when the pedal lifts, not ring to some later end")
    }

    func testResamplerSurfacesConversionError() throws {
        let inputFormat = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 2)!
        let outputFormat = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 2)!
        let converter = try XCTUnwrap(AVAudioConverter(from: inputFormat, to: outputFormat))

        let mismatchedFormat = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
        let mismatchedBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: mismatchedFormat, frameCapacity: 256))
        mismatchedBuffer.frameLength = 256

        var provided = false
        let nextInput = { () -> AVAudioPCMBuffer? in
            defer { provided = true }
            return provided ? nil : mismatchedBuffer
        }
        XCTAssertThrowsError(try AudioLoader.convert(using: converter, nextInput: nextInput, consume: { _ in })) { error in
            guard case TranscriptionError.resamplingFailed(let underlyingError) = error else {
                XCTFail("Expected TranscriptionError.resamplingFailed, got \(error)")
                return
            }
            XCTAssertNotNil(underlyingError, "Expected underlying NSError from AVAudioConverter to be surfaced")
        }
    }

    func testExtractSamplesMono48kHzAndStereo44_1kHz() throws {
        let mono48Url = try makeSineWav(filename: "mono48.wav", sampleRate: 48000, channels: 1, duration: 0.5)
        let stereo44Url = try makeSineWav(filename: "stereo44.wav", sampleRate: 44100, channels: 2, duration: 0.5)

        let mono = try AudioLoader.load(url: mono48Url, sampleRate: 16000)
        XCTAssertNil(mono.right, "Mono input is duplicated to both model channels")
        XCTAssertEqual(Double(mono.sampleCount), 8000.0, accuracy: 128.0)
        XCTAssertGreaterThan(mono.left.map(abs).max() ?? 0, 0.1)

        let stereo = try AudioLoader.load(url: stereo44Url, sampleRate: 16000)
        let stereoR = try XCTUnwrap(stereo.right)
        XCTAssertEqual(stereo.left.count, stereoR.count)
        XCTAssertEqual(Double(stereo.sampleCount), 8000.0, accuracy: 128.0)
        XCTAssertGreaterThan(stereo.left.map(abs).max() ?? 0, 0.1)
    }

    func testAudioManagerStagesMono48kHzAndStereo44_1kHzFiles() throws {
        let mono48Url = try makeSineWav(filename: "stage_mono48.wav", sampleRate: 48000, channels: 1, duration: 0.5)
        let stereo44Url = try makeSineWav(filename: "stage_stereo44.wav", sampleRate: 44100, channels: 2, duration: 0.5)

        let audioManager = AudioManager()

        try audioManager.stage(Transcription(audioFileUrl: mono48Url, notes: []))
        XCTAssertEqual(audioManager.originalAudioDuration, 0.5, accuracy: 0.01)

        try audioManager.stage(Transcription(audioFileUrl: stereo44Url, notes: []))
        XCTAssertEqual(audioManager.originalAudioDuration, 0.5, accuracy: 0.01)
    }

    func testPlayerNodeSegmentHandlesMono48kHzAndStereo48kHzAtCorrectPitch() throws {
        let mono48Url = try makeSineWav(filename: "render_mono48.wav", sampleRate: 48000, channels: 1, frequency: 440.0, duration: 1.0)
        let stereo48Url = try makeSineWav(filename: "render_stereo48.wav", sampleRate: 48000, channels: 2, frequency: 440.0, duration: 1.0)
        let stereo44Url = try makeSineWav(filename: "render_stereo44.wav", sampleRate: 44100, channels: 2, frequency: 440.0, duration: 1.0)

        let playerFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 2, interleaved: false)!

        for url in [mono48Url, stereo48Url, stereo44Url] {
            let engine = AVAudioEngine()
            let player = AVAudioPlayerNode()
            try engine.enableManualRenderingMode(.offline, format: playerFormat, maximumFrameCount: 4096)
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: playerFormat)
            engine.connect(engine.mainMixerNode, to: engine.outputNode, format: playerFormat)
            try engine.start()

            let file = try AVAudioFile(forReading: url)
            player.scheduleSegment(file, startingFrame: 0, frameCount: AVAudioFrameCount(file.length), at: nil)
            player.play()

            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 4096))
            var leftSamples: [Float] = []
            var rightSamples: [Float] = []
            while engine.manualRenderingSampleTime < AVAudioFramePosition(44100) {
                let status = try engine.renderOffline(4096, to: buffer)
                XCTAssertEqual(status, .success)
                let leftPtr = buffer.floatChannelData![0]
                let rightPtr = buffer.floatChannelData![1]
                for i in 0..<Int(buffer.frameLength) {
                    leftSamples.append(leftPtr[i])
                    rightSamples.append(rightPtr[i])
                }
            }
            engine.stop()

            XCTAssertGreaterThan(leftSamples.map(abs).max() ?? 0, 0.3, "Expected audible left channel for \(url.lastPathComponent)")
            XCTAssertGreaterThan(rightSamples.map(abs).max() ?? 0, 0.3, "Expected audible right channel for \(url.lastPathComponent)")

            let measuredFreq = estimateFrequency(samples: leftSamples, sampleRate: 44100)
            XCTAssertEqual(measuredFreq, 440.0, accuracy: 5.0, "Expected 440 Hz pitch for \(url.lastPathComponent), got \(measuredFreq) Hz")
        }
    }

    func testAudioManagerSeekWhilePlayingReplacesScheduledAudio() throws {
        // 0-1 s at 440 Hz, 1-2 s at 880 Hz
        let sampleRate = 48000.0
        let url = tempDir.appendingPathComponent("seek.wav")
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 2, interleaved: false)!
        let frameCount = AVAudioFrameCount(sampleRate * 2.0)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount
        var phase = 0.0
        for frame in 0..<Int(frameCount) {
            phase += 2.0 * Double.pi * (frame < Int(frameCount) / 2 ? 440.0 : 880.0) / sampleRate
            for channel in 0..<2 {
                buffer.floatChannelData![channel][frame] = Float(0.5 * sin(phase))
            }
        }
        do {
            // Scoped so the writer is closed (header finalized) before the file is read back
            let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }

        let audioManager = AudioManager()
        // Stage before switching to offline rendering (AVAudioSequencer cannot be prepared in that mode)
        try audioManager.stage(Transcription(audioFileUrl: url, notes: []))
        audioManager.selectAudio(.original)
        let engine = audioManager.engine
        let renderFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 2, interleaved: false)!
        try engine.enableManualRenderingMode(.offline, format: renderFormat, maximumFrameCount: 4096)
        try engine.start()
        audioManager.setPlaybackTime(0.0)
        audioManager.player.play()

        let renderBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 4096))
        func render(seconds: Double) throws -> [Float] {
            var samples: [Float] = []
            let target = engine.manualRenderingSampleTime + AVAudioFramePosition(44100 * seconds)
            while engine.manualRenderingSampleTime < target {
                XCTAssertEqual(try engine.renderOffline(4096, to: renderBuffer), .success)
                samples.append(contentsOf: UnsafeBufferPointer(start: renderBuffer.floatChannelData![0], count: Int(renderBuffer.frameLength)))
            }
            return samples
        }

        let beforeSeek = try render(seconds: 0.4)
        XCTAssertEqual(estimateFrequency(samples: beforeSeek, sampleRate: 44100), 440.0, accuracy: 5.0)

        // Seeking while playing must jump the original audio, not queue it after the current segment
        audioManager.setPlaybackTime(1.2)
        let afterSeek = try render(seconds: 0.4)
        XCTAssertEqual(estimateFrequency(samples: afterSeek, sampleRate: 44100), 880.0, accuracy: 10.0)

        // Seeking past the end must not crash or schedule an invalid segment
        audioManager.setPlaybackTime(5.0)
        _ = try render(seconds: 0.1)
        engine.stop()
    }

    // MARK: - Transport through the output bus, offline

    /// A 48 kHz stereo recording: 440 Hz until `switchAt`, then 880 Hz, at amplitude 0.5, phase continuous.
    private func makeTwoToneWav(_ filename: String, duration: Double, switchAt: Double) throws -> URL {
        let rate = 48000.0
        let url = tempDir.appendingPathComponent(filename)
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 2, interleaved: false)!
        let count = AVAudioFrameCount(rate * duration)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count)!
        buffer.frameLength = count
        var phase = 0.0
        for frame in 0..<Int(count) {
            phase += 2 * Double.pi * (Double(frame) < rate * switchAt ? 440 : 880) / rate
            buffer.floatChannelData![0][frame] = Float(0.5 * sin(phase))
            buffer.floatChannelData![1][frame] = Float(0.5 * sin(phase))
        }
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }
        return url
    }

    /// `audioManager`'s engine switched to offline rendering at the bus's 48 kHz in 512-frame
    /// buffers, and a function that renders the next `seconds` of its output (left channel).
    private func renderOffline(_ audioManager: AudioManager) throws -> (Double) throws -> [Float] {
        let engine = audioManager.engine
        let format = AVAudioFormat(standardFormatWithSampleRate: audioManager.busRate, channels: 2)!
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 512)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 512))
        return { seconds in
            var samples: [Float] = []
            let target = engine.manualRenderingSampleTime + AVAudioFramePosition(48000 * seconds)
            while engine.manualRenderingSampleTime < target {
                XCTAssertEqual(try engine.renderOffline(512, to: buffer), .success)
                samples += UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
            }
            return samples
        }
    }

    /// Amplitude of the `frequency` component of `samples` (a Hann-windowed DFT bin).
    private func amplitude(of frequency: Double, in samples: ArraySlice<Float>) -> Double {
        var re = 0.0, im = 0.0, weight = 0.0
        let n = samples.count
        for (i, value) in samples.enumerated() {
            let window = 0.5 - 0.5 * cos(2 * .pi * Double(i) / Double(n))
            let phase = 2 * .pi * frequency * Double(i) / 48000
            re += window * Double(value) * cos(phase)
            im += window * Double(value) * sin(phase)
            weight += window
        }
        return 2 * (re * re + im * im).squareRoot() / weight
    }

    private func largestStep(_ samples: ArraySlice<Float>) -> Float {
        zip(samples.dropFirst(), samples).map { abs($0 - $1) }.max() ?? 0
    }

    /// A seek while playing, heard as the original alone and as the mix, rendered offline through
    /// the app's graph: the first buffers after it hold nothing of the old position (the recording's
    /// 440 Hz, the piano's B-flat 3 at 233 Hz under the pedal) once the bus's 148-frame fade-out has
    /// played, the new position (880 Hz) starts right after, and nothing steps more than the
    /// playing did before (a click would step by up to the full amplitude: 0.5 in the original,
    /// 0.3 plus the piano in the mix).
    func testASeekWhilePlayingLeavesNoStaleTailAndNoClick() throws {
        for mode in [AudioSelector.original, .mix] {
            let url = try makeTwoToneWav("seek-\(mode).wav", duration: 3, switchAt: 1)
            let audioManager = AudioManager()
            defer { audioManager.releaseResources() }
            // A soft B-flat: none of its partials at the recording's 440 or 880 Hz, and the mix stays under the ceiling.
            let notes = [TranscribedNote(onset: 0.05, offset: 0.9, key: 58, velocity: 50)]
            try audioManager.stage(Transcription(audioFileUrl: url, notes: notes, pedals: [SustainPedalEvent(onset: 0, offset: 1)]))
            audioManager.selectAudio(mode)
            let render = try renderOffline(audioManager)
            try audioManager.play()
            let before = try render(0.6)
            let volume = mode == .original ? 0.5 : 0.3
            XCTAssertEqual(amplitude(of: 440, in: before[12000...]), volume, accuracy: volume * 0.02, "\(mode): the recording plays at its level")
            if mode == .mix {
                XCTAssertGreaterThan(amplitude(of: 233.08, in: before[12000...]), 0.002, "the piano is heard in the mix")
            }

            audioManager.setPlaybackTime(1.5)
            let after = try render(0.3)
            let latency = 148
            let fresh = after[(2 * latency + 100)..<(2 * latency + 100 + 8192)]
            XCTAssertEqual(amplitude(of: 880, in: fresh), volume, accuracy: volume * 0.02, "\(mode): the new position plays at once")
            XCTAssertLessThan(amplitude(of: 440, in: fresh), volume * 1e-3, "\(mode): nothing of the old position's recording")
            XCTAssertLessThan(amplitude(of: 233.08, in: fresh), volume * 1e-3, "\(mode): nothing of the old position's piano")
            let stepBefore = largestStep(before[12000...])
            let stepAfter = largestStep(after[..<4096])
            print(String(format: "[transport] seek in %@: largest step %.4f before, %.4f across the seek", "\(mode)", stepBefore, stepAfter))
            XCTAssertLessThanOrEqual(stepAfter, max(stepBefore, Float(volume * 2 * .pi * 880 / 48000)) * 1.1, "\(mode): no click")
        }
    }

    /// Loud piano, then the original alone: the bus carries no gain reduction over the change; the
    /// recording plays bit for bit as the file has it, as soon as the change's 3 ms fade-in is done.
    func testSwitchingFromLoudPianoToTheOriginalCarriesNoGainReduction() throws {
        let url = try makeTwoToneWav("switch.wav", duration: 3, switchAt: 0)
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        // Fortissimo chords across the keyboard, every 50 ms: far over the ceiling at the piano's gain.
        let notes = (0..<40).flatMap { step in
            [36, 43, 48, 55, 60, 64, 67, 72, 76, 79, 84, 88].map {
                TranscribedNote(onset: Double(step) * 0.05, offset: Double(step) * 0.05 + 0.6, key: $0, velocity: 127)
            }
        }
        try audioManager.stage(Transcription(audioFileUrl: url, notes: notes, pedals: [SustainPedalEvent(onset: 0, offset: 3)]))
        audioManager.selectAudio(.midi)
        let render = try renderOffline(audioManager)
        try audioManager.play()
        _ = try render(1.0)
        XCTAssertGreaterThan(audioManager.limiterUnit.takeStatistics().maximumReductionDB, 3, "the piano is limited")

        audioManager.selectAudio(.original)
        // The first buffer fades out what the bus had committed of the loud piano, limited as it was.
        let fadeOut = try render(512 / 48000)
        _ = audioManager.limiterUnit.takeStatistics()
        // From the next frame on, nothing is limited: not while the mixer ramps the recording in
        // (the piano is gone at once, its volume set in its unit), and not after.
        let after = fadeOut + (try render(0.5 - 512 / 48000))
        let later = try render(0.5)
        XCTAssertEqual(audioManager.limiterUnit.takeStatistics().maximumReductionDB, 0, "no gain reduction after the change")
        let envelope = stride(from: 600, to: 2400, by: 200).map { after[$0..<($0 + 200)].map(abs).max() ?? 0 }
        // (Within 1e-3: a window's largest sample of the steady tone varies by as much.)
        XCTAssertTrue(zip(envelope, envelope.dropFirst()).allSatisfy { $1 >= $0 - 1e-3 },
                      "the recording only rises while the mixer ramps it in: \(envelope)")
        XCTAssertLessThanOrEqual(after[148...].map(abs).max() ?? 1, 0.5, "never louder than the file")

        // As the file has it: find where the file is, then compare. (The bus itself is bit-transparent
        // under the ceiling, `testAQuietPassageThroughTheBusIsUnchanged`; the mixer's arithmetic
        // may round in the last bit.)
        let file = try AVAudioFile(forReading: url)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let source = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
        // The mixer ramps a changed input volume over about 25 ms (measured: the original reaches
        // its full level 1200 frames after the change): from 50 ms on, it is all there is.
        let heard = Array(after[2400...]) + later
        print(String(format: "[transport] after the switch: 880 Hz at %.4f in the first 0.1 s, %.4f in the last; peak %.4f",
                     amplitude(of: 880, in: heard[0..<4800]), amplitude(of: 880, in: heard[(heard.count - 4800)...]),
                     heard.map(abs).max() ?? 0))
        let probe = Array(heard[0..<64])
        let offset = try XCTUnwrap((0..<(source.count - heard.count)).first { start in
            (0..<64).allSatisfy { abs(source[start + $0] - probe[$0]) < 1e-4 }
        }, "the original is heard as the file has it")
        let deviation = zip(heard, source[offset..<(offset + heard.count)]).map { abs($0 - $1) }.max() ?? 0
        let exact = zip(heard, source[offset..<(offset + heard.count)]).filter { $0 == $1 }.count
        print(String(format: "[transport] original after loud piano: largest difference from the file %.2e (%d of %d samples identical)",
                     deviation, exact, heard.count))
        XCTAssertLessThanOrEqual(deviation, 1e-6, "the original is heard as the file has it, unlimited")
        XCTAssertLessThanOrEqual(largestStep(after[...]), Float(0.5 * 2 * .pi * 880 / 48000) * 1.1, "and the change does not click")
    }

    private struct SequencerContents {
        var tracks = 0
        var noteKeys: [UInt32] = []
        var controlValues: [UInt32] = []
    }

    private func contents(of sequencer: AVAudioSequencer) -> SequencerContents {
        final class Collected {
            var noteKeys: [UInt32] = []
            var controlValues: [UInt32] = []
        }
        let collected = Collected()
        for track in sequencer.tracks {
            track.enumerateEvents(in: AVBeatRange(start: 0, length: AVMusicTimeStampEndOfTrack)) { event, _, _ in
                if let note = event as? AVMIDINoteEvent {
                    collected.noteKeys.append(note.key)
                } else if let control = event as? AVMIDIControlChangeEvent {
                    collected.controlValues.append(control.value)
                }
            }
        }
        return SequencerContents(tracks: sequencer.tracks.count, noteKeys: collected.noteKeys, controlValues: collected.controlValues)
    }

    func testStagingAgainReplacesSequencedNotesAndPedal() throws {
        let url = try makeSineWav(filename: "restage.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()

        let first = Transcription(audioFileUrl: url, notes: [
            TranscribedNote(onset: 0.1, offset: 0.3, key: 60, velocity: 100),
            TranscribedNote(onset: 0.2, offset: 0.4, key: 62, velocity: 90),
        ], pedals: [SustainPedalEvent(onset: 0.0, offset: 0.5)])
        try audioManager.stage(first)
        var staged = contents(of: audioManager.sequencer)
        XCTAssertEqual(staged.tracks, 1)
        XCTAssertEqual(staged.noteKeys, [60, 62])
        XCTAssertEqual(staged.controlValues, [127, 0])

        let second = Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.5, offset: 0.7, key: 72, velocity: 80)])
        try audioManager.stage(second)
        staged = contents(of: audioManager.sequencer)
        XCTAssertEqual(staged.tracks, 1, "Staging must not append to the previous transcription's tracks")
        XCTAssertEqual(staged.noteKeys, [72])
        XCTAssertEqual(staged.controlValues, [], "The previous transcription's pedal must not be played")

        try audioManager.stage(second)
        XCTAssertEqual(contents(of: audioManager.sequencer).tracks, 1)
    }

    func testFailedStagingClearsThePreviousTranscription() throws {
        let url = try makeSineWav(filename: "stage_ok.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        try audioManager.stage(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 0.3, key: 60, velocity: 100)]))
        XCTAssertNotNil(audioManager.midiData)

        let missing = tempDir.appendingPathComponent("no_longer_there.wav")
        XCTAssertThrowsError(try audioManager.stage(Transcription(audioFileUrl: missing, notes: [TranscribedNote(onset: 0.2, offset: 0.4, key: 70, velocity: 100)])))

        // Nothing of the previous song may be exported or played under the new transcription.
        XCTAssertNil(audioManager.midiData)
        XCTAssertNil(audioManager.originalAudioFile)
        XCTAssertEqual(audioManager.originalAudioDuration, 0)
        XCTAssertEqual(contents(of: audioManager.sequencer).tracks, 0)
        XCTAssertThrowsError(try audioManager.exportMidiFile("no_longer_there")) { error in
            guard case AudioManagerError.nothingStaged = error else {
                XCTFail("Expected AudioManagerError.nothingStaged, got \(error)")
                return
            }
        }
    }

    func testRollPlaybackFailedLoadClearsNotesAndScrubbingStaysSafe() throws {
        let url = try makeSineWav(filename: "scene_ok.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 0.3, key: 60, velocity: 100)]), on: audioManager)

        let otherNotes = [
            TranscribedNote(onset: 0.05, offset: 0.2, key: 70, velocity: 100),
            TranscribedNote(onset: 0.4, offset: 0.6, key: 72, velocity: 100),
        ]
        let missing = tempDir.appendingPathComponent("gone.wav")
        XCTAssertThrowsError(try playback.load(Transcription(audioFileUrl: missing, notes: otherNotes), on: audioManager))
        XCTAssertEqual(playback.duration, 0)
        XCTAssertTrue(playback.model.notes.isEmpty, "Notes of a transcription that could not be staged must not be shown")
        XCTAssertFalse(playback.isPlaying)
        XCTAssertNil(audioManager.midiData)

        playback.beginScrub()
        playback.scrub(to: 0.3)
        playback.endScrub(velocity: 3)
        playback.seek(to: 0.1)
        playback.play()
        playback.tick()
        playback.pause()
        XCTAssertEqual(playback.position, 0)

        // The roll recovers on the next successful load.
        try playback.load(Transcription(audioFileUrl: url, notes: otherNotes), on: audioManager)
        XCTAssertEqual(playback.duration, 1.0, accuracy: 0.01)
        XCTAssertEqual(playback.model.notes.map(\.key), [70, 72])
        playback.seek(to: 0.5)
        playback.seek(to: 0.0)
    }

    private func interruption(_ type: AVAudioSession.InterruptionType, _ options: AVAudioSession.InterruptionOptions? = nil,
                              on audioManager: AudioManager) {
        audioManager.handleAudioSessionInterruption(typeValue: type.rawValue, optionsValue: options?.rawValue)
    }

    func testInterruptionPausesRollAndResumesBothSourcesFromThePausedPosition() throws {
        let url = try makeSineWav(filename: "interrupt.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)

        playback.seek(to: 0.5)
        playback.play()
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.isPlaying)

        interruption(.began, on: audioManager)
        XCTAssertFalse(playback.isPlaying, "The roll must stop advancing during the interruption")
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)
        let held = playback.position
        XCTAssertEqual(held, 0.5, accuracy: 0.1)
        playback.tick()
        XCTAssertEqual(playback.position, held, "The paused position is held, not derived from the stopped engine")

        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.isPlaying)
        XCTAssertTrue(audioManager.sequencer.isPlaying)
        XCTAssertTrue(audioManager.player.isPlaying, "The original audio must be rescheduled and playing again")
        XCTAssertEqual(audioManager.sequencer.currentPositionInSeconds, 0.5, accuracy: 0.1)
        playback.pause()
    }

    func testInterruptionDoesNotResumePlaybackThatWasPausedOrNotAllowedToResume() throws {
        let url = try makeSineWav(filename: "interrupt_paused.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)

        // Paused by the user before the interruption.
        playback.play()
        playback.pause()
        interruption(.began, on: audioManager)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)

        // Playing, but the system does not allow resuming; a later stray .ended must not resume either.
        playback.play()
        XCTAssertTrue(playback.isPlaying)
        interruption(.began, on: audioManager)
        interruption(.ended, on: audioManager)
        XCTAssertFalse(playback.isPlaying)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
    }

    func testInterruptionDuringAFlickCoastIsDecidedByTheInterruption() throws {
        let url = try makeSineWav(filename: "interrupt_coast.wav", sampleRate: 44100, channels: 2, duration: 4.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        final class Clock { var now: TimeInterval = 100 }
        let clock = Clock()
        let playback = RollPlayback(now: { clock.now })
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)

        // Playing, then a flick: the scrub has paused the audio and a resume is pending.
        playback.play()
        playback.beginScrub()
        playback.scrub(to: 1)
        playback.endScrub(velocity: 2)
        XCTAssertTrue(playback.isCoasting)
        XCTAssertFalse(audioManager.isPlaying)

        interruption(.began, on: audioManager)
        XCTAssertFalse(playback.isCoasting, "The coast ends when the interruption begins")
        XCTAssertFalse(playback.hasPendingResume)
        clock.now += 5
        playback.tick()
        XCTAssertFalse(playback.isPlaying, "Nothing restarts audio during the interruption")
        XCTAssertFalse(audioManager.isPlaying)

        // Without .shouldResume it stays paused…
        interruption(.ended, on: audioManager)
        XCTAssertFalse(playback.isPlaying)

        // …with it, playback resumes as it was before the flick.
        playback.play()
        playback.beginScrub()
        playback.endScrub(velocity: 2)
        interruption(.began, on: audioManager)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.isPlaying)
        playback.pause()
    }

    func testStopDropsAPendingResumeAfterInterruption() throws {
        let url = try makeSineWav(filename: "interrupt_stop.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)

        playback.play()
        interruption(.began, on: audioManager)
        XCTAssertFalse(audioManager.isPlaying)

        // The player screen goes away during the interruption: nothing may resume afterwards,
        // even while the roll is still registered as the transport.
        playback.pause()
        audioManager.stop()
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)
        XCTAssertFalse(playback.isPlaying)
    }

    func testReleaseResourcesStopsTheEngineAndPlaybackWorksAgainAfterwards() throws {
        let url = try makeSineWav(filename: "release.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let transcription = Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)])
        let audioManager = AudioManager()
        defer { audioManager.engine.stop() }
        try audioManager.setupIfNeeded()
        try audioManager.stage(transcription)
        try audioManager.play()
        XCTAssertTrue(audioManager.engine.isRunning)

        audioManager.releaseResources()
        XCTAssertFalse(audioManager.engine.isRunning)
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertNil(audioManager.originalAudioFile)
        XCTAssertNil(audioManager.midiData)

        try audioManager.setupIfNeeded()
        XCTAssertTrue(audioManager.engine.isRunning)
        try audioManager.stage(transcription)
        try audioManager.play()
        XCTAssertTrue(audioManager.isPlaying)

        // play() alone also restarts a stopped engine.
        audioManager.releaseResources()
        try audioManager.stage(transcription)
        try audioManager.play()
        XCTAssertTrue(audioManager.engine.isRunning)
        XCTAssertTrue(audioManager.isPlaying)
    }

    func testOpeningAndSeekingDoNotStartTheEngineButPlayDoes() throws {
        let url = try makeSineWav(filename: "lazy.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        defer { audioManager.releaseResources() }
        let playback = RollPlayback()

        // What the player screen does when it opens: stage only.
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)
        XCTAssertFalse(audioManager.engine.isRunning, "Opening the player must not take the audio session")
        XCTAssertEqual(audioManager.outputLatency, 0)
        playback.seek(to: 0.5)
        playback.skip(by: 0.2)
        XCTAssertFalse(audioManager.engine.isRunning, "Seeking while paused needs no engine")

        playback.play()
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.engine.isRunning, "The first Play activates and starts it")
        XCTAssertTrue(audioManager.player.isPlaying)
        XCTAssertEqual(audioManager.sequencer.currentPositionInSeconds, 0.7, accuracy: 0.1)

        playback.seek(to: 0.2)
        XCTAssertTrue(audioManager.player.isPlaying, "Seeking while playing keeps playing")

        // Back from a cover: released, restaged, and again nothing runs until Play.
        playback.pause()
        audioManager.releaseResources()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.2, offset: 0.9, key: 64, velocity: 90)]), on: audioManager)
        XCTAssertFalse(audioManager.engine.isRunning)
        playback.play()
        XCTAssertNil(playback.playbackError)
        XCTAssertTrue(audioManager.engine.isRunning)
        XCTAssertTrue(audioManager.isPlaying)
        playback.pause()
    }

    func testHeadphonesUnplugDropsAResumePendingFromAnInterruptionDuringAScrub() throws {
        let url = try makeSineWav(filename: "unplug.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.setupIfNeeded()
        defer { audioManager.engine.stop() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)

        playback.play()
        playback.beginScrub()
        XCTAssertTrue(playback.hasPendingResume)
        interruption(.began, on: audioManager)
        audioManager.handleAudioRouteChange(reasonValue: AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(playback.isPlaying, "Music must not restart on the speaker")
        XCTAssertFalse(audioManager.isPlaying)
    }

    func testEngineConfigurationChangePausesPlaybackThroughTheTransport() throws {
        let url = try makeSineWav(filename: "configchange.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.setupIfNeeded()
        defer { audioManager.engine.stop() }
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), on: audioManager)
        playback.seek(to: 0.5)
        playback.play()
        XCTAssertTrue(playback.isPlaying)

        // The route change stopped the engine underneath the player.
        audioManager.engine.stop()
        audioManager.handleEngineConfigurationChange()
        XCTAssertFalse(playback.isPlaying, "The transport must not claim to play silently")
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertTrue(audioManager.engine.isRunning, "The engine is ready again")
        XCTAssertEqual(playback.position, 0.5, accuracy: 0.2)

        playback.play()
        XCTAssertTrue(playback.isPlaying)
        XCTAssertTrue(audioManager.player.isPlaying)
        playback.pause()
    }

    func testAudioManagerStagesEmptyAudioFileWithoutException() throws {
        let url = tempDir.appendingPathComponent("empty.wav")
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 2, interleaved: false)!
        do {
            _ = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        }

        let audioManager = AudioManager()
        try audioManager.stage(Transcription(audioFileUrl: url, notes: []))
        XCTAssertEqual(audioManager.originalAudioDuration, 0.0)
        audioManager.setPlaybackTime(0.0)
    }

    /// Ratio of the energy in harmonics 2...6 to the fundamental, for ~0.5 s of the piano's
    /// output while it plays middle C through the sequencer. A piano is rich in harmonics; a
    /// sequencer that fell back to a built-in synthesiser would sound otherwise, or not at all.
    private func pianoHarmonicRatio(_ audioManager: AudioManager, audioUrl: URL) async throws -> Double {
        let note = TranscribedNote(onset: 0.0, offset: 1.5, key: 60, velocity: 100)
        try audioManager.stage(Transcription(audioFileUrl: audioUrl, notes: [note]))
        final class Collector: @unchecked Sendable { let lock = NSLock(); var samples: [Float] = [] }
        let collector = Collector()
        try audioManager.play()
        let sampleRate = audioManager.piano.outputFormat(forBus: 0).sampleRate
        // The tap runs on an audio thread, so its block must not be main-actor isolated.
        let tap: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            let samples = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
            collector.lock.withLock { collector.samples += samples }
        }
        audioManager.piano.installTap(onBus: 0, bufferSize: 4096, format: nil, block: tap)
        try await Task.sleep(for: .seconds(1.2))
        audioManager.piano.removeTap(onBus: 0)
        audioManager.pause()
        let all = collector.lock.withLock { collector.samples }
        let loud = all.firstIndex { abs($0) > 0.005 } ?? 0
        let window = Array(all.dropFirst(loud).prefix(Int(sampleRate * 0.5)))
        XCTAssertGreaterThan(window.count, Int(sampleRate * 0.3), "the piano produced too little sound")
        func magnitude(_ frequency: Double) -> Double {
            var re = 0.0, im = 0.0
            for (i, v) in window.enumerated() {
                let phase = 2 * Double.pi * frequency * Double(i) / sampleRate
                re += Double(v) * cos(phase); im += Double(v) * sin(phase)
            }
            return (re * re + im * im).squareRoot()
        }
        let fundamental = 261.63
        let harmonics = (2...6).map { magnitude(fundamental * Double($0)) }.reduce(0, +)
        return harmonics / max(magnitude(fundamental), 1e-9)
    }

    /// The piano plays through the sequencer, and again after the audio engine was stopped and
    /// started (e.g. when a second piece is opened).
    func testMidiPlaybackSoundsLikeAPianoAlsoAfterTheEngineWasReleased() async throws {
        let audioUrl = try makeSineWav(filename: "piano_tone.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        let first = try await pianoHarmonicRatio(audioManager, audioUrl: audioUrl)
        audioManager.releaseResources()
        let second = try await pianoHarmonicRatio(audioManager, audioUrl: audioUrl)
        audioManager.releaseResources()
        XCTAssertGreaterThan(first, 0.2)
        XCTAssertGreaterThan(second, 0.2)
    }
}
