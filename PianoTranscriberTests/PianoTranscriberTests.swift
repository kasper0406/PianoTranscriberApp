//
//  PianoTranscriberTests.swift
//  PianoTranscriberTests
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import XCTest
import AVFoundation
import SpriteKit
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

    func testPianoRollSceneHandlesZeroEventsWithoutCrashing() throws {
        let audioUrl = try makeSineWav(filename: "zero_events.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))

        try scene.setup(Transcription(audioFileUrl: audioUrl, notes: []), audioManager)
        XCTAssertEqual(scene.duration, 1.0, accuracy: 0.01)

        // Previously crashed with index-out-of-range on update(_:) when events was empty
        scene.play()
        scene.update(0.0)
        scene.update(0.1)
        scene.update(0.5)
        scene.setPlaybackTime(0.25)
        scene.update(0.6)
        scene.pause()
    }

    func testPianoRollScenePlaysAndSeeksNonEmptyEvents() throws {
        let audioUrl = try makeSineWav(filename: "with_events.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))
        let notes = [
            TranscribedNote(onset: 0.1, offset: 0.3, key: 61, velocity: 100),
            TranscribedNote(onset: 0.4, offset: 0.6, key: 65, velocity: 90)
        ]
        let pedals = [SustainPedalEvent(onset: 0.05, offset: 0.5)]

        try scene.setup(Transcription(audioFileUrl: audioUrl, notes: notes, pedals: pedals), audioManager)
        scene.play()
        scene.update(0.0)
        scene.update(0.2)
        scene.update(0.5)
        scene.setPlaybackTime(0.0)
        scene.update(0.6)
        scene.pause()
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

    func testPianoRollSceneFailedSetupClearsNotesAndScrubbingStaysSafe() throws {
        let url = try makeSineWav(filename: "scene_ok.wav", sampleRate: 44100, channels: 2, duration: 1.0)
        let audioManager = AudioManager()
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))
        try scene.setup(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 0.3, key: 60, velocity: 100)]), audioManager)

        let otherNotes = [
            TranscribedNote(onset: 0.05, offset: 0.2, key: 70, velocity: 100),
            TranscribedNote(onset: 0.4, offset: 0.6, key: 72, velocity: 100),
        ]
        let missing = tempDir.appendingPathComponent("gone.wav")
        XCTAssertThrowsError(try scene.setup(Transcription(audioFileUrl: missing, notes: otherNotes), audioManager))
        XCTAssertEqual(scene.duration, 0)
        XCTAssertFalse(scene.isPlaying)
        XCTAssertNil(audioManager.midiData)

        // Previously the new notes were adopted without rebuilding the node map → force-unwrap crash.
        scene.setEventsOnlyPlaybackTime(0.3)
        scene.setPlaybackTime(0.1)
        scene.play()
        scene.update(0.0)
        scene.update(0.2)
        scene.pause()

        // The scene recovers on the next successful setup.
        try scene.setup(Transcription(audioFileUrl: url, notes: otherNotes), audioManager)
        XCTAssertEqual(scene.duration, 1.0, accuracy: 0.01)
        scene.setEventsOnlyPlaybackTime(0.5)
        scene.setEventsOnlyPlaybackTime(0.0)
    }

    private func interruption(_ type: AVAudioSession.InterruptionType, _ options: AVAudioSession.InterruptionOptions? = nil,
                              on audioManager: AudioManager) {
        audioManager.handleAudioSessionInterruption(typeValue: type.rawValue, optionsValue: options?.rawValue)
    }

    func testInterruptionPausesSceneAndResumesBothSourcesFromThePausedPosition() throws {
        let url = try makeSineWav(filename: "interrupt.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))
        try scene.setup(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), audioManager)

        scene.setPlaybackTime(0.5)
        scene.play()
        XCTAssertTrue(scene.isPlaying)
        XCTAssertTrue(audioManager.isPlaying)

        interruption(.began, on: audioManager)
        XCTAssertFalse(scene.isPlaying, "The scene must stop advancing during the interruption")
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)
        scene.update(1.0)
        scene.update(2.0)
        XCTAssertEqual(scene.playbackTime, 0.5, accuracy: 1e-9)

        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertTrue(scene.isPlaying)
        XCTAssertTrue(audioManager.isPlaying)
        XCTAssertTrue(audioManager.sequencer.isPlaying)
        XCTAssertTrue(audioManager.player.isPlaying, "The original audio must be rescheduled and playing again")
        XCTAssertEqual(audioManager.sequencer.currentPositionInSeconds, 0.5, accuracy: 0.1)
        scene.pause()
    }

    func testInterruptionDoesNotResumePlaybackThatWasPausedOrNotAllowedToResume() throws {
        let url = try makeSineWav(filename: "interrupt_paused.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))
        try scene.setup(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), audioManager)

        // Paused by the user before the interruption.
        scene.play()
        scene.pause()
        interruption(.began, on: audioManager)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(scene.isPlaying)
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)

        // Playing, but the system does not allow resuming; a later stray .ended must not resume either.
        scene.play()
        XCTAssertTrue(scene.isPlaying)
        interruption(.began, on: audioManager)
        interruption(.ended, on: audioManager)
        XCTAssertFalse(scene.isPlaying)
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(scene.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
    }

    func testStopDropsAPendingResumeAfterInterruption() throws {
        let url = try makeSineWav(filename: "interrupt_stop.wav", sampleRate: 44100, channels: 2, duration: 2.0)
        let audioManager = AudioManager()
        try audioManager.engine.start()
        defer { audioManager.engine.stop() }
        let scene = PianoRollScene(size: CGSize(width: 400, height: 600))
        try scene.setup(Transcription(audioFileUrl: url, notes: [TranscribedNote(onset: 0.1, offset: 1.5, key: 60, velocity: 100)]), audioManager)

        scene.play()
        interruption(.began, on: audioManager)
        XCTAssertFalse(audioManager.isPlaying)

        // The player screen goes away during the interruption: nothing may resume afterwards,
        // even while the scene is still registered as the transport.
        scene.pause()
        audioManager.stop()
        interruption(.ended, .shouldResume, on: audioManager)
        XCTAssertFalse(audioManager.isPlaying)
        XCTAssertFalse(audioManager.sequencer.isPlaying)
        XCTAssertFalse(audioManager.player.isPlaying)
        XCTAssertFalse(scene.isPlaying)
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
}
