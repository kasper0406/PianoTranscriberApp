//
//  TranscriptionPipelineTests.swift
//  PianoTranscriberTests
//

import XCTest
import Accelerate
import AVFoundation
import CoreML
import Synchronization
@testable import PianoTranscriber

@MainActor
extension XCTestCase {
    /// A file in the test bundle's `Fixtures` folder. They are checked in: one that is missing
    /// fails the test.
    nonisolated func fixtureURL(_ path: String) throws -> URL {
        let url = Bundle(for: TranscriptionPipelineTests.self).resourceURL?.appending(path: "Fixtures/\(path)")
        return try XCTUnwrap(url.flatMap { FileManager.default.fileExists(atPath: $0.path(percentEncoded: false)) ? $0 : nil },
                             "Fixtures/\(path) is not in the test bundle")
    }

    /// The engine for tests that need the model's real output: the app's compute units on a device.
    /// Skipped in the simulator, where nothing computes the fp16 model correctly: its GPU returns
    /// empty predictions and Core ML's CPU kernels give NaN or wrong values.
    nonisolated func modelEngine() throws -> TranscriptionEngine {
        #if targetEnvironment(simulator)
        throw XCTSkip("Needs the model's real output: run on a device (the simulator cannot compute the fp16 model)")
        #else
        return TranscriptionEngine(computeUnits: .cpuAndGPU)
        #endif
    }
}

final class TranscriptionPipelineTests: XCTestCase {

    private var tempDir: URL!

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("TranscriptionPipelineTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    // MARK: - Windowing / stitching maths

    private let modelLayout = WindowLayout(windowSamples: 80_000, overlapSamples: 8_000, framesPerWindow: 250, sampleRate: 16_000)

    func testWindowLayoutMatchesReferenceSlicing() {
        let layout = modelLayout
        XCTAssertEqual(layout.stepSamples, 72_000)
        XCTAssertEqual(layout.hopSamples, 320)
        XCTAssertEqual(layout.windowDuration, 5.0)
        XCTAssertEqual(layout.overlapDuration, 0.5)
        XCTAssertEqual(layout.secondsPerFrame, 0.02, accuracy: 1e-12)
        XCTAssertEqual((0..<4).map(layout.windowStartSample), [0, 72_000, 144_000, 216_000])
        XCTAssertEqual((0..<4).map(layout.windowStartFrame), [0, 225, 450, 675])

        // audio_to_midi_dataset.py: n_windows = max(1, ceil((n - overlap) / step))
        let windowCases: [(Int, Int)] = [(0, 1), (1, 1), (8_000, 1), (80_000, 1), (80_001, 2), (152_000, 2), (152_001, 3), (320_000, 5)]
        for (samples, expected) in windowCases {
            XCTAssertEqual(layout.numberOfWindows(totalSamples: samples), expected, "samples=\(samples)")
        }

        // infer.py compute_stitch_layout: valid_frames = max(1, round_half_up(valid_samples / 320)), 0 for empty
        let frameCases: [(Int, Int)] = [(0, 0), (1, 1), (159, 1), (160, 1), (479, 1), (480, 2), (80_000, 250), (320_000, 1000)]
        for (samples, expected) in frameCases {
            XCTAssertEqual(layout.validFrames(validSamples: samples), expected, "samples=\(samples)")
        }
    }

    func testWindowsCoverAllValidFramesAndEveryWindowHasAudio() {
        let layout = modelLayout
        for samples in stride(from: 1, to: 2_000_000, by: 7_919) {
            let windows = layout.numberOfWindows(totalSamples: samples)
            let stitchedFrames = layout.windowStartFrame(windows - 1) + layout.framesPerWindow
            XCTAssertGreaterThanOrEqual(stitchedFrames, layout.validFrames(validSamples: samples), "samples=\(samples)")
            XCTAssertLessThan(layout.windowStartSample(windows - 1), samples, "samples=\(samples)")
        }
    }

    // MARK: - Time base

    func testMidiTimeBaseSecondsToBeats() {
        let timeBase = MidiTimeBase()
        XCTAssertEqual(timeBase.beatsPerMinute, 120)
        XCTAssertEqual(timeBase.beats(fromSeconds: 1.0), 2.0)
        XCTAssertEqual(timeBase.beats(fromSeconds: 0.25), 0.5)
        XCTAssertEqual(timeBase.seconds(fromBeats: 3.0), 1.5)
        XCTAssertEqual(timeBase.ticks(fromSeconds: 1.0), 960)
        XCTAssertEqual(timeBase.ticks(fromSeconds: 0.0201), 19)
        XCTAssertEqual(timeBase.ticks(fromSeconds: -1.0), 0)
        XCTAssertEqual(timeBase.microsecondsPerQuarterNote, 500_000)

        let slow = MidiTimeBase(beatsPerMinute: 90, ticksPerQuarterNote: 960)
        XCTAssertEqual(slow.beats(fromSeconds: 2.0), 3.0, accuracy: 1e-12)
        XCTAssertEqual(slow.seconds(fromBeats: slow.beats(fromSeconds: 7.3)), 7.3, accuracy: 1e-12)
        XCTAssertEqual(slow.microsecondsPerQuarterNote, 666_667)
    }

    // MARK: - MIDI file (export + playback data)

    func testStandardMidiFileHeaderTempoVelocitiesAndSustain() throws {
        let notes = [
            TranscribedNote(onset: 0.5, offset: 1.0, key: 60, velocity: 100),
            // Re-attack of the same key before the first one ends: the first is cut at the re-attack.
            TranscribedNote(onset: 0.75, offset: 1.25, key: 60, velocity: 33),
        ]
        let pedals = [
            SustainPedalEvent(onset: 0.25, offset: 1.0),
            SustainPedalEvent(onset: 0.9, offset: 1.5), // overlaps → merged into 0.25–1.5
        ]
        let bytes = [UInt8](StandardMidiFile.data(notes: notes, pedals: pedals))

        XCTAssertEqual(Array(bytes[0..<4]), Array("MThd".utf8))
        XCTAssertEqual(Array(bytes[8..<14]), [0x00, 0x00, 0x00, 0x01, 0x01, 0xE0]) // format 0, 1 track, 480 ppq
        XCTAssertEqual(Array(bytes[14..<18]), Array("MTrk".utf8))

        let events = try parseTrack(Array(bytes[22...]))
        XCTAssertTrue(events.contains { $0.tick == 0 && $0.bytes == [0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20] }, "120 bpm tempo meta event")
        let channelEvents = events.filter { $0.bytes[0] < 0xF0 }.map { [$0.tick] + $0.bytes.map(Int.init) }
        XCTAssertEqual(channelEvents, [
            [240, 0xB0, 64, 127],  // pedal down at 0.25 s
            [480, 0x90, 60, 100],  // note on at 0.5 s with its velocity
            [720, 0x80, 60, 0],    // first note released at the re-attack (note off before note on)
            [720, 0x90, 60, 33],
            [1200, 0x80, 60, 0],   // 1.25 s
            [1440, 0xB0, 64, 0],   // pedal up at 1.5 s
        ])
        XCTAssertEqual(Array(events.last!.bytes), [0xFF, 0x2F, 0x00])

        XCTAssertEqual(StandardMidiFile.variableLengthQuantity(0), [0x00])
        XCTAssertEqual(StandardMidiFile.variableLengthQuantity(127), [0x7F])
        XCTAssertEqual(StandardMidiFile.variableLengthQuantity(128), [0x81, 0x00])
        XCTAssertEqual(StandardMidiFile.variableLengthQuantity(0x3FFF), [0xFF, 0x7F])
    }

    /// Two attacks of a key on the same tick are written as one, which ends at the next attack of
    /// the key: the first one's own end would otherwise release that next note early.
    func testStandardMidiFileEndsADuplicateAttackAtTheNextOne() throws {
        let notes = [
            TranscribedNote(onset: 0.125, offset: 0.75, key: 60, velocity: 100),
            TranscribedNote(onset: 0.125, offset: 0.25, key: 60, velocity: 80),
            TranscribedNote(onset: 0.5, offset: 1.0, key: 60, velocity: 60),
        ]
        let bytes = [UInt8](StandardMidiFile.data(notes: notes, pedals: []))
        let events = try parseTrack(Array(bytes[22...])).filter { $0.bytes[0] < 0xF0 }.map { [$0.tick] + $0.bytes.map(Int.init) }
        XCTAssertEqual(events, [
            [120, 0x90, 60, 100],
            [480, 0x80, 60, 0],
            [480, 0x90, 60, 60],
            [960, 0x80, 60, 0],
        ])
    }

    func testSequencerPlaysMidiAtSecondsConvertedToBeats() throws {
        let notes = [
            TranscribedNote(onset: 0.5, offset: 1.25, key: 60, velocity: 100),
            TranscribedNote(onset: 1.5, offset: 2.0, key: 64, velocity: 23),
        ]
        let pedals = [SustainPedalEvent(onset: 0.25, offset: 1.75)]
        let data = StandardMidiFile.data(notes: notes, pedals: pedals)

        let engine = AVAudioEngine()
        let sampler = AVAudioUnitSampler()
        engine.attach(sampler)
        engine.connect(sampler, to: engine.mainMixerNode, format: nil)
        let sequencer = AVAudioSequencer(audioEngine: engine)
        try sequencer.load(from: data, options: [])
        XCTAssertEqual(sequencer.tracks.count, 1)

        final class Collected {
            var notes: [(beat: Double, key: UInt32, velocity: UInt32, duration: Double)] = []
            var controls: [(beat: Double, controller: UInt32, value: UInt32)] = []
        }
        let collected = Collected()
        sequencer.tracks[0].enumerateEvents(in: AVBeatRange(start: 0, length: AVMusicTimeStampEndOfTrack)) { event, timeStamp, _ in
            if let note = event as? AVMIDINoteEvent {
                collected.notes.append((timeStamp.pointee, note.key, note.velocity, note.duration))
            } else if let control = event as? AVMIDIControlChangeEvent {
                collected.controls.append((timeStamp.pointee, UInt32(control.messageType.rawValue), control.value))
            }
        }

        let timeBase = MidiTimeBase()
        XCTAssertEqual(collected.notes.count, 2)
        for (event, note) in zip(collected.notes, notes) {
            XCTAssertEqual(event.beat, timeBase.beats(fromSeconds: note.onset), accuracy: 1e-6)
            XCTAssertEqual(event.duration, timeBase.beats(fromSeconds: note.duration), accuracy: 1e-6)
            XCTAssertEqual(Int(event.key), note.key)
            XCTAssertEqual(Int(event.velocity), note.velocity)
        }
        XCTAssertEqual(collected.controls.map(\.controller), [64, 64])
        XCTAssertEqual(collected.controls.map(\.value), [127, 0])
        XCTAssertEqual(collected.controls[0].beat, 0.5, accuracy: 1e-6)
        XCTAssertEqual(collected.controls[1].beat, 3.5, accuracy: 1e-6)

        // The sequencer's own seconds ↔ beats conversion uses the tempo from the file.
        XCTAssertEqual(sequencer.seconds(forBeats: 3.0), 1.5, accuracy: 1e-6)
        XCTAssertEqual(sequencer.beats(forSeconds: 1.5), 3.0, accuracy: 1e-6)
    }

    // MARK: - Audio preprocessing (matches rust-plugins/src/python.rs normalize_stereo_samples)

    func testNormalizationGainMatchesReference() {
        // mean of squares over both channels = (9 + 16 + 0 + 0) / 4 = 6.25 → gain 1 / 2.5
        XCTAssertEqual(AudioLoader.normalizationGain(left: [3, 4], right: [0, 0]), 0.4, accuracy: 1e-12)
        // peak <= 0.05 → untouched
        XCTAssertEqual(AudioLoader.normalizationGain(left: [0.01, -0.02], right: [0.05, 0.0]), 1)
        XCTAssertEqual(AudioLoader.normalizationGain(left: [], right: []), 1)
    }

    func testLoaderDuplicatesMonoResamplesAndNormalisesToUnitRMS() throws {
        let url = try writeWav("mono48.wav", sampleRate: 48_000, channels: [sine(440, amplitude: 0.5, sampleRate: 48_000, seconds: 1.0)])
        let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
        XCTAssertNil(audio.right)
        XCTAssertEqual(Double(audio.sampleCount), 16_000, accuracy: 2)
        XCTAssertEqual(estimateFrequency(audio.left, sampleRate: 16_000), 440, accuracy: 2)

        let rms = (audio.left.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(audio.sampleCount)).squareRoot()
        XCTAssertEqual(rms * audio.gain, 1.0, accuracy: 1e-3)
        XCTAssertEqual(audio.gain, 2.0.squareRoot() / 0.5, accuracy: 0.01)
    }

    func testLoaderKeepsStereoChannelsWithoutResamplingAt16kHz() throws {
        let left = sine(220, amplitude: 0.3, sampleRate: 16_000, seconds: 0.5)
        let right = [Float](repeating: 0, count: left.count)
        let url = try writeWav("stereo16.wav", sampleRate: 16_000, channels: [left, right])
        let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
        XCTAssertEqual(audio.left, left)
        XCTAssertEqual(audio.right, right)
        let meanSquare = left.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(2 * left.count)
        XCTAssertEqual(audio.gain, 1 / meanSquare.squareRoot(), accuracy: 1e-6)
    }

    func testLoaderDownmixesMultichannelToMeanAndLeavesQuietAudioUnscaled() throws {
        let base = sine(330, amplitude: 1.0, sampleRate: 16_000, seconds: 0.25)
        let channels: [[Float]] = [0.12, 0.06, 0.0, -0.06].map { scale in base.map { $0 * Float(scale) } }
        let url = try writeWav("quad.wav", sampleRate: 16_000, channels: channels)
        let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
        XCTAssertNil(audio.right, "More than two channels are downmixed and duplicated")
        XCTAssertEqual(audio.sampleCount, base.count)
        for (mixed, original) in zip(audio.left, base) {
            XCTAssertEqual(mixed, original * 0.03, accuracy: 1e-6)
        }
        XCTAssertEqual(audio.gain, 1, "Peak 0.03 <= 0.05 → no normalisation")
    }

    func testLoaderDownmixesAndResamplesMultichannelInput() throws {
        // > 2 channels at a rate that needs resampling: AVAudioFormat cannot describe a > 2-channel
        // output without a layout, so the loader must downmix before converting.
        let base = sine(330, amplitude: 1.0, sampleRate: 48_000, seconds: 0.5)
        let channels: [[Float]] = [0.12, 0.06, 0.0, -0.06].map { scale in base.map { $0 * Float(scale) } }
        let url = try writeWav("quad48.wav", sampleRate: 48_000, channels: channels)
        let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
        XCTAssertNil(audio.right, "More than two channels are downmixed and duplicated")
        XCTAssertEqual(Double(audio.sampleCount), 8_000, accuracy: 2)
        XCTAssertEqual(estimateFrequency(audio.left, sampleRate: 16_000), 330, accuracy: 2)
        let middle = audio.left[(audio.sampleCount / 4)..<(audio.sampleCount * 3 / 4)]
        XCTAssertEqual(Double(middle.map(abs).max() ?? 0), 0.03, accuracy: 0.002, "Mean of the four channels")
        XCTAssertEqual(audio.gain, 1, "Peak 0.03 <= 0.05 → no normalisation")
    }

    func testLoaderRejectsAudioLongerThanTheLimit() throws {
        XCTAssertEqual(AudioLoader.maximumDuration, 20 * 60)
        let url = try writeWav("two_seconds.wav", sampleRate: 16_000, channels: [sine(440, amplitude: 0.5, sampleRate: 16_000, seconds: 2)])
        XCTAssertThrowsError(try AudioLoader.load(url: url, sampleRate: 16_000, maximumDuration: 1.5)) { error in
            guard case TranscriptionError.audioTooLong(let duration, let limit) = error else {
                XCTFail("Expected TranscriptionError.audioTooLong, got \(error)")
                return
            }
            XCTAssertEqual(duration, 2, accuracy: 1e-6)
            XCTAssertEqual(limit, 1.5)
        }
        XCTAssertNoThrow(try AudioLoader.load(url: url, sampleRate: 16_000, maximumDuration: 2))

        let message = TranscriptionError.audioTooLong(duration: 25 * 60 + 30, limit: AudioLoader.maximumDuration).errorDescription
        XCTAssertEqual(message, "The recording is 26 minutes long. Recordings of up to 20 minutes can be transcribed; please trim it and try again.")
    }

    /// The limit is checked only before transcribing. Transcriptions in the library from when it was
    /// an hour still score: the scorer has its own, longer bound.
    func testTranscriptionsLongerThanTheLimitStillScore() throws {
        let late = 55 * 60.0
        XCTAssertGreaterThan(late, AudioLoader.maximumDuration)
        XCTAssertNoThrow(try SheetMusicPipeline.input(from: Transcription(
            audioFileUrl: URL(filePath: "/dev/null"),
            notes: [TranscribedNote(onset: 1, offset: 2, key: 60, velocity: 64),
                    TranscribedNote(onset: late, offset: late + 1, key: 64, velocity: 64)],
            pedals: [SustainPedalEvent(onset: late, offset: late + 2)])))
    }

    func testWriteWindowAppliesGainStrideAndZeroPadding() {
        let audio = PreparedAudio(left: [3, 4, 0, 0], right: [0, 0, 0, 1], sampleRate: 16_000)
        XCTAssertEqual(audio.gain, (8.0 / 26.0).squareRoot(), accuracy: 1e-12)
        var buffer = [Float16](repeating: 99, count: 8)
        buffer.withUnsafeMutableBufferPointer { pointer in
            audio.writeWindow(channel: 1, start: 2, count: 4, to: pointer.baseAddress!, stride: 2)
        }
        let gain = Float16(audio.gain)
        XCTAssertEqual(buffer, [0, 99, gain, 99, 0, 99, 0, 99])
    }

    // MARK: - Channels into the model (v0.4.0 runs its front end on left and right separately)
    //
    // The Python pipeline (rust-plugins `load_full_audio`): mono is duplicated to both channels;
    // stereo stays left/right, also when one channel is silent; more than two channels are averaged
    // and duplicated; then one gain normalises the clip to unit RMS over both channels.

    /// A mono file and a stereo file with the same signal in both channels give the model the same
    /// input, with identical channels, including through resampling from 48 kHz.
    func testMonoAndDuplicatedStereoFilesGiveIdenticalModelInput() throws {
        let signal = pianoLikeSignal(sampleRate: 48_000, seconds: 6)
        let monoUrl = try writeWav("mono.wav", sampleRate: 48_000, channels: [signal])
        let stereoUrl = try writeWav("dual-mono.wav", sampleRate: 48_000, channels: [signal, signal])
        let mono = try AudioLoader.load(url: monoUrl, sampleRate: 16_000)
        let stereo = try AudioLoader.load(url: stereoUrl, sampleRate: 16_000)

        XCTAssertNil(mono.right)
        XCTAssertEqual(stereo.right, stereo.left)
        XCTAssertEqual(mono.left, stereo.left)
        XCTAssertEqual(mono.gain, stereo.gain)
        // Python's mono path: normalize_stereo_samples(m, m).
        XCTAssertEqual(mono.gain, AudioLoader.normalizationGain(left: mono.left, right: mono.left))

        let monoInput = modelInput(mono)
        let stereoInput = modelInput(stereo)
        XCTAssertEqual(monoInput.count, 2)
        XCTAssertEqual(stereoInput.count, monoInput.count)
        for (monoWindow, stereoWindow) in zip(monoInput, stereoInput) {
            XCTAssertEqual(monoWindow.left, monoWindow.right)
            XCTAssertEqual(monoWindow.left, stereoWindow.left)
            XCTAssertEqual(monoWindow.right, stereoWindow.right)
        }
    }

    /// Left goes to channel 0 and right to channel 1, each scaled by the one gain computed over
    /// both channels; a silent channel stays silent (it is not replaced by the other one).
    func testStereoChannelsReachTheModelSeparatelyAndInOrder() throws {
        let left = pianoLikeSignal(sampleRate: 16_000, seconds: 6)
        let right = sine(523.25, amplitude: 0.2, sampleRate: 16_000, seconds: 6)
        let silent = [Float](repeating: 0, count: left.count)
        for (name, channels) in [("stereo", [left, right]), ("left-only", [left, silent]), ("right-only", [silent, right])] {
            let url = try writeWav("\(name).wav", sampleRate: 16_000, channels: channels)
            let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
            XCTAssertEqual(audio.left, channels[0], name)
            XCTAssertEqual(audio.right, channels[1], name)
            let meanSquare = channels.joined().reduce(0.0) { $0 + Double($1) * Double($1) } / Double(2 * left.count)
            XCTAssertEqual(audio.gain, 1 / meanSquare.squareRoot(), accuracy: 1e-6 * audio.gain, name)

            for (index, window) in modelInput(audio).enumerated() {
                let start = modelLayout.windowStartSample(index)
                for (channel, expected) in [(0, channels[0]), (1, channels[1])] {
                    let input = channel == 0 ? window.left : window.right
                    let source = (0..<80_000).map { start + $0 < expected.count ? Float16(Double(expected[start + $0]) * audio.gain) : 0 }
                    XCTAssertEqual(input, source, "\(name) window \(index) channel \(channel)")
                }
            }
        }
    }

    /// The microphone path: `SystemAudioRecorder` writes 48 kHz AAC (.m4a), stereo where the
    /// built-in microphones deliver it and mono otherwise. Mono reaches the model as two identical
    /// channels with the mono normalisation; stereo as left and right, in order, with one gain over
    /// both. Either way resampled to 16 kHz and not shifted in time (the AAC encoder delay is
    /// removed by the decoder, as ffmpeg does for .m4a).
    func testMicrophoneRecordingReachesTheModelInMonoAndStereo() throws {
        let seconds = 6.0
        let sources = [pianoLikeSignal(sampleRate: 48_000, seconds: seconds), chirp(sampleRate: 48_000, seconds: seconds)]
        let references = [pianoLikeSignal(sampleRate: 16_000, seconds: seconds), chirp(sampleRate: 16_000, seconds: seconds)]
        for format in [RecordingFormat.mono, .stereo] {
            let name = "\(format)"
            let url = tempDir.appendingPathComponent("take-\(name).m4a")
            do {
                let file = try AVAudioFile(forWriting: url, settings: format.settings)
                XCTAssertEqual(file.fileFormat.channelCount, AVAudioChannelCount(format.channelCount), name)
                XCTAssertEqual(file.fileFormat.sampleRate, 48_000, name)
                let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(sources[0].count)))
                buffer.frameLength = AVAudioFrameCount(sources[0].count)
                for channel in 0..<format.channelCount {
                    for (i, sample) in sources[channel].enumerated() { buffer.floatChannelData![channel][i] = sample }
                }
                try file.write(from: buffer)
            }
            // The encoder honours the bit rate (128 kbit/s per channel), within container overhead
            // and rate control.
            let bytes = try XCTUnwrap(try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
            let expectedBytes = seconds * Double(128_000 * format.channelCount) / 8
            XCTAssertEqual(Double(bytes), expectedBytes, accuracy: 0.25 * expectedBytes, name)

            let audio = try AudioLoader.load(url: url, sampleRate: 16_000)
            XCTAssertEqual(audio.sampleRate, 16_000, name)
            XCTAssertEqual(Double(audio.sampleCount), 96_000, accuracy: 16, name)
            XCTAssertEqual(bestLag(audio.left, references[0], maximumLag: 1_000), 0, "\(name): the recording must not be shifted against the source")
            let right = audio.right ?? audio.left
            let meanSquare = (audio.left + right).reduce(0.0) { $0 + Double($1) * Double($1) } / Double(2 * audio.sampleCount)
            XCTAssertEqual(meanSquare.squareRoot() * audio.gain, 1, accuracy: 1e-6, name)

            switch format {
            case .mono:
                XCTAssertNil(audio.right, "A mono recording is duplicated, not stored twice")
                XCTAssertEqual(audio.gain, AudioLoader.normalizationGain(left: audio.left, right: audio.left))
                for window in modelInput(audio) {
                    XCTAssertEqual(window.left, window.right)
                }
            case .stereo:
                XCTAssertNotNil(audio.right, "A stereo recording keeps both channels")
                XCTAssertEqual(audio.gain, AudioLoader.normalizationGain(left: audio.left, right: right))
                XCTAssertEqual(bestLag(right, references[1], maximumLag: 1_000), 0, "The right channel must not be shifted either")
                // Left is the left source and right the right one, not swapped or mixed.
                XCTAssertGreaterThan(correlation(audio.left, references[0]), 0.95)
                XCTAssertGreaterThan(correlation(right, references[1]), 0.95)
                XCTAssertLessThan(abs(correlation(audio.left, references[1])), 0.2)
                XCTAssertLessThan(abs(correlation(right, references[0])), 0.2)
                for (index, window) in modelInput(audio).enumerated() {
                    XCTAssertNotEqual(window.left, window.right, "window \(index)")
                }
            }
        }
    }

    // MARK: - Rust decoder (C API v4)

    func testDecoderAPIVersion() throws {
        XCTAssertEqual(modelutil_api_version(), 4)
        XCTAssertNoThrow(try MidiDecoder.checkAPIVersion())
    }

    func testDecoderStitchesWindowsMapsKeysAndTrimsPaddedTail() throws {
        let layout = modelLayout
        var heads = ModelOutputHeads(numWindows: 2, framesPerWindow: 250)
        func setNote(window: Int, keyIndex: Int, frames: Range<Int>, velocity: Float16) {
            let base = window * 250 * 88
            heads.onset[base + frames.lowerBound * 88 + keyIndex] = 0.95
            for t in frames {
                heads.keyFrame[base + t * 88 + keyIndex] = 0.9
                heads.velocity[base + t * 88 + keyIndex] = velocity
            }
        }
        // Window 0, key index 39 (MIDI 60) from frame 10 (0.2 s).
        setNote(window: 0, keyIndex: 39, frames: 10..<30, velocity: 0.8)
        // Window 1 starts at stitched frame 225; local frame 100 → stitched 325 (6.5 s), key index 50 (MIDI 71).
        setNote(window: 1, keyIndex: 50, frames: 100..<120, velocity: 0.5)
        // Phantom note in the zero-padded tail (stitched 465) must be trimmed by valid_frames.
        setNote(window: 1, keyIndex: 20, frames: 240..<248, velocity: 0.5)
        // Sustain pedal in window 0 from frame 5 to frame 50.
        heads.pedal[5 * 3 + 0] = 0.95
        heads.pedal[50 * 3 + 1] = 0.95
        for t in 5..<50 { heads.pedal[t * 3 + 2] = 0.9 }

        let validSamples = 400 * 320 // 8 s of real audio
        let decoded = try MidiDecoder.decode(
            heads,
            overlap: layout.overlapDuration,
            secondsPerFrame: layout.secondsPerFrame,
            validFrames: layout.validFrames(validSamples: validSamples)
        )
        let notes = decoded.notes.sorted { $0.onset < $1.onset }
        XCTAssertEqual(notes.map(\.key), [60, 71])
        XCTAssertEqual(notes[0].onset, 0.2, accuracy: 0.021)
        XCTAssertEqual(notes[0].offset, 0.6, accuracy: 0.041)
        XCTAssertEqual(notes[0].velocity, 102) // round(0.8 * 127)
        XCTAssertEqual(notes[1].onset, 6.5, accuracy: 0.021)
        XCTAssertEqual(notes[1].velocity, 64)  // round(0.5 * 127)
        XCTAssertEqual(decoded.pedals.count, 1)
        XCTAssertEqual(decoded.pedals.first?.onset ?? -1, 0.1, accuracy: 0.021)
        XCTAssertEqual(decoded.pedals.first?.offset ?? -1, 1.0, accuracy: 0.041)
    }

    /// The calibrated finger-release preset of audio-to-midi v0.5.0, unchanged in v0.7.0 (`labels.FINGER_RELEASE_DECODE_CONFIG`).
    func testDecoderUsesTheFingerReleasePreset() throws {
        let config = MidiDecoder.fingerReleaseConfig(validFrames: 1234)
        XCTAssertEqual(config.onset_threshold, 0.40)
        XCTAssertEqual(config.offset_threshold, 0.15)
        XCTAssertEqual(config.frame_threshold, 0.30)
        XCTAssertEqual(config.min_gap_frames, 1)
        XCTAssertEqual(config.offset_confirm_frames, 0)
        XCTAssertEqual(config.offset_confirm_frame_threshold, 0, "no offset-confirmation hysteresis")
        XCTAssertEqual(config.pedal_extend_threshold, 0, "no sustain-pedal note extension")
        XCTAssertEqual(config.pedal_onset_threshold, 0.3)
        XCTAssertEqual(config.pedal_offset_threshold, 0.3)
        XCTAssertEqual(config.pedal_frame_threshold, 0.3)
        XCTAssertEqual(config.velocity_readout_mode, UInt32(VELOCITY_READOUT_PEAK))
        XCTAssertEqual(config.valid_frames, 1234)
    }

    /// The key heads decide where a note ends: a key-up peak in `key_offset` above 0.15 ends the
    /// note there although `key_frame` stays above its 0.30 threshold, and `key_frame` falling
    /// below 0.30 ends a note without a key-up peak.
    func testNotesEndAtTheKeyRelease() throws {
        var heads = ModelOutputHeads(numWindows: 1, framesPerWindow: 250)
        // MIDI 60: key down from frame 10, key-up peak (0.2) at frame 30, key_frame held at 0.8 to frame 60.
        heads.onset[10 * 88 + 39] = 0.95
        for t in 10..<60 {
            heads.keyFrame[t * 88 + 39] = 0.8
            heads.velocity[t * 88 + 39] = 0.6
        }
        heads.keyOffset[30 * 88 + 39] = 0.2
        // MIDI 64: key down from frame 100, key_frame drops to 0.25 from frame 120.
        heads.onset[100 * 88 + 43] = 0.95
        for t in 100..<140 {
            heads.keyFrame[t * 88 + 43] = t < 120 ? 0.8 : 0.25
            heads.velocity[t * 88 + 43] = 0.6
        }
        let decoded = try MidiDecoder.decode(heads, overlap: modelLayout.overlapDuration,
                                             secondsPerFrame: modelLayout.secondsPerFrame, validFrames: 250)
        XCTAssertEqual(decoded.notes.map(\.key), [60, 64])
        XCTAssertEqual(decoded.notes[0].offset, 0.6, accuracy: 0.021)
        XCTAssertEqual(decoded.notes[1].offset, 2.4, accuracy: 0.021)
    }

    // MARK: - Compute units

    func testComputeUnitsParsing() {
        XCTAssertEqual(TranscriptionEngine.parseComputeUnits("cpuAndGPU"), .cpuAndGPU)
        XCTAssertEqual(TranscriptionEngine.parseComputeUnits("cpuAndNeuralEngine"), .cpuAndNeuralEngine)
        XCTAssertEqual(TranscriptionEngine.parseComputeUnits("all"), .all)
        XCTAssertEqual(TranscriptionEngine.parseComputeUnits("cpuOnly"), .cpuOnly)
        XCTAssertEqual(TranscriptionEngine.parseComputeUnits("CPUONLY"), .cpuOnly)
        XCTAssertNil(TranscriptionEngine.parseComputeUnits("gpu"))
        XCTAssertNil(TranscriptionEngine.parseComputeUnits(nil))
    }

    /// There is no CPU fallback (Core ML's CPU kernels compute the fp16 model wrongly): a prediction
    /// that keeps failing in the foreground fails the transcription after one more attempt, both on
    /// the configured units.
    func testPredictionFailureInTheForegroundFailsTheTranscriptionAfterOneRetry() async throws {
        let audioUrl = try writeWav("sine12.wav", sampleRate: 16_000, channels: [sine(440, amplitude: 0.5, sampleRate: 16_000, seconds: 12)])
        struct Refused: Error {}
        let calls = Mutex<[MLComputeUnits]>([])
        let engine = TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { units, _ in
            calls.withLock { $0.append(units) }
            throw Refused()
        }, waitForForeground: { false })
        do {
            _ = try await engine.transcribe(audioUrl) { _ in }
            XCTFail("expected a prediction failure")
        } catch TranscriptionError.predictionFailed(let error) {
            XCTAssertTrue(error is Refused, "\(error)")
        }
        XCTAssertEqual(calls.withLock { $0 }, [.cpuAndGPU, .cpuAndGPU])
        let timings = await engine.lastTimings
        XCTAssertNil(timings)
    }

    // MARK: - Leaving the app

    /// A minute of audio (14 windows, two batches) whose windows all differ.
    private func rampUrl() throws -> URL {
        let count = 60 * 16_000
        return try writeWav("ramp.wav", sampleRate: 16_000, channels: [(0..<count).map { Float($0) / Float(count) - 0.5 }])
    }

    /// Stands in for the model: a note per window, on a key that depends on the window's audio. (The
    /// last window's note is past the end of the ramp's minute, so that gives 13.)
    /// Attempt number n (0-based) fails when `fails(n)`. Remembers which audio each attempt got.
    private final class FakeModel: Sendable {
        struct Refused: Error {}
        let attempts = Mutex<[[Float]]>([])
        private let fails: @Sendable (Int) -> Bool

        init(fails: @escaping @Sendable (Int) -> Bool = { _ in false }) { self.fails = fails }

        func predict(_ inputs: [MLFeatureProvider]) throws -> MLBatchProvider {
            let firsts = inputs.map { $0.featureValue(for: "samples")!.multiArrayValue![0].floatValue }
            let attempt = attempts.withLock { $0.append(firsts); return $0.count - 1 }
            if fails(attempt) { throw Refused() }
            return MLArrayBatchProvider(array: try firsts.map { first in
                let key = Int(abs(first) * 1000) % 88
                var heads: [String: MLFeatureValue] = [:]
                for head in ModelOutputHeads.Head.allCases {
                    let channels = ModelOutputHeads.channels(of: head)
                    var values = [Float16](repeating: 0.01, count: 250 * channels)
                    switch head {
                    case .onset: values[100 * channels + key] = 0.95
                    case .keyFrame, .velocity: for t in 100..<120 { values[t * channels + key] = 0.8 }
                    default: break
                    }
                    let array = MLShapedArray<Float16>(scalars: values, shape: [1, 250, channels])
                    heads[head.featureName] = MLFeatureValue(multiArray: MLMultiArray(array))
                }
                return try MLDictionaryFeatureProvider(dictionary: heads)
            })
        }
    }

    /// Refused the GPU in the background (as often as that happens), the transcription goes on with
    /// the windows it was at, and gives what an uninterrupted one gives.
    func testATranscriptionGoesOnWhereItWasOnceTheAppIsBack() async throws {
        let audioUrl = try rampUrl()
        let undisturbed = FakeModel()
        let expected = try await TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { _, inputs in try undisturbed.predict(inputs) })
            .transcribe(audioUrl) { _ in }
        XCTAssertEqual(expected.notes.count, 13)
        XCTAssertGreaterThan(Set(expected.notes.map(\.key)).count, 7, "the windows differ")
        let batches = undisturbed.attempts.withLock { $0 }
        XCTAssertEqual(batches.map(\.count), [8, 6])

        // The second batch fails three times.
        let model = FakeModel { (1...3).contains($0) }
        let waits = Mutex(0)
        let engine = TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { _, inputs in try model.predict(inputs) }, waitForForeground: {
            waits.withLock { $0 += 1 }
            return true
        })
        let resumed = try await engine.transcribe(audioUrl) { _ in }
        XCTAssertEqual(waits.withLock { $0 }, 3)
        XCTAssertEqual(model.attempts.withLock { $0 }, [batches[0], batches[1], batches[1], batches[1], batches[1]])
        XCTAssertEqual(resumed.notes, expected.notes)
        XCTAssertEqual(resumed.pedals, expected.pedals)
    }

    /// The app may be back before the state is read after a prediction that failed in the
    /// background: each batch has one more attempt for that.
    func testEveryBatchMayFailOnceInTheForeground() async throws {
        let audioUrl = try rampUrl()
        let model = FakeModel { $0 == 0 || $0 == 2 }
        let engine = TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { _, inputs in try model.predict(inputs) },
                                         waitForForeground: { false })
        let transcription = try await engine.transcribe(audioUrl) { _ in }
        XCTAssertEqual(transcription.notes.count, 13)
        XCTAssertEqual(model.attempts.withLock { $0.count }, 4)
    }

    func testCancellingATranscriptionThatWaitsForTheForeground() async throws {
        let audioUrl = try rampUrl()
        let model = FakeModel { _ in true }
        let waiting = expectation(description: "waiting")
        let center = NotificationCenter()
        let engine = TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { _, inputs in try model.predict(inputs) }, waitForForeground: {
            // The state is read once it listens, right before it waits.
            try await AppForeground.wait(isInBackground: { waiting.fulfill(); return true }, center: center)
        })
        let task = Task { try await engine.transcribe(audioUrl) { _ in } }
        await fulfillment(of: [waiting], timeout: 20)
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("expected cancellation")
        } catch is CancellationError {}
        XCTAssertEqual(model.attempts.withLock { $0.count }, 1)
    }

    /// Loading the model waits for the foreground too (a recording that ends as the app goes to the
    /// background is transcribed right away), and fails after one more attempt in the foreground.
    func testLoadingTheModelGoesOnOnceTheAppIsBack() async throws {
        struct Refused: Error {}
        let audioUrl = try rampUrl()
        func transcribe(loadFailures: Int, backgrounded: Bool) async throws -> (loads: Int, notes: Int) {
            let loads = Mutex(0)
            let model = FakeModel()
            let engine = TranscriptionEngine(computeUnits: .cpuAndGPU, prediction: { _, inputs in try model.predict(inputs) }, load: {
                if loads.withLock({ $0 += 1; return $0 <= loadFailures }) { throw Refused() }
                return try MLModel(contentsOf: $0, configuration: $1)
            }, waitForForeground: { backgrounded })
            let transcription = try await engine.transcribe(audioUrl) { _ in }
            return (loads.withLock { $0 }, transcription.notes.count)
        }
        let resumed = try await transcribe(loadFailures: 3, backgrounded: true)
        XCTAssertEqual(resumed.loads, 4)
        XCTAssertEqual(resumed.notes, 13)
        let retried = try await transcribe(loadFailures: 1, backgrounded: false)
        XCTAssertEqual(retried.loads, 2)
        do {
            _ = try await transcribe(loadFailures: 2, backgrounded: false)
            XCTFail("expected a load failure")
        } catch TranscriptionError.modelLoadFailed(let error) {
            XCTAssertTrue(error is Refused, "\(error)")
        }
    }

    @MainActor
    func testWaitingForTheForeground() async throws {
        let center = NotificationCenter()
        let inFront = try await AppForeground.wait(isInBackground: { false }, center: center)
        XCTAssertFalse(inFront, "no wait")
        // Back between starting to listen and waiting: not missed.
        let raced = try await AppForeground.wait(isInBackground: {
            center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
            return true
        }, center: center)
        XCTAssertTrue(raced)

        var isBack = false
        let listening = expectation(description: "listening")
        let waiting = Task {
            let waited = try await AppForeground.wait(isInBackground: { listening.fulfill(); return true }, center: center)
            XCTAssertTrue(isBack)
            return waited
        }
        await fulfillment(of: [listening], timeout: 5)
        try await Task.sleep(for: .milliseconds(50))
        isBack = true
        center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        let waited = try await waiting.value
        XCTAssertTrue(waited)

        // Cancelled on the way here, in the foreground: nothing is tried again.
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await AppForeground.wait(isInBackground: { false }, center: center)
        }
        do {
            _ = try await cancelled.value
            XCTFail("expected cancellation")
        } catch is CancellationError {}
    }

    // MARK: - Full pipeline on the reference fixtures
    //
    // `fixture.wav` is a 20 s stereo clip at 16 kHz whose channels differ (correlation ≈ 0.54).
    // Since v0.4.0 the model runs its front end on left and right independently, so its reference
    // (`reference_events.json`) depends on the channel order: the Python pipeline gives different
    // notes and pedals for the swapped clip and for its mono sum (see the tests below).
    // `reference_events_mono.json` is the reference for that mono sum, `(left + right) / 2`, written
    // as a mono file: the path a microphone recording takes (mono duplicated to both channels).
    // Since v0.5.0 both references are what `infer.py --finger-release --emit-pedal-cc` decodes
    // (notes end at the key release, the pedal separately), from the JAX float32 model.

    func testFixtureTranscriptionMatchesPythonReference() async throws {
        let audioUrl = try fixtureURL("fixture.wav")
        let reference = try loadReference("reference_events")
        let transcription = try await transcribeWithTheModel(audioUrl, label: "fixture")
        assertMatches(transcription, reference, label: "fixture")
    }

    func testMonoFixtureTranscriptionMatchesPythonMonoReference() async throws {
        let fixture = try AudioLoader.load(url: try fixtureURL("fixture.wav"), sampleRate: 16_000)
        let right = try XCTUnwrap(fixture.right)
        let mono = zip(fixture.left, right).map { ($0 + $1) * 0.5 }
        let monoUrl = try writeWav("fixture_mono.wav", sampleRate: 16_000, channels: [mono])
        XCTAssertNil(try AudioLoader.load(url: monoUrl, sampleRate: 16_000).right)

        let reference = try loadReference("reference_events_mono")
        let transcription = try await transcribeWithTheModel(monoUrl, label: "fixture-mono")
        assertMatches(transcription, reference, label: "fixture-mono")
        // Summing the stereo fixture's channels gives different events: the stereo parity test
        // above would fail if the app mixed the channels down.
        XCTAssertFalse(eventsAgree(transcription, try loadReference("reference_events")),
                       "The mono sum must not reproduce the stereo reference")
    }

    /// The stereo parity test depends on the channel order: swapping left and right in the file
    /// gives events that do not match the stereo reference.
    func testSwappedChannelsDoNotReproduceTheStereoReference() async throws {
        let fixture = try AudioLoader.load(url: try fixtureURL("fixture.wav"), sampleRate: 16_000)
        let swappedUrl = try writeWav("fixture_swapped.wav", sampleRate: 16_000, channels: [try XCTUnwrap(fixture.right), fixture.left])
        let transcription = try await transcribeWithTheModel(swappedUrl, label: "fixture-swapped")
        XCTAssertFalse(eventsAgree(transcription, try loadReference("reference_events")),
                       "Swapped channels must not reproduce the stereo reference")
    }

    /// 3 × the fixture (60 s) upsampled to 44.1 kHz: exercises resampling, several prediction batches
    /// (14 windows > batch size 8) and stitching across many windows.
    func testLongResampledInputMatchesRepeatedReference() async throws {
        let audioUrl = try fixtureURL("fixture.wav")
        let reference = try loadReference("reference_events")
        let fixture = try AudioLoader.load(url: audioUrl, sampleRate: 16_000)
        let fixtureRight = try XCTUnwrap(fixture.right)
        let repeats = 3
        let fixtureDuration = Double(fixture.sampleCount) / 16_000

        // Upsample 16 kHz → 44.1 kHz.
        let inputFormat = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 2)!
        let outputFormat = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2)!
        let converter = try XCTUnwrap(AVAudioConverter(from: inputFormat, to: outputFormat))
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        let chunk = 16_000
        var chunkIndex = 0
        let totalChunks = repeats * fixture.sampleCount / chunk
        let inputBuffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(chunk)))
        var left: [Float] = [], right: [Float] = []
        try AudioLoader.convert(using: converter, nextInput: {
            guard chunkIndex < totalChunks else { return nil }
            let start = (chunkIndex * chunk) % fixture.sampleCount
            for i in 0..<chunk {
                inputBuffer.floatChannelData![0][i] = fixture.left[start + i]
                inputBuffer.floatChannelData![1][i] = fixtureRight[start + i]
            }
            inputBuffer.frameLength = AVAudioFrameCount(chunk)
            chunkIndex += 1
            return inputBuffer
        }, consume: { buffer in
            left.append(contentsOf: UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            right.append(contentsOf: UnsafeBufferPointer(start: buffer.floatChannelData![1], count: Int(buffer.frameLength)))
        })
        let longUrl = try writeWav("long44k.wav", sampleRate: 44_100, channels: [left, right])

        let engine = try modelEngine()
        final class ProgressLog: @unchecked Sendable { var values: [Double] = [] }
        let progressLog = ProgressLog()
        let transcription = try await engine.transcribe(longUrl) { progress in
            if case .inferring(let fraction) = progress { progressLog.values.append(fraction) }
        }
        XCTAssertEqual(progressLog.values.last, 1.0)
        XCTAssertGreaterThan(progressLog.values.count, 2, "Expected more than one prediction batch")

        let referenceNotes = (0..<repeats).flatMap { repeatIndex in
            reference.notes.map {
                TranscribedNote(onset: $0.onset_sec + Double(repeatIndex) * fixtureDuration,
                                offset: $0.offset_sec + Double(repeatIndex) * fixtureDuration,
                                key: $0.key + pianoLowestMidiKey, velocity: $0.midi_velocity)
            }
        }
        let match = matchNotes(predicted: transcription.notes, reference: referenceNotes, onsetTolerance: 0.05)
        let precision = Double(match.pairs.count) / Double(max(1, transcription.notes.count))
        let recall = Double(match.pairs.count) / Double(referenceNotes.count)
        print(String(format: "[long44k] predicted=%d reference=%d matched=%d precision=%.4f recall=%.4f pedals=%d",
                     transcription.notes.count, referenceNotes.count, match.pairs.count, precision, recall, transcription.pedals.count))
        XCTAssertGreaterThanOrEqual(precision, 0.9)
        XCTAssertGreaterThanOrEqual(recall, 0.9)
    }

    /// Cancelled while the first batch is computed: no other batch is started.
    func testCancellationStopsTranscription() async throws {
        let audioUrl = try writeWav("sine60.wav", sampleRate: 16_000, channels: [sine(440, amplitude: 0.5, sampleRate: 16_000, seconds: 60)])
        XCTAssertGreaterThan(modelLayout.numberOfWindows(totalSamples: 60 * 16_000), TranscriptionEngine.batchSize)
        let batches = Mutex(0)
        let engine = TranscriptionEngine(computeUnits: .cpuAndGPU) { _, inputs in
            batches.withLock { $0 += 1 }
            withUnsafeCurrentTask { $0?.cancel() }
            return try Self.outputs(for: inputs, value: 0.1)
        }
        do {
            _ = try await Task { try await engine.transcribe(audioUrl) { _ in } }.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(batches.withLock { $0 }, 1)
    }

    // MARK: - Helpers

    private func loadReference(_ name: String) throws -> ReferenceEvents {
        let url = try fixtureURL("\(name).json")
        let reference = try JSONDecoder().decode(ReferenceEvents.self, from: Data(contentsOf: url))
        for note in reference.notes {
            XCTAssertEqual(note.key + pianoLowestMidiKey, note.midi_note, "reference key + 21 must equal its midi_note")
        }
        return reference
    }

    private func transcribeWithTheModel(_ url: URL, label: String) async throws -> Transcription {
        let engine = try modelEngine()
        let start = Date()
        let transcription = try await engine.transcribe(url) { _ in }
        let timings = await engine.lastTimings
        print(String(format: "[%@] time=%.2fs timings: %@", label, Date().timeIntervalSince(start), String(describing: timings)))
        return transcription
    }

    /// The reference's notes in the app's representation (MIDI key, velocity 1-127).
    private func notes(of reference: ReferenceEvents) -> [TranscribedNote] {
        reference.notes.map {
            TranscribedNote(onset: $0.onset_sec, offset: $0.offset_sec, key: $0.key + pianoLowestMidiKey, velocity: $0.midi_velocity)
        }
    }

    /// One frame (20 ms), with room for floating-point rounding.
    private let frameTolerance = 0.02 + 1e-6

    /// How a transcription compares with a Python reference (JAX float32 model, Python decoder).
    private struct ReferenceComparison {
        var summary: String
        /// Reasons it is not a match; empty when it matches.
        var failures: [String]
    }

    /// Parity with the Python reference. The app runs the float16 CoreML export with the Rust decoder
    /// (on the GPU of a device), whose probabilities differ from the reference's by up to a few
    /// hundredths; so a time may move by a frame and a velocity by one step. Notes must match one to
    /// one: none missing, extra or on another key, onsets within 10 ms. Pedals marked `robust` in the
    /// reference (reproduced when the pedal thresholds move by ±0.02) must be reproduced within a
    /// frame; the others sit on a threshold edge (e.g. a release probability of 0.302 against 0.3) and
    /// may come out differently, but no more pedals may differ than there are such fragile ones.
    private func compare(_ transcription: Transcription, with reference: ReferenceEvents) -> ReferenceComparison {
        var failures: [String] = []
        let referenceNotes = notes(of: reference)
        let match = matchNotes(predicted: transcription.notes, reference: referenceNotes, onsetTolerance: 0.01)
        let onsetErrors = match.pairs.map { abs($0.0.onset - $0.1.onset) }
        let offsetErrors = match.pairs.map { abs($0.0.offset - $0.1.offset) }
        let velocityErrors = match.pairs.map { abs($0.0.velocity - $0.1.velocity) }
        if transcription.notes.count != referenceNotes.count {
            failures.append("note count \(transcription.notes.count) != \(referenceNotes.count)")
        }
        if match.pairs.count != referenceNotes.count {
            failures.append("unmatched reference notes: \(match.unmatched)")
        }
        // An offset on the edge of a threshold in the Python pipeline too may fall on either side of it.
        let fragileOffsets = reference.notes.filter { $0.offset_robust == false }
        let robustOffsetErrors = zip(match.pairs, offsetErrors).filter { pair, _ in
            !fragileOffsets.contains { $0.midi_note == pair.1.key && $0.onset_sec == pair.1.onset }
        }.map(\.1)
        if (robustOffsetErrors.max() ?? 0) > frameTolerance { failures.append("a robust offset differs by more than a frame") }
        if (offsetErrors.max() ?? 0) > 5 * frameTolerance { failures.append("an offset differs by more than five frames") }
        if (velocityErrors.max() ?? 0) > 1 { failures.append("a velocity differs by more than 1") }

        func same(_ predicted: SustainPedalEvent, _ pedal: ReferenceEvents.Pedal) -> Bool {
            abs(predicted.onset - pedal.onset_sec) <= frameTolerance && abs(predicted.offset - pedal.offset_sec) <= frameTolerance
        }
        let fragile = reference.pedals.filter { $0.robust == false }.count
        let missingRobust = reference.pedals.filter { pedal in pedal.robust != false && !transcription.pedals.contains { same($0, pedal) } }
        let unmatchedPredicted = transcription.pedals.filter { predicted in !reference.pedals.contains { same(predicted, $0) } }
        if !missingRobust.isEmpty {
            failures.append("robust reference pedals missing: \(missingRobust.map { String(format: "%.3f-%.3f", $0.onset_sec, $0.offset_sec) })")
        }
        if unmatchedPredicted.count > fragile || abs(transcription.pedals.count - reference.pedals.count) > fragile {
            failures.append("pedals differ beyond the \(fragile) fragile ones: \(unmatchedPredicted.map { String(format: "%.3f-%.3f", $0.onset, $0.offset) }), count \(transcription.pedals.count) vs \(reference.pedals.count)")
        }

        let pedalErrors = reference.pedals.compactMap { pedal in
            transcription.pedals.filter { same($0, pedal) }
                .map { max(abs($0.onset - pedal.onset_sec), abs($0.offset - pedal.offset_sec)) }.min()
        }
        let summary = String(
            format: "notes predicted=%d reference=%d matched=%d maxOnsetErr=%.4fs maxOffsetErr=%.4fs meanOffsetErr=%.5fs offsetsOver1ms=%d maxVelErr=%d velDiffs=%d pedals predicted=%d reference=%d (fragile %d) differing=%d maxPedalErr=%.4fs",
            transcription.notes.count, referenceNotes.count, match.pairs.count,
            onsetErrors.max() ?? 0, offsetErrors.max() ?? 0,
            offsetErrors.isEmpty ? 0 : offsetErrors.reduce(0, +) / Double(offsetErrors.count), offsetErrors.filter { $0 > 0.001 }.count,
            velocityErrors.max() ?? 0, velocityErrors.filter { $0 > 0 }.count,
            transcription.pedals.count, reference.pedals.count, fragile, unmatchedPredicted.count, pedalErrors.max() ?? 0
        )
        return ReferenceComparison(summary: summary, failures: failures)
    }

    private func assertMatches(_ transcription: Transcription, _ reference: ReferenceEvents, label: String,
                               file: StaticString = #filePath, line: UInt = #line) {
        let comparison = compare(transcription, with: reference)
        print("[\(label)] \(comparison.summary)")
        XCTAssert(comparison.failures.isEmpty, "[\(label)] \(comparison.failures.joined(separator: "; "))", file: file, line: line)
    }

    /// Whether `transcription` would pass `assertMatches` against `reference`.
    private func eventsAgree(_ transcription: Transcription, _ reference: ReferenceEvents) -> Bool {
        let comparison = compare(transcription, with: reference)
        print("[comparison against another reference] \(comparison.summary)")
        return comparison.failures.isEmpty
    }

    private struct ReferenceEvents: Decodable {
        struct Note: Decodable {
            let onset_sec: Double
            let offset_sec: Double
            let key: Int
            let midi_note: Int
            let midi_velocity: Int
            /// Whether the offset survives the key release thresholds moving by ±0.02 (absent = robust).
            let offset_robust: Bool?
        }
        struct Pedal: Decodable {
            let onset_sec: Double
            let offset_sec: Double
            /// Whether the pedal survives the pedal thresholds moving by ±0.02 (absent = robust).
            let robust: Bool?
        }
        let notes: [Note]
        let pedals: [Pedal]
    }

    /// Greedy one-to-one matching: same key, onset within `onsetTolerance`, closest onset first.
    private func matchNotes(predicted: [TranscribedNote], reference: [TranscribedNote], onsetTolerance: Double)
        -> (pairs: [(TranscribedNote, TranscribedNote)], unmatched: [TranscribedNote]) {
        var candidates: [(distance: Double, predicted: Int, reference: Int)] = []
        for (p, prediction) in predicted.enumerated() {
            for (r, ref) in reference.enumerated() where ref.key == prediction.key {
                let distance = abs(ref.onset - prediction.onset)
                if distance <= onsetTolerance {
                    candidates.append((distance, p, r))
                }
            }
        }
        candidates.sort { $0.distance < $1.distance }
        var usedPredicted = Set<Int>(), usedReference = Set<Int>()
        var pairs: [(TranscribedNote, TranscribedNote)] = []
        for candidate in candidates where !usedPredicted.contains(candidate.predicted) && !usedReference.contains(candidate.reference) {
            usedPredicted.insert(candidate.predicted)
            usedReference.insert(candidate.reference)
            pairs.append((predicted[candidate.predicted], reference[candidate.reference]))
        }
        let unmatched = reference.enumerated().filter { !usedReference.contains($0.offset) }.map(\.element)
        return (pairs, unmatched)
    }

    private struct ParsedEvent {
        let tick: Int
        let bytes: [UInt8]
    }

    private struct TruncatedTrack: Error {}

    /// Minimal parser for the track chunk written by `StandardMidiFile` (no running status).
    private func parseTrack(_ data: [UInt8]) throws -> [ParsedEvent] {
        var events: [ParsedEvent] = []
        var index = 0
        var tick = 0
        func byte(at position: Int) throws -> UInt8 {
            guard position < data.count else { throw TruncatedTrack() }
            return data[position]
        }
        func readVLQ() throws -> Int {
            var value = 0
            while true {
                let next = try byte(at: index)
                index += 1
                value = (value << 7) | Int(next & 0x7F)
                if next & 0x80 == 0 { return value }
            }
        }
        while index < data.count {
            tick += try readVLQ()
            let length = try byte(at: index) == 0xFF ? 3 + Int(try byte(at: index + 2)) : 3
            guard index + length <= data.count else { throw TruncatedTrack() }
            events.append(ParsedEvent(tick: tick, bytes: Array(data[index..<(index + length)])))
            index += length
        }
        return events
    }

    /// Struck, decaying partials of a few notes: piano-like enough for the AAC encoder and resampler.
    private func pianoLikeSignal(sampleRate: Double, seconds: Double) -> [Float] {
        let notes: [(start: Double, frequency: Double)] = [(0.2, 261.63), (1.1, 329.63), (2.0, 392.0), (3.2, 196.0), (4.4, 523.25)]
        return (0..<Int(sampleRate * seconds)).map { i in
            let t = Double(i) / sampleRate
            var value = 0.0
            for note in notes where t >= note.start {
                let age = t - note.start
                for partial in 1...4 {
                    value += 0.12 / Double(partial) * exp(-age * (1.5 + Double(partial))) * sin(2 * .pi * note.frequency * Double(partial) * age)
                }
            }
            return Float(value)
        }
    }

    /// Per window, the two channels the engine writes into the model input (`LoadedModel.fill` uses
    /// `PreparedAudio.writeWindow` for channel 0 and 1).
    private func modelInput(_ audio: PreparedAudio) -> [(left: [Float16], right: [Float16])] {
        let count = modelLayout.windowSamples
        return (0..<modelLayout.numberOfWindows(totalSamples: audio.sampleCount)).map { index in
            let start = modelLayout.windowStartSample(index)
            var channels = [[Float16]](repeating: [Float16](repeating: 0, count: count), count: 2)
            for channel in 0..<2 {
                channels[channel].withUnsafeMutableBufferPointer { buffer in
                    audio.writeWindow(channel: channel, start: start, count: count, to: buffer.baseAddress!, stride: 1)
                }
            }
            return (channels[0], channels[1])
        }
    }

    /// The shift of `signal` against `reference` (in samples, positive = `signal` is late) with the
    /// highest correlation, searched within ±`maximumLag`.
    private func bestLag(_ signal: [Float], _ reference: [Float], maximumLag: Int) -> Int {
        let length = min(signal.count, reference.count) - 2 * maximumLag
        let referenceWindow = Array(reference[maximumLag..<(maximumLag + length)])
        var best = (lag: 0, score: -Float.infinity)
        for lag in -maximumLag...maximumLag {
            let score = vDSP.dot(Array(signal[(maximumLag + lag)..<(maximumLag + lag + length)]), referenceWindow)
            if score > best.score { best = (lag, score) }
        }
        return best.lag
    }

    /// A rising sweep (200 Hz to about 900 Hz over 6 s): unlike a steady tone it correlates with
    /// itself only at lag 0, so it can stand for a second, distinct channel.
    private func chirp(sampleRate: Double, seconds: Double) -> [Float] {
        (0..<Int(sampleRate * seconds)).map { i in
            let t = Double(i) / sampleRate
            return Float(0.2 * sin(2 * Double.pi * (200 * t + 60 * t * t)))
        }
    }

    /// Normalised correlation (cosine similarity) of two signals over their common length.
    private func correlation(_ a: [Float], _ b: [Float]) -> Float {
        let count = min(a.count, b.count)
        let a = Array(a.prefix(count)), b = Array(b.prefix(count))
        return vDSP.dot(a, b) / (vDSP.sumOfSquares(a) * vDSP.sumOfSquares(b)).squareRoot()
    }

    private func sine(_ frequency: Double, amplitude: Double, sampleRate: Double, seconds: Double) -> [Float] {
        (0..<Int(sampleRate * seconds)).map { Float(amplitude * sin(2 * Double.pi * frequency * Double($0) / sampleRate)) }
    }

    private func writeWav(_ name: String, sampleRate: Double, channels: [[Float]]) throws -> URL {
        let url = tempDir.appendingPathComponent(name)
        let channelCount = AVAudioChannelCount(channels.count)
        let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | channelCount)!
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, interleaved: false, channelLayout: layout)
        let frames = AVAudioFrameCount(channels[0].count)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        for (c, samples) in channels.enumerated() {
            for (i, sample) in samples.enumerated() {
                buffer.floatChannelData![c][i] = sample
            }
        }
        var settings = format.settings
        settings[AVFormatIDKey] = kAudioFormatLinearPCM
        settings[AVLinearPCMBitDepthKey] = 32
        settings[AVLinearPCMIsFloatKey] = true
        settings[AVLinearPCMIsBigEndianKey] = false
        settings[AVLinearPCMIsNonInterleaved] = false
        do {
            let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }
        return url
    }

    private func estimateFrequency(_ samples: [Float], sampleRate: Double) -> Double {
        var crossings: [Int] = []
        for i in (samples.count / 4)..<((samples.count * 3) / 4 - 1) where samples[i] <= 0 && samples[i + 1] > 0 {
            crossings.append(i)
        }
        guard crossings.count >= 2 else { return 0 }
        return Double(crossings.count - 1) * sampleRate / Double(crossings.last! - crossings.first!)
    }

    /// A compute unit can fail without an error: the simulator's GPU returns all zeros, and Core
    /// ML's CPU computes the fp16 model wrongly (NaN). Both fail the transcription rather than
    /// produce notes.
    func testEmptyAndNonFinitePredictionsFailTheTranscription() async throws {
        let audioUrl = try writeWav("sine6.wav", sampleRate: 16_000, channels: [sine(440, amplitude: 0.5, sampleRate: 16_000, seconds: 6)])
        func failure(predicting value: Float) async throws -> Error? {
            let engine = TranscriptionEngine(computeUnits: .cpuAndGPU) { _, inputs in try Self.outputs(for: inputs, value: value) }
            do {
                _ = try await engine.transcribe(audioUrl) { _ in }
                return nil
            } catch TranscriptionError.predictionFailed(let error) {
                return error
            }
        }
        let empty = try await failure(predicting: 0)
        XCTAssertTrue(empty is TranscriptionEngine.EmptyPredictionError, "\(String(describing: empty))")
        let notANumber = try await failure(predicting: .nan)
        XCTAssertTrue(notANumber is TranscriptionEngine.NonFinitePredictionError, "\(String(describing: notANumber))")
        let valid = try await failure(predicting: 0.1)
        XCTAssertNil(valid, "the same outputs with ordinary values are accepted")
    }

    /// The model's outputs for `inputs`, in its data type, every element of every
    /// head being `value`.
    private nonisolated static func outputs(for inputs: [MLFeatureProvider], value: Float) throws -> MLBatchProvider {
        MLArrayBatchProvider(array: try inputs.map { _ in
            var heads: [String: MLFeatureValue] = [:]
            for head in ModelOutputHeads.Head.allCases {
                let array = MLShapedArray<Float16>(repeating: Float16(value), shape: [1, 250, ModelOutputHeads.channels(of: head)])
                heads[head.featureName] = MLFeatureValue(multiArray: MLMultiArray(array))
            }
            return try MLDictionaryFeatureProvider(dictionary: heads)
        })
    }

    func testNonFiniteOutputsAreDetected() {
        var heads = ModelOutputHeads(numWindows: 2, framesPerWindow: 3)
        XCTAssertFalse(heads.containsNonFinite(head: .onset, window: 1))
        let values: [Float] = (0..<(3 * 88)).map { $0 == 100 ? .nan : 0.25 }
        values.withUnsafeBufferPointer { heads.store($0, frameStride: 88, channelStride: 1, head: .onset, window: 1) }
        XCTAssertFalse(heads.containsNonFinite(head: .onset, window: 0))
        XCTAssertTrue(heads.containsNonFinite(head: .onset, window: 1))
        XCTAssertFalse(heads.containsNonFinite(head: .velocity, window: 1))
        let infinite: [Float] = [0, .infinity, 0, 0, 0, 0, 0, 0, 0]
        infinite.withUnsafeBufferPointer { heads.store($0, frameStride: 3, channelStride: 1, head: .pedal, window: 0) }
        XCTAssertTrue(heads.containsNonFinite(head: .pedal, window: 0))
    }

    func testAllZeroDetection() throws {
        let array = try MLMultiArray(shape: [4, 3], dataType: .float16)
        for i in 0..<array.count { array[i] = 0 }
        XCTAssertTrue(TranscriptionEngine.isAllZero(array))
        array[5] = 0.25
        XCTAssertFalse(TranscriptionEngine.isAllZero(array))
    }
}
