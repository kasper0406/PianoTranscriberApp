//
//  ModelledPiano.swift
//  PianoTranscriber
//
//  EXPERIMENT: the physically modelled piano of the piano-emulator project
//  (piano_emulator/PianoEmulator.xcframework, C ABI in piano_emulator/Headers/piano_emulator.h)
//  as an alternative playback instrument to the sampled one.
//
//  The transcription is rendered offline, off the main thread, to a 16-bit stereo PCM file at
//  the engine's own 48 kHz (its boundary resampler is bypassed there, so this is the engine's
//  bit-exact output), from exactly the events the sampler is sequenced with
//  (`StandardMidiFile.events`). `AudioManager` then plays that file on its own player node in
//  step with the sequencer, the same way it plays the original recording.
//

import AVFoundation
import Foundation
import Observation
import os

/// Which instrument plays the transcription. The sampler is the default; the modelled piano is
/// an experiment (see `ModelledPianoRenderer`).
enum PlaybackInstrument: String, CaseIterable, Identifiable, Sendable {
    case sampled
    case modelled

    static let storageKey = "playbackInstrument"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .sampled: "Sampled"
        case .modelled: "Modelled"
        }
    }
}

/// Where the modelled piano's render of the staged transcription is, for the player to show.
@MainActor
@Observable
final class ModelledPianoStatus {
    enum State: Equatable {
        case idle
        /// Fraction of the piece rendered so far.
        case rendering(progress: Double)
        case ready
        /// The render failed; the sampler plays instead.
        case failed(String)
    }

    var state: State = .idle
}

struct ModelledPianoRenderStats: Sendable {
    /// Building the instrument (`pe_create`: every voice and coefficient).
    var setupSeconds: Double
    /// Rendering and writing the audio.
    var renderSeconds: Double
    var audioSeconds: Double
    /// Most voices not idle after any render call; includes strings ringing sympathetically.
    var peakVoices: Int
    var eventCount: Int

    /// Seconds of audio per second of rendering (above 1 is faster than real time).
    var realtimeFactor: Double { renderSeconds > 0 ? audioSeconds / renderSeconds : .infinity }
}

enum ModelledPianoError: LocalizedError {
    case engineUnavailable
    case audioFile(Error)

    var errorDescription: String? {
        switch self {
        case .engineUnavailable: "The modelled piano could not be created."
        case .audioFile(let error): "The modelled piano's audio could not be written: \(error.localizedDescription)"
        }
    }
}

/// Renders a transcription through the modelled piano's C ABI.
enum ModelledPianoRenderer {
    static let sampleRate = Double(PE_ENGINE_SAMPLE_RATE)
    /// Frames per `pe_render` call when no event falls inside (the engine works in 128-frame blocks).
    static let maximumFramesPerCall: UInt32 = 1024
    /// Frames per write to the file.
    private static let chunkFrames: AVAudioFrameCount = 16384
    /// Release velocity of every note-off: the transcription has none, and the engine asks for 64
    /// when nothing was measured.
    private static let releaseVelocity: UInt32 = 64

    nonisolated static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "Emulator")

    /// Renders `notes` and `pedals` from 0 to `duration` seconds into a 16-bit stereo CAF at `url`.
    ///
    /// Runs on a dedicated thread: `pe_render` sets the calling thread's flush-to-zero bit, which
    /// must not leak into Swift concurrency's shared threads, and building the instrument wants
    /// more stack than a secondary thread gets by default. Cancelling the calling task stops the
    /// render and throws `CancellationError`. `progress` (0...1) is called on the render thread.
    nonisolated static func render(
        notes: [TranscribedNote],
        pedals: [SustainPedalEvent],
        duration: Double,
        to url: URL,
        timeBase: MidiTimeBase = MidiTimeBase(),
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> ModelledPianoRenderStats {
        let cancellation = CancellationFlag()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let thread = Thread {
                    continuation.resume(with: Result {
                        try renderOnCurrentThread(notes: notes, pedals: pedals, duration: duration, to: url,
                                                  timeBase: timeBase, cancellation: cancellation, progress: progress)
                    })
                }
                thread.name = "Modelled piano render"
                thread.qualityOfService = .userInitiated
                thread.stackSize = 16 << 20
                thread.start()
            }
        } onCancel: {
            cancellation.cancel()
        }
    }

    private nonisolated static func renderOnCurrentThread(
        notes: [TranscribedNote],
        pedals: [SustainPedalEvent],
        duration: Double,
        to url: URL,
        timeBase: MidiTimeBase,
        cancellation: CancellationFlag,
        progress: (@Sendable (Double) -> Void)?
    ) throws -> ModelledPianoRenderStats {
        let setupStart = ContinuousClock.now
        guard let engine = pe_create(sampleRate, maximumFramesPerCall) else {
            throw ModelledPianoError.engineUnavailable
        }
        defer { pe_destroy(engine) }
        let setupSeconds = (ContinuousClock.now - setupStart).seconds

        let renderStart = ContinuousClock.now
        let events = StandardMidiFile.events(notes: notes, pedals: pedals, timeBase: timeBase)
        let eventFrames = events.map { event in
            Int((timeBase.seconds(fromBeats: Double(event.tick) / Double(timeBase.ticksPerQuarterNote)) * sampleRate).rounded())
        }
        let totalFrames = max(0, Int((duration * sampleRate).rounded()))

        let processingFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 2, interleaved: false)!
        let fileSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forWriting: url, settings: fileSettings, commonFormat: .pcmFormatFloat32, interleaved: false)
        } catch {
            throw ModelledPianoError.audioFile(error)
        }
        defer { file.close() }
        let chunk = AVAudioPCMBuffer(pcmFormat: processingFormat, frameCapacity: chunkFrames)!
        let left = chunk.floatChannelData![0]
        let right = chunk.floatChannelData![1]

        func flush() throws {
            guard chunk.frameLength > 0 else { return }
            do {
                try file.write(from: chunk)
            } catch {
                throw ModelledPianoError.audioFile(error)
            }
            chunk.frameLength = 0
        }

        var nextEvent = 0
        var frame = 0
        var peakVoices = 0
        var lastProgressFrame = 0
        while frame < totalFrames {
            if cancellation.isCancelled { throw CancellationError() }
            // Events apply at the start of the engine's next 128-frame block (2.7 ms).
            while nextEvent < events.count, eventFrames[nextEvent] <= frame {
                apply(events[nextEvent], to: engine)
                nextEvent += 1
            }
            let untilEvent = nextEvent < events.count ? max(1, eventFrames[nextEvent] - frame) : Int.max
            let filled = Int(chunk.frameLength)
            let count = min(Int(maximumFramesPerCall), totalFrames - frame, untilEvent, Int(chunkFrames) - filled)
            pe_render(engine, left + filled, right + filled, UInt32(count))
            peakVoices = max(peakVoices, Int(pe_active_voices(engine)))
            chunk.frameLength = AVAudioFrameCount(filled + count)
            frame += count
            if chunk.frameLength == chunkFrames {
                try flush()
            }
            if let progress, frame - lastProgressFrame >= Int(sampleRate) {
                lastProgressFrame = frame
                progress(Double(frame) / Double(totalFrames))
            }
        }
        try flush()

        let stats = ModelledPianoRenderStats(
            setupSeconds: setupSeconds,
            renderSeconds: (ContinuousClock.now - renderStart).seconds,
            audioSeconds: Double(totalFrames) / sampleRate,
            peakVoices: peakVoices,
            eventCount: events.count)
        logger.notice("""
            Rendered \(stats.audioSeconds, format: .fixed(precision: 2)) s of audio in \(stats.renderSeconds, format: .fixed(precision: 2)) s \
            (\(stats.realtimeFactor, format: .fixed(precision: 2))x real time; instrument built in \(stats.setupSeconds, format: .fixed(precision: 2)) s), \
            \(stats.eventCount) events, peak \(stats.peakVoices) voices
            """)
        return stats
    }

    private nonisolated static func apply(_ event: StandardMidiFile.Event, to engine: OpaquePointer) {
        guard event.bytes.count == 3 else { return }
        let key = UInt32(event.bytes[1])
        let value = UInt32(event.bytes[2])
        switch event.bytes[0] & 0xF0 {
        case 0x90:
            pe_event(engine, pe_event_t(kind: PE_EVENT_NOTE_ON.rawValue, key: key, vel: value, value: 0))
        case 0x80:
            pe_event(engine, pe_event_t(kind: PE_EVENT_NOTE_OFF.rawValue, key: key, vel: releaseVelocity, value: 0))
        case 0xB0 where event.bytes[1] == StandardMidiFile.sustainController:
            pe_event(engine, pe_event_t(kind: PE_EVENT_SUSTAIN.rawValue, key: 0, vel: 0, value: Float(value) / 127))
        default:
            break
        }
    }
}

/// Set from the cancelling task, read by the render thread.
private final class CancellationFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    var isCancelled: Bool { lock.withLock { cancelled } }

    func cancel() {
        lock.withLock { cancelled = true }
    }
}

private extension Duration {
    var seconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) + Double(attoseconds) * 1e-18
    }
}
