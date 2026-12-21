//
//  PlaybackClock.swift
//  PianoTranscriber
//
//  Where the roll is in the music. While playing, the position is read from the audio engine
//  (the sequencer's position), never accumulated from frame times, so the picture cannot drift
//  from the sound, and re-layout (rotation, resizing) cannot lose it.
//

import Foundation

/// The audio side of playback, as the roll's transport sees it. `AudioManager` is the real one;
/// tests use a fake so the clock can be checked without audio hardware.
@MainActor
protocol PlaybackEngine: AnyObject {
    /// The transport that staged what the engine holds: it alone drives the engine, and receives
    /// system-initiated pauses and resumes (interruptions, route changes).
    var transport: PlaybackTransport? { get set }
    /// Whether audio is running (started and not paused since).
    var isPlaying: Bool { get }
    /// Whether a transcription is staged (it is not after `releaseResources()`).
    var isStaged: Bool { get }
    /// Length of the staged audio in seconds.
    var originalAudioDuration: Double { get }
    /// The engine's current position in seconds (the MIDI sequencer's position).
    var playbackPosition: TimeInterval { get }
    /// Seconds between the engine's position and the sound reaching the listener.
    var outputLatency: TimeInterval { get }

    func stage(_ transcription: Transcription) throws
    /// Starts playback from the position set with `setPlaybackTime`.
    func play() throws
    func pause()
    func setPlaybackTime(_ time: TimeInterval)
    /// Stops, drops what is staged and gives up the audio hardware.
    func releaseResources()
}

/// Derives the roll position from the engine position while playing.
///
/// The engine position runs ahead of what is heard by the output latency, so the roll shows
/// `enginePosition - latency`, but never earlier than where this run of playback started (so
/// pressing play does not jump the roll backwards) and never past the end.
struct PlaybackClock: Equatable, Sendable {
    /// Longest latency compensated (larger values are reported by some Bluetooth routes before they settle).
    static let maximumLatency = 0.5

    /// Where the current run of playback started.
    private(set) var anchor: Double = 0
    private(set) var latency: Double = 0
    private(set) var duration: Double = 0

    mutating func start(at position: Double, latency: Double, duration: Double) {
        self.duration = max(0, duration)
        anchor = min(max(position, 0), self.duration)
        self.latency = latency.isFinite ? min(max(latency, 0), Self.maximumLatency) : 0
    }

    func position(enginePosition: Double) -> Double {
        min(max(anchor, enginePosition - latency), duration)
    }
}

/// The coast after a flick: the scrub velocity decays exponentially, so the position follows a
/// closed form of time (smooth at any frame rate, and testable). Ported from the prototype
/// (`Scrub.fling` / `Scrub.step`), whose per-frame `v *= exp(-k·dt)` this integrates.
struct ScrubInertia: Equatable, Sendable {
    /// Flicks slower than this (seconds of music per second) just stop.
    static let minimumVelocity = 0.2
    /// The coast ends when the velocity has decayed to this.
    static let stopVelocity = 0.08
    static let maximumVelocity = 25.0

    let startPosition: Double
    /// Seconds of music per second at the start.
    let velocity: Double
    /// Decay rate per second.
    let decay: Double
    let startTime: TimeInterval

    /// Nil when the flick is too slow to coast.
    init?(position: Double, velocity: Double, at time: TimeInterval, reduceMotion: Bool) {
        let v = min(max(velocity, -Self.maximumVelocity), Self.maximumVelocity)
        guard abs(v) >= Self.minimumVelocity else { return nil }
        startPosition = position
        // Reduce Motion: a short, gentle coast instead of a long glide.
        self.velocity = reduceMotion ? v * 0.4 : v
        decay = reduceMotion ? 7 : 3.2
        startTime = time
    }

    /// How long the coast lasts.
    var duration: TimeInterval {
        abs(velocity) <= Self.stopVelocity ? 0 : log(abs(velocity) / Self.stopVelocity) / decay
    }

    func position(at time: TimeInterval) -> Double {
        let t = min(max(0, time - startTime), duration)
        return startPosition + velocity * (1 - exp(-decay * t)) / decay
    }

    func isFinished(at time: TimeInterval) -> Bool {
        time - startTime >= duration
    }
}
