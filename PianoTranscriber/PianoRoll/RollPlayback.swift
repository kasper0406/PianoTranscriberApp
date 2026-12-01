//
//  RollPlayback.swift
//  PianoTranscriber
//

import Foundation
import Observation
import QuartzCore

/// The transport of the player screen and the single source of truth for the roll position.
///
/// Owns play/pause and the position. While playing, the position comes from the audio engine
/// (`PlaybackClock`); while paused, scrubbing or coasting after a flick it is held here, and
/// pushed to the engine when playback starts or a seek lands. It registers itself as the engine's
/// `PlaybackTransport`, so interruptions and route changes pause and resume through it and the
/// picture cannot disagree with the sound.
///
/// Observation: `position` is deliberately not a stored observable while playing (it changes every
/// frame); the roll reads it inside its `TimelineView`. `displayPosition` is refreshed ~10×/s for
/// the time labels and accessibility.
@MainActor
@Observable
final class RollPlayback: PlaybackTransport {
    private(set) var model: RollModel = .empty
    /// Whether the transport is playing (audio running and the roll following it).
    private(set) var isPlaying = false
    /// The position while not playing.
    private(set) var heldPosition: Double = 0
    /// The position for labels and accessibility; refreshed ~10×/s while it moves on its own.
    private(set) var displayPosition: Double = 0
    /// A finger is scrubbing.
    private(set) var isScrubbing = false
    /// Coasting after a flick.
    private(set) var inertia: ScrubInertia?
    /// Playback was playing when a scrub began and resumes when it (and its coast) ends.
    private(set) var resumesAfterScrub = false
    /// Increments when a transcription is (re)loaded, so designs can reset their view state.
    private(set) var loadGeneration = 0
    /// The last error starting playback, for the player to show.
    var playbackError: String?

    @ObservationIgnored private weak var engine: PlaybackEngine?
    @ObservationIgnored private var clock = PlaybackClock()
    @ObservationIgnored private var monitor: Task<Void, Never>?
    private let now: @MainActor () -> TimeInterval
    /// Set from the view's environment; shortens the coast after a flick.
    @ObservationIgnored var reduceMotion = false

    /// Refresh interval of `displayPosition` and of end-of-piece detection.
    static let monitorInterval: Duration = .milliseconds(100)

    init(now: @escaping @MainActor () -> TimeInterval = { CACurrentMediaTime() }) {
        self.now = now
    }

    var duration: Double { model.duration }
    var isCoasting: Bool { inertia != nil }
    /// The play button shows "pause" (also while a scrub holds playback).
    var showsPause: Bool { isPlaying || resumesAfterScrub }
    /// Whether the position changes without user input (the roll needs animation frames).
    var isMoving: Bool { isPlaying || isCoasting }

    /// The current roll position in seconds.
    var position: Double {
        if isPlaying, let engine {
            return clock.position(enginePosition: engine.playbackPosition)
        }
        if let inertia {
            return clamp(inertia.position(at: now()))
        }
        return heldPosition
    }

    // MARK: - Loading

    /// Stages `transcription` on `engine` and shows it from the start. If staging fails, the roll
    /// is cleared (as is the engine), so notes, duration and audio always describe the same song.
    func load(_ transcription: Transcription, on engine: PlaybackEngine) throws {
        pause()
        inertia = nil
        isScrubbing = false
        resumesAfterScrub = false
        self.engine = engine
        engine.transport = self

        var stagingError: Error?
        do {
            try engine.stage(transcription)
            model = RollModel(transcription: transcription, duration: engine.originalAudioDuration)
        } catch {
            model = .empty
            stagingError = error
        }
        heldPosition = 0
        displayPosition = 0
        loadGeneration += 1
        if let stagingError {
            throw stagingError
        }
    }

    // MARK: - Transport

    /// Starts playback. An explicit Play at the end of the piece starts it again from the top.
    func play() {
        start(rewindingAtEnd: true)
    }

    /// Whether `time` counts as the end of the piece.
    private func isAtEnd(_ time: Double) -> Bool {
        time >= duration - 0.05
    }

    private func start(rewindingAtEnd: Bool) {
        guard !isPlaying, let engine else { return }
        if isCoasting || isScrubbing {
            settleScrub(resume: false)
        }
        resumesAfterScrub = false
        var start = heldPosition
        if isAtEnd(start) {
            // Only an explicit Play rewinds; an automatic resume at the end stays paused there.
            guard rewindingAtEnd else { return }
            start = 0
        }
        engine.setPlaybackTime(start)
        do {
            try engine.play()
        } catch {
            heldPosition = start
            displayPosition = start
            playbackError = error.localizedDescription
            return
        }
        heldPosition = start
        displayPosition = start
        clock.start(at: start, latency: engine.outputLatency, duration: duration)
        isPlaying = true
        startMonitor()
    }

    /// Pauses at the current position (also cancels a pending resume after a scrub).
    func pause() {
        resumesAfterScrub = false
        guard isPlaying else {
            engine?.pause()
            return
        }
        let current = position
        engine?.pause()
        isPlaying = false
        heldPosition = current
        displayPosition = current
        stopMonitorIfIdle()
    }

    func togglePlayback() {
        if showsPause { pause() } else { play() }
    }

    /// Jumps to `time`; playback continues from there if it was playing (also when a scrub's
    /// coast was holding it: the coast ends at `time` and its pending resume is consumed).
    func seek(to time: Double) {
        let target = clamp(time)
        if isPlaying, let engine {
            engine.setPlaybackTime(target)
            clock.start(at: target, latency: engine.outputLatency, duration: duration)
        } else if isCoasting {
            inertia = nil
            heldPosition = target
            settleScrub(resume: true)
        } else {
            heldPosition = target
            if !isScrubbing {
                engine?.setPlaybackTime(target)
            }
        }
        displayPosition = target
    }

    func skip(by seconds: Double) {
        seek(to: position + seconds)
    }

    func restart() {
        seek(to: 0)
    }

    // MARK: - Scrubbing

    /// A finger starts moving the music. Playback holds (audio pauses) until the scrub and any
    /// coast end, then resumes from wherever the scrub left it.
    func beginScrub() {
        if let inertia {
            // Caught a coasting roll: stop it under the finger; still resume afterwards.
            heldPosition = clamp(inertia.position(at: now()))
            self.inertia = nil
        } else if !isScrubbing, isPlaying {
            let current = position
            engine?.pause()
            isPlaying = false
            heldPosition = current
            resumesAfterScrub = true
            stopMonitorIfIdle()
        }
        isScrubbing = true
    }

    func scrub(by seconds: Double) {
        scrub(to: heldPosition + seconds)
    }

    func scrub(to time: Double) {
        if !isScrubbing { beginScrub() }
        heldPosition = clamp(time)
        displayPosition = heldPosition
    }

    /// The finger lifts. `velocity` (seconds of music per second) starts a coast if fast enough.
    func endScrub(velocity: Double = 0) {
        guard isScrubbing else { return }
        isScrubbing = false
        if let coast = ScrubInertia(position: heldPosition, velocity: velocity, at: now(), reduceMotion: reduceMotion),
           heldPosition > 0 || velocity > 0, heldPosition < duration || velocity < 0 {
            inertia = coast
            startMonitor()
        } else {
            settleScrub(resume: true)
        }
    }

    /// Ends a scrub or coast where it is: the engine moves there and playback resumes if it held.
    private func settleScrub(resume: Bool) {
        let final = position
        inertia = nil
        isScrubbing = false
        heldPosition = final
        displayPosition = final
        engine?.setPlaybackTime(final)
        let shouldResume = resume && resumesAfterScrub
        resumesAfterScrub = false
        stopMonitorIfIdle()
        if shouldResume {
            start(rewindingAtEnd: false)
        }
    }

    // MARK: - PlaybackTransport (audio session interruptions / route changes)

    func pausePlayback() {
        if isScrubbing || isCoasting {
            settleScrub(resume: false)
        }
        pause()
    }

    func resumePlayback() {
        start(rewindingAtEnd: false)
    }

    var hasPendingResume: Bool { resumesAfterScrub }

    /// Re-anchors the clock with the new route's latency (from where the roll is now, so the
    /// picture never jumps backwards; it waits for the delayed sound instead).
    func outputRouteChanged() {
        guard isPlaying, let engine else { return }
        let current = position
        clock.start(at: current, latency: engine.outputLatency, duration: duration)
    }

    // MARK: - Monitoring

    /// Advances what moves on its own: ends playback at the end of the piece, ends a coast, and
    /// refreshes `displayPosition`. Runs every `monitorInterval` while needed; tests call it directly.
    func tick() {
        if isPlaying {
            let current = position
            if current >= duration - 0.0005 {
                pause()
                heldPosition = duration
                displayPosition = duration
                engine?.setPlaybackTime(duration)
            } else if engine?.isPlaying == false {
                // The audio stopped underneath us (e.g. the engine was released): follow it.
                pause()
            } else {
                displayPosition = current
            }
        } else if let inertia {
            let current = position
            if inertia.isFinished(at: now()) || current <= 0 || current >= duration {
                settleScrub(resume: true)
            } else {
                displayPosition = current
            }
        }
    }

    private func startMonitor() {
        guard monitor == nil else { return }
        monitor = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: Self.monitorInterval)
                guard let self, !Task.isCancelled else { return }
                self.tick()
            }
        }
    }

    private func stopMonitorIfIdle() {
        guard !isMoving else { return }
        monitor?.cancel()
        monitor = nil
    }

    private func clamp(_ time: Double) -> Double {
        min(max(time, 0), duration)
    }
}
