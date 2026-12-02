//
//  ProcessingStage.swift
//  PianoTranscriber
//
//  What the transcribing screen shows for each stage of a run, paced so that stages of a short
//  clip don't flicker past, without ever holding back the result.
//

import Foundation
import Observation

/// The stages of a transcription as the transcribing screen shows them, in order.
enum ProcessingStage: Int, Comparable, CaseIterable, Sendable {
    /// Reading the audio (and recording, on the recording screen).
    case listening
    /// The model runs; progress fills the keys.
    case thinking
    /// Turning the model's output into notes.
    case writing
    /// The result is ready: a short beat before the player.
    case done

    /// The stage `progress` belongs to, or nil for `.notRunning` (copying the file before the
    /// model runs, or saving after it), which keeps whatever is showing.
    init?(_ progress: InferenceProgress) {
        switch progress {
        case .notRunning: return nil
        case .loadingAudio: self = .listening
        case .inferring: self = .thinking
        case .stiching, .eventizing: self = .writing
        }
    }

    static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

    var next: ProcessingStage { ProcessingStage(rawValue: rawValue + 1) ?? .done }
}

extension InferenceProgress {
    /// The model's progress, 0...1, while it runs.
    var inferenceFraction: Double? {
        if case .inferring(let fraction) = self { fraction } else { nil }
    }
}

/// A progress value that only moves forward within a run and stays within 0...1.
struct MonotonicProgress: Equatable, Sendable {
    private(set) var value: Double = 0

    mutating func update(_ newValue: Double) {
        guard newValue.isFinite else { return }
        value = max(value, min(max(newValue, 0), 1))
    }

    mutating func reset() {
        value = 0
    }
}

/// Paces the shown stage behind the real one: each stage stays up at least `minimumDisplay`
/// seconds, stepping one stage at a time, so a fast stage is still seen. Stages never go back.
/// `.done` is shown the moment it arrives, skipping anything still waiting, so pacing never
/// delays the result.
struct StagePacer: Equatable, Sendable {
    static let defaultMinimumDisplay: TimeInterval = 0.5

    let minimumDisplay: TimeInterval
    private(set) var shown: ProcessingStage
    private(set) var shownAt: TimeInterval
    /// The furthest stage the run has reached.
    private(set) var latest: ProcessingStage

    init(minimumDisplay: TimeInterval = Self.defaultMinimumDisplay, start: ProcessingStage = .listening, at now: TimeInterval) {
        self.minimumDisplay = minimumDisplay
        shown = start
        shownAt = now
        latest = start
    }

    /// The run reached `stage` at `now`.
    mutating func receive(_ stage: ProcessingStage, at now: TimeInterval) {
        latest = max(latest, stage)
        advance(at: now)
    }

    /// Steps the shown stage towards the real one if it has been up long enough.
    mutating func advance(at now: TimeInterval) {
        guard shown < latest else { return }
        if latest == .done {
            shown = .done
            shownAt = now
        } else if now - shownAt >= minimumDisplay - 0.001 {
            shown = shown.next
            shownAt = now
        }
    }

    /// When `advance` should be called next, or nil when the shown stage has caught up.
    var nextAdvance: TimeInterval? {
        shown < latest ? shownAt + minimumDisplay : nil
    }
}

/// Drives the transcribing screen: the paced stage and the model's progress (never backwards),
/// both starting over for each run. A result shows "done" at once; the screen fades out to the
/// player while the cat flashes, so nothing is added to the run's time.
@MainActor
@Observable
final class ProcessingPresenter {
    private(set) var stage: ProcessingStage = .listening
    /// Fraction of the keys lit: the model's progress while thinking, full after.
    private(set) var progress: Double = 0

    /// The run being shown (see `ImportController.run`), or nil before the first.
    @ObservationIgnored private(set) var run: Int?
    @ObservationIgnored private var pacer: StagePacer
    @ObservationIgnored private var modelProgress = MonotonicProgress()
    @ObservationIgnored private var advanceTask: Task<Void, Never>?
    @ObservationIgnored private let minimumStageDisplay: TimeInterval
    @ObservationIgnored private let now: @MainActor () -> TimeInterval

    init(
        minimumStageDisplay: TimeInterval = StagePacer.defaultMinimumDisplay,
        now: @escaping @MainActor () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.minimumStageDisplay = minimumStageDisplay
        self.now = now
        pacer = StagePacer(minimumDisplay: minimumStageDisplay, at: now())
    }

    /// Starts over at listening (the screen is shown again).
    func reset() {
        advanceTask?.cancel()
        advanceTask = nil
        pacer = StagePacer(minimumDisplay: minimumStageDisplay, at: now())
        modelProgress.reset()
        publish()
    }

    /// Run `id` started: copying a file, or a recording handed off. Each stage's minimum time
    /// counts from here, so "Listening…" is seen after a recording too, and a queued file does
    /// not keep the previous one's "Done" while it is copied.
    func start(run id: Int) {
        guard id != run else { return }
        run = id
        reset()
    }

    /// The transcriber reported `progress` for the current run.
    func observe(_ progress: InferenceProgress) {
        guard let stage = ProcessingStage(progress) else { return }
        if let fraction = progress.inferenceFraction {
            modelProgress.update(fraction)
        } else if stage > .thinking {
            modelProgress.update(1)
        }
        pacer.receive(stage, at: now())
        publish()
        scheduleAdvance()
    }

    /// Run `id` finished with a result: done shows at once, skipping anything still waiting. A
    /// result of an earlier run than the one showing (the next one started in the same turn)
    /// is ignored.
    func showResult(ofRun id: Int) {
        if let run, id < run { return }
        run = id
        advanceTask?.cancel()
        advanceTask = nil
        modelProgress.update(1)
        pacer.receive(.done, at: now())
        publish()
    }

    private func publish() {
        if stage != pacer.shown {
            stage = pacer.shown
        }
        let shownProgress: Double = switch pacer.shown {
        case .listening: 0
        case .thinking: modelProgress.value
        case .writing, .done: 1
        }
        if progress != shownProgress {
            progress = shownProgress
        }
    }

    private func scheduleAdvance() {
        advanceTask?.cancel()
        advanceTask = nil
        guard let at = pacer.nextAdvance else { return }
        let delay = max(0, at - now())
        advanceTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(delay))
            guard !Task.isCancelled, let self else { return }
            self.pacer.advance(at: self.now())
            self.publish()
            self.scheduleAdvance()
        }
    }
}
