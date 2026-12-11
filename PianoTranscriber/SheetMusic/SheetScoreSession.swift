//
//  SheetScoreSession.swift
//  PianoTranscriber
//
//  One player screen's scoring of its transcription, shared by the sheet music screen and the
//  piano roll's bar lines. A request with the same title and corrections joins the scoring already
//  under way, or gets the sheet scored last, so opening the sheet after the roll scored, or coming
//  back to the roll after a correction was made in the sheet, never scores twice. The roll's bars
//  are read from the very sheet the sheet screen shows (`ScoreBars(sheet:)`).
//
//  Ownership: the player screen owns the session (one transcription, one record); the scorer
//  (`SheetMusicEngine.shared`) stays app-wide so its models stay loaded. Scoring runs in a task of
//  the session, not of a screen: a screen that goes away (the roll when the sheet is pushed) only
//  stops waiting, and the scoring goes on for the next request. Scoring nobody waits for any more
//  is cancelled when other scoring starts, and everything when the session is released.
//

import Foundation
import os

@MainActor
final class SheetScoreSession {
    /// What is scored: one decoded transcription, and where its beat tracker output is saved.
    struct Subject {
        var transcription: Transcription
        var noteOffsets: NoteOffsets
        /// The events bytes `transcription` was decoded from (what saved beats are keyed by).
        var eventsData: Data
        /// Reads the saved beat tracker output (`TranscriptionRecord.scorerBeats`), off the main actor.
        var loadBeats: (@Sendable () async -> Data?)?
        /// Saves beat tracker output (`StoredScorerBeats`, encoded) with the transcription; false
        /// if it could not be saved.
        var saveBeats: (@MainActor (Data) -> Bool)?
    }

    enum SessionError: Error {
        /// Asked before the transcription was loaded.
        case noTranscription
    }

    /// Set once the transcription is loaded. Another transcription drops everything of the last.
    var subject: Subject? {
        didSet {
            if subject?.transcription.id != oldValue?.transcription.id || subject?.noteOffsets != oldValue?.noteOffsets {
                reset()
            }
        }
    }

    let engine: SheetMusicEngine
    /// How many sheets are kept once scored (each holds its MusicXML and results).
    static let finishedCapacity = 2
    /// How many scorings were started (tests and measurements).
    private(set) var scoringsStarted = 0

    init(engine: SheetMusicEngine = .shared) {
        self.engine = engine
    }

    deinit {
        running.cancelAll()
    }

    // MARK: Requests

    /// The sheet last scored for `title` and `corrections`, if it is still held. Scores nothing.
    func finishedSheet(title: String, corrections: ScoreCorrections) -> ScoredSheet? {
        guard let subject, let key = try? Key(subject, title: title, corrections: corrections) else { return nil }
        return finished.last { $0.key == key }?.sheet
    }

    /// True while scoring for `title` and `corrections` is under way.
    func isScoring(title: String, corrections: ScoreCorrections) -> Bool {
        guard let subject, let key = try? Key(subject, title: title, corrections: corrections) else { return false }
        return jobs[key] != nil
    }

    /// The transcription scored with `corrections`: the sheet already scored for them, or the
    /// scoring under way for them, or a new scoring at `priority` (a caller of higher priority
    /// that joins raises it). `progress` is called on the main actor, at once with the last stage
    /// reached when joining. A cancelled caller returns at once (`CancellationError`); the
    /// scoring goes on for the next request.
    func sheet(title: String, corrections: ScoreCorrections, priority: TaskPriority = .userInitiated,
               progress: @escaping @Sendable (SheetMusicProgress) -> Void = { _ in }) async throws -> ScoredSheet {
        guard let subject else { throw SessionError.noTranscription }
        let key = try Key(subject, title: title, corrections: corrections)
        if let hit = finished.last(where: { $0.key == key }) { return hit.sheet }
        try Task.checkCancellation()
        let job = jobs[key] ?? start(key, subject: subject, title: title, corrections: corrections, priority: priority)
        if priority > job.priority {
            // Awaiting the task from a task of this priority raises it (though not every thread
            // the scorer's work runs on: the roll asks at the sheet's priority for that reason).
            let task = job.task
            Task.detached(priority: priority) { _ = try? await task.value }
        }
        let waiter = Waiter(progress: progress)
        job.waiters.append(waiter)
        if let last = job.lastProgress { progress(last) }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { waiter.install($0) }
        } onCancel: {
            // Synchronously: scoring started right after no longer counts this caller.
            waiter.resume(with: .failure(CancellationError()))
        }
    }

    // MARK: Renditions

    /// How many renditions are kept (each holds a MusicXML document).
    static let renditionCapacity = 4
    private var renditions: [SheetRendition] = []
    private var writing: [RenditionKey: Task<SheetRendition, any Error>] = [:]

    private struct RenditionKey: Hashable {
        var sheet: UUID
        var key: SheetRendition.Key
    }

    /// `sheet` written with `key` (see `ScoredSheet.rendition`): the one written last for them, the
    /// writing under way, or a new writing off the main actor. A cancelled caller stops waiting; the
    /// writing goes on (it takes well under a second) and is kept for the next request.
    func rendition(of sheet: ScoredSheet, _ key: SheetRendition.Key) async throws -> SheetRendition {
        if let hit = renditions.last(where: { $0.matches(sheet: sheet, key: key) }) { return hit }
        let id = RenditionKey(sheet: sheet.id, key: key)
        let task = writing[id] ?? Task.detached(priority: .userInitiated) { try sheet.rendition(key) }
        writing[id] = task
        let rendition: SheetRendition
        do {
            rendition = try await task.value
        } catch {
            if writing[id] == task { writing[id] = nil }
            throw error
        }
        if writing[id] == task {
            writing[id] = nil
            renditions.removeAll { $0.matches(sheet: sheet, key: key) }
            renditions.append(rendition)
            if renditions.count > Self.renditionCapacity { renditions.removeFirst(renditions.count - Self.renditionCapacity) }
        }
        try Task.checkCancellation()
        return rendition
    }

    /// The rendition of `sheet` with `key` if it is held. Writes nothing.
    func finishedRendition(of sheet: ScoredSheet, _ key: SheetRendition.Key) -> SheetRendition? {
        renditions.last { $0.matches(sheet: sheet, key: key) }
    }

    // MARK: Jobs

    /// A scoring's identity: the transcription (a decoded value's id; its events are the
    /// subject's), how its offsets are read, the title the MusicXML carries and the corrections
    /// (canonically encoded).
    private struct Key: Hashable, Sendable {
        var transcription: UUID
        var offsets: NoteOffsets
        var title: String
        var corrections: Data

        init(_ subject: Subject, title: String, corrections: ScoreCorrections) throws {
            transcription = subject.transcription.id
            offsets = subject.noteOffsets
            self.title = title
            self.corrections = try corrections.encoded()
        }
    }

    private final class Job {
        let id: Int
        let priority: TaskPriority
        let task: Task<ScoredSheet, any Error>
        /// The callers that asked for it (those still waiting have not been resumed).
        var waiters: [Waiter] = []
        var lastProgress: SheetMusicProgress?

        init(id: Int, priority: TaskPriority, task: Task<ScoredSheet, any Error>) {
            self.id = id
            self.priority = priority
            self.task = task
        }

        var isAwaited: Bool { waiters.contains { $0.isWaiting } }

        func resumeAll(with result: Result<ScoredSheet, any Error>) {
            for waiter in waiters { waiter.resume(with: result) }
            waiters = []
        }
    }

    /// What is known of the beat tracker output saved with the transcription.
    private enum SavedBeats: Equatable, Sendable {
        case unknown
        /// Saved under this key, or nothing saved (nil).
        case known(Data?)
    }

    private var jobs: [Key: Job] = [:]
    /// The sheets scored last, newest last.
    private var finished: [(key: Key, sheet: ScoredSheet)] = []
    private var savedBeats = SavedBeats.unknown
    private var nextID = 0
    private let running = RunningTasks()

    private func start(_ key: Key, subject: Subject, title: String, corrections: ScoreCorrections,
                       priority: TaskPriority) -> Job {
        // Scoring nobody waits for any more makes way. It leaves the table before it is cancelled,
        // so a later request for it starts afresh instead of joining a cancelled task.
        for (other, job) in jobs where !job.isAwaited {
            jobs[other] = nil
            running.remove(job.id)
            job.task.cancel()
            job.resumeAll(with: .failure(CancellationError()))
        }
        nextID += 1
        let id = nextID
        scoringsStarted += 1
        let work = Work(engine: engine, transcription: subject.transcription, noteOffsets: subject.noteOffsets,
                        title: title, corrections: corrections, eventsData: subject.eventsData,
                        loadBeats: subject.loadBeats, savedBeats: savedBeats)
        let task = Task.detached(priority: priority) { [weak self] () async throws -> ScoredSheet in
            do {
                let outcome = try await work.run { stage in
                    Task { @MainActor in self?.publish(stage, key: key, job: id) }
                }
                // Recorded before any caller gets the sheet, so the next request finds it.
                await self?.finish(key, job: id, outcome: outcome)
                return outcome.sheet
            } catch {
                await self?.fail(key, job: id, error: error)
                throw error
            }
        }
        let job = Job(id: id, priority: priority, task: task)
        jobs[key] = job
        running.insert(id, task)
        return job
    }

    private func publish(_ stage: SheetMusicProgress, key: Key, job id: Int) {
        guard let job = jobs[key], job.id == id else { return }
        job.lastProgress = stage
        for waiter in job.waiters where waiter.isWaiting { waiter.progress(stage) }
    }

    /// Only the job in the table commits: one superseded (cancelled, or dropped with its subject)
    /// that finished anyway changes nothing.
    private func finish(_ key: Key, job id: Int, outcome: Work.Outcome) {
        guard let job = jobs[key], job.id == id else { return }
        jobs[key] = nil
        running.remove(id)
        finished.removeAll { $0.key == key }
        finished.append((key, outcome.sheet))
        if finished.count > Self.finishedCapacity { finished.removeFirst(finished.count - Self.finishedCapacity) }
        if let found = outcome.savedBeats { savedBeats = found }
        if let data = outcome.beatsToSave, let save = subject?.saveBeats, save(data) {
            savedBeats = .known(outcome.beatsKey)
        }
        job.resumeAll(with: .success(outcome.sheet))
    }

    private func fail(_ key: Key, job id: Int, error: any Error) {
        guard let job = jobs[key], job.id == id else { return }
        jobs[key] = nil
        running.remove(id)
        job.resumeAll(with: .failure(error))
    }

    private func reset() {
        for job in jobs.values {
            job.task.cancel()
            job.resumeAll(with: .failure(CancellationError()))
        }
        jobs = [:]
        running.cancelAll()
        finished = []
        renditions = []
        writing = [:]
        savedBeats = .unknown
    }

    // MARK: Work

    /// One scoring, off the main actor: the saved beat tracker output is read (only when the engine
    /// lacks it, or what is saved is not known yet) and handed to the engine in the same call that
    /// scores, and what the engine computed is encoded for saving.
    private struct Work: Sendable {
        struct Outcome: Sendable {
            var sheet: ScoredSheet
            var beatsKey: Data
            /// What was found saved, if it was read.
            var savedBeats: SavedBeats?
            /// Encoded `StoredScorerBeats` to save, nil if what is saved is current.
            var beatsToSave: Data?
        }

        var engine: SheetMusicEngine
        var transcription: Transcription
        var noteOffsets: NoteOffsets
        var title: String
        var corrections: ScoreCorrections
        var eventsData: Data
        var loadBeats: (@Sendable () async -> Data?)?
        var savedBeats: SavedBeats

        func run(progress: @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> Outcome {
            let beatsKey = ScoreStoreKey.beats(eventsData: eventsData)
            var stored: StoredScorerBeats?
            var storedKey: Data?
            var found: SavedBeats?
            if let loadBeats {
                let hasBeats = await engine.hasBeats(for: transcription, noteOffsets: noteOffsets)
                if case .known(let key) = savedBeats, hasBeats || key == nil {
                    storedKey = key
                } else {
                    stored = StoredScorerBeats.decode(await loadBeats(), key: beatsKey)
                    storedKey = stored?.key
                    found = .known(storedKey)
                }
            }
            try Task.checkCancellation()
            let outcome = try await engine.scoredSheet(for: transcription, noteOffsets: noteOffsets, title: title,
                                                       corrections: corrections, storedBeats: stored, storedKey: storedKey,
                                                       beatsKey: beatsKey, progress: progress)
            var toSave: Data?
            if loadBeats != nil, let beats = outcome.beatsToStore {
                toSave = try? StoredScorerBeats(key: beatsKey, beats: beats).encoded()
            }
            return Outcome(sheet: outcome.sheet, beatsKey: beatsKey, savedBeats: found, beatsToSave: toSave)
        }
    }
}

/// A caller waiting for a job: resumed exactly once, by the job's end, the session dropping the
/// job, or the caller's cancellation (from any thread, so a job started right after a cancellation
/// sees the caller gone).
private final class Waiter: Sendable {
    let progress: @Sendable (SheetMusicProgress) -> Void
    private let state = OSAllocatedUnfairLock<(continuation: CheckedContinuation<ScoredSheet, any Error>?,
                                               result: Result<ScoredSheet, any Error>?, done: Bool)>(
        uncheckedState: (nil, nil, false))

    init(progress: @escaping @Sendable (SheetMusicProgress) -> Void) {
        self.progress = progress
    }

    var isWaiting: Bool { state.withLock { !$0.done } }

    /// The continuation to resume; resumed at once if the outcome came first.
    func install(_ continuation: CheckedContinuation<ScoredSheet, any Error>) {
        let early = state.withLockUnchecked { s -> Result<ScoredSheet, any Error>? in
            if let result = s.result { return result }
            s.continuation = continuation
            return nil
        }
        if let early { continuation.resume(with: early) }
    }

    func resume(with result: Result<ScoredSheet, any Error>) {
        let continuation = state.withLockUnchecked { s -> CheckedContinuation<ScoredSheet, any Error>?? in
            guard !s.done else { return nil }
            s.done = true
            s.result = result
            defer { s.continuation = nil }
            return .some(s.continuation)
        }
        if case .some(.some(let continuation)) = continuation { continuation.resume(with: result) }
    }
}

/// The session's tasks, for cancelling them all when it is released (`deinit` is not on the main actor).
private final class RunningTasks: Sendable {
    private let tasks = OSAllocatedUnfairLock<[Int: Task<ScoredSheet, any Error>]>(initialState: [:])

    func insert(_ id: Int, _ task: Task<ScoredSheet, any Error>) {
        tasks.withLock { $0[id] = task }
    }

    func remove(_ id: Int) {
        tasks.withLock { _ = $0.removeValue(forKey: id) }
    }

    func cancelAll() {
        let all = tasks.withLock { tasks in
            defer { tasks = [:] }
            return Array(tasks.values)
        }
        for task in all { task.cancel() }
    }
}
