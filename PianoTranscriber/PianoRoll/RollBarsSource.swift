//
//  RollBarsSource.swift
//  PianoTranscriber
//
//  Gets the printed score's bars for the piano roll: from what was saved with the transcription
//  when that is current, otherwise by scoring it in the background (on the shared
//  `SheetMusicEngine`, the same call as the sheet) and saving the result. Never on the main
//  actor beyond publishing; never blocks playback or drawing; bars that do not belong to the
//  current transcription and corrections are never shown.
//

import Foundation
import Observation

@MainActor
@Observable
final class RollBarsSource {
    /// `@AppStorage` key of the user's bar lines toggle (on by default).
    static let visibilityKey = "pianoRoll.barLines"

    /// The bars to draw, nil while unknown (or the piece could not be scored).
    private(set) var bars: ScoreBars?
    /// When `bars` arrived (reference-date seconds), for the fade-in.
    private(set) var arrivalTime: TimeInterval = 0
    /// True while scoring for the roll is under way.
    private(set) var isScoring = false

    /// What `bars` were computed for (the events bytes and stored corrections, compared as is),
    /// and their key; the request that failed (not retried until something changes).
    @ObservationIgnored private var shownInput: (events: Data, corrections: Data?)?
    @ObservationIgnored private var barsKey: Data?
    @ObservationIgnored private var failedKey: Data?
    /// The latest `update`: an older one that resumes after a newer started changes nothing.
    @ObservationIgnored private var generation = 0

    /// What the bars are for. Plain values (read from the record on the main actor).
    struct Request: Sendable {
        /// Decoded from `eventsData`.
        var transcription: Transcription
        var title: String
        /// The events bytes `transcription` was decoded from.
        var eventsData: Data
        /// The record's stored corrections.
        var corrections: Data?
        /// The record's `scoreBars`.
        var storedBars: Data?
    }

    /// Where results are saved and the stored beat tracker output is read (main actor: SwiftData).
    struct Storage {
        var loadBeats: @MainActor () -> Data?
        var saveBars: @MainActor (Data) -> Void
        var saveBeats: @MainActor (Data) -> Void
    }

    /// How long cold scoring waits after the roll appears, so staging audio and the first frames go first.
    @ObservationIgnored var coldStartDelay: Duration = .milliseconds(400)
    @ObservationIgnored var engine: SheetMusicEngine = .shared

    /// Shows the bars for `request`: at once if they are current (in memory or saved), else after
    /// scoring. Run from a `.task(id:)`: cancelling it cancels the scoring.
    func update(_ request: Request, storage: Storage) async {
        generation += 1
        let generation = generation
        isScoring = false
        func isCurrent() -> Bool { !Task.isCancelled && generation == self.generation }
        // Bars for other input are hidden before anything is awaited.
        if let shown = shownInput, shown.events != request.eventsData || shown.corrections != request.corrections {
            hide()
        }
        let keys = await Self.keys(for: request)
        guard isCurrent() else { return }
        if keys.bars == barsKey, bars != nil { return }
        let stored = await Self.decodeBars(request.storedBars, key: keys.bars)
        guard isCurrent() else { return }
        if let stored {
            publish(stored, key: keys.bars, input: request)
            return
        }
        hide()
        guard failedKey != keys.bars else { return }
        isScoring = true
        defer { if generation == self.generation { isScoring = false } }
        do {
            try await Task.sleep(for: coldStartDelay)
            let storedBeatsData = storage.loadBeats()
            let storedBeats = await Self.decodeBeats(storedBeatsData, key: keys.beats)
            guard isCurrent() else { return }
            let engine = engine
            let noteOffsets = SheetMusicPipeline.noteOffsets(for: request.transcription.noteEnd)
            let work = Task.detached(priority: .utility) {
                try await engine.bars(for: request.transcription, noteOffsets: noteOffsets, title: request.title,
                                      corrections: keys.corrections, storedBeats: storedBeats, beatsKey: keys.beats)
            }
            let outcome = try await withTaskCancellationHandler {
                try await work.value
            } onCancel: {
                work.cancel()
            }
            guard isCurrent() else { return }
            publish(outcome.bars, key: keys.bars, input: request)
            let encoded = await Self.encode(bars: outcome.bars, key: keys.bars, beats: outcome.beatsToStore, beatsKey: keys.beats)
            guard isCurrent() else { return }
            if let data = encoded.bars { storage.saveBars(data) }
            if let data = encoded.beats { storage.saveBeats(data) }
        } catch {
            if isCurrent(), !(error is CancellationError) { failedKey = keys.bars }
        }
    }

    private func hide() {
        bars = nil
        barsKey = nil
        shownInput = nil
    }

    private func publish(_ new: ScoreBars, key: Data, input: Request) {
        barsKey = key
        shownInput = (input.eventsData, input.corrections)
        failedKey = nil
        guard new != bars else { return }
        bars = new
        arrivalTime = Date.timeIntervalSinceReferenceDate
    }

    struct Keys: Sendable {
        var bars: Data
        var beats: Data
        var corrections: ScoreCorrections
    }

    @concurrent
    static func keys(for request: Request) async -> Keys {
        let corrections = ScoreStoreKey.appliedCorrections(request.corrections)
        return Keys(bars: ScoreStoreKey.bars(eventsData: request.eventsData, corrections: corrections),
                    beats: ScoreStoreKey.beats(eventsData: request.eventsData), corrections: corrections)
    }

    @concurrent
    static func decodeBars(_ data: Data?, key: Data) async -> ScoreBars? {
        StoredScoreBars.bars(from: data, key: key)
    }

    @concurrent
    static func decodeBeats(_ data: Data?, key: Data) async -> StoredScorerBeats? {
        StoredScorerBeats.decode(data, key: key)
    }

    @concurrent
    static func encode(bars: ScoreBars, key: Data, beats: SheetMusicPipeline.FoundBeats?,
                       beatsKey: Data) async -> (bars: Data?, beats: Data?) {
        (try? StoredScoreBars(key: key, bars: bars).encoded(),
         try? beats.map { try StoredScorerBeats(key: beatsKey, beats: $0).encoded() })
    }

    /// Before the sheet opens: hands the engine the saved beat tracker output, so its first score in
    /// this session skips that network. Returns once the engine has it (or it does not apply).
    /// Harmless if the engine already has it or it is stale.
    static func prepareSheet(transcription: Transcription, eventsData: Data, storedBeats: Data?,
                             engine: SheetMusicEngine = .shared) async {
        guard storedBeats != nil else { return }
        let task = Task.detached(priority: .userInitiated) {
            let key = ScoreStoreKey.beats(eventsData: eventsData)
            guard let stored = StoredScorerBeats.decode(storedBeats, key: key) else { return }
            await engine.restoreBeats(stored, key: key, for: transcription,
                                      noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd))
        }
        await task.value
    }
}
