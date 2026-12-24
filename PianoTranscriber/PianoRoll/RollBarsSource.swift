//
//  RollBarsSource.swift
//  PianoTranscriber
//
//  Gets the printed score's bars for the piano roll: from what was saved with the transcription
//  when that is current, otherwise from the player's `SheetScoreSession` (the sheet the sheet
//  screen scored or shows, or one scored in the background for the roll, written with the piece's
//  options as the sheet screen reads it) and saving the result.
//  Never on the main actor beyond publishing; never blocks playback or drawing; bars that do not
//  belong to the current transcription and corrections are never shown. Where scoring is risky
//  (`ScoringMemory`), it is left to the user: `risk` says so instead.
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
    /// Why the bars are not being scored, until the user goes ahead (`SheetScoreSession.acceptRisk`,
    /// then `update` again) or dismisses it.
    private(set) var risk: ScoringRisk?
    @ObservationIgnored private var isRiskDismissed = false

    /// What `bars` were computed for (the events bytes and stored corrections, compared as is),
    /// and their key; the request that failed (not retried until something changes).
    @ObservationIgnored private var shownInput: (events: Data, corrections: Data?, options: ScoreOptions)?
    @ObservationIgnored private var barsKey: Data?
    @ObservationIgnored private var failedKey: Data?
    /// The latest `update`: an older one that resumes after a newer started changes nothing.
    @ObservationIgnored private var generation = 0

    /// What the bars are for. Plain values (read from the record on the main actor).
    struct Request: Sendable {
        var title: String
        /// The piece's options and composer (the bars of the score as the sheet screen reads it).
        var options = ScoreOptions()
        var composer = ""
        /// The events bytes the session's transcription was decoded from.
        var eventsData: Data
        /// The record's stored corrections.
        var corrections: Data?
        /// The record's `scoreBars`.
        var storedBars: Data?
    }

    /// How long new scoring waits after the roll appears, so staging audio and the first frames go first.
    @ObservationIgnored var coldStartDelay: Duration = .milliseconds(400)

    /// Shows the bars for `request`: at once if they are current (in memory or saved) or the sheet
    /// for them was already scored in `session`, else after `session` scored it (`saveBars` then
    /// stores them). Run from a `.task(id:)`: cancelling it stops the waiting (the session decides
    /// whether the scoring goes on).
    func update(_ request: Request, session: SheetScoreSession, saveBars: @MainActor (Data) -> Void) async {
        generation += 1
        let generation = generation
        isScoring = false
        risk = nil
        func isCurrent() -> Bool { !Task.isCancelled && generation == self.generation }
        // Bars for other input are hidden before anything is awaited.
        if let shown = shownInput,
           shown.events != request.eventsData || shown.corrections != request.corrections || shown.options != request.options {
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
        // Scored already (by the sheet, or earlier here): even after this request failed before.
        if let sheet = session.finishedSheet(title: request.title, corrections: keys.corrections) {
            await show(sheet, keys: keys, request: request, session: session, isCurrent: isCurrent, saveBars: saveBars)
            return
        }
        hide()
        // A request that failed is not retried until something changes, unless the sheet is
        // scoring it again now: then the roll waits for that.
        guard failedKey != keys.bars || session.isScoring(title: request.title, corrections: keys.corrections) else { return }
        isScoring = true
        defer { if generation == self.generation { isScoring = false } }
        do {
            try await Task.sleep(for: coldStartDelay)
            guard isCurrent() else { return }
            if let risk = session.riskOfScoring(title: request.title, corrections: keys.corrections) {
                if !isRiskDismissed { self.risk = risk }
                return
            }
            // At the sheet's priority, not in the background: the sheet opened meanwhile joins this
            // scoring, and raising a utility task's priority does not reach the scorer's worker
            // threads (measured: joining utility work took up to twice as long as scoring afresh).
            let sheet = try await session.sheet(title: request.title, corrections: keys.corrections, priority: .userInitiated)
            guard isCurrent() else { return }
            await show(sheet, keys: keys, request: request, session: session, isCurrent: isCurrent, saveBars: saveBars)
        } catch {
            if isCurrent(), !(error is CancellationError) { failedKey = keys.bars }
        }
    }

    /// The user does not want the bars now: this player does not bring it up again.
    func dismissRisk() {
        isRiskDismissed = true
        risk = nil
    }

    private func show(_ sheet: ScoredSheet, keys: Keys, request: Request, session: SheetScoreSession, isCurrent: () -> Bool,
                      saveBars: @MainActor (Data) -> Void) async {
        let key = SheetRendition.Key(notes: request.options.notes, foldRepeats: request.options.foldRepeats,
                                     title: request.title, composer: request.composer)
        guard let rendition = try? await session.rendition(of: sheet, key), isCurrent() else { return }
        let (bars, data) = await Self.bars(of: rendition, key: keys.bars)
        guard isCurrent() else { return }
        publish(bars, key: keys.bars, input: request)
        if let data { saveBars(data) }
    }

    private func hide() {
        bars = nil
        barsKey = nil
        shownInput = nil
    }

    private func publish(_ new: ScoreBars, key: Data, input: Request) {
        barsKey = key
        shownInput = (input.eventsData, input.corrections, input.options)
        failedKey = nil
        guard new != bars else { return }
        bars = new
        arrivalTime = Date.timeIntervalSinceReferenceDate
    }

    struct Keys: Sendable {
        var bars: Data
        var corrections: ScoreCorrections
    }

    @concurrent
    static func keys(for request: Request) async -> Keys {
        let corrections = ScoreStoreKey.appliedCorrections(request.corrections)
        return Keys(bars: ScoreStoreKey.bars(eventsData: request.eventsData, corrections: corrections, options: request.options),
                    corrections: corrections)
    }

    @concurrent
    static func decodeBars(_ data: Data?, key: Data) async -> ScoreBars? {
        StoredScoreBars.bars(from: data, key: key)
    }

    /// The printed bars of `sheet` (every note), and them encoded for saving.
    @concurrent
    static func bars(of sheet: ScoredSheet, key: Data) async -> (ScoreBars, Data?) {
        let bars = sheet.bars
        return (bars, try? StoredScoreBars(key: key, bars: bars).encoded())
    }

    /// The printed bars of `rendition`, and them encoded for saving.
    @concurrent
    static func bars(of rendition: SheetRendition, key: Data) async -> (ScoreBars, Data?) {
        let bars = rendition.bars
        return (bars, try? StoredScoreBars(key: key, bars: bars).encoded())
    }
}
