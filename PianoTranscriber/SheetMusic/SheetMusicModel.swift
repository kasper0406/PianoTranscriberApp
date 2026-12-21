//
//  SheetMusicModel.swift
//  PianoTranscriber
//
//  State of the sheet music screen: scoring, the corrections being adjusted, undo, and
//  re-scoring after each change. Changes are made one at a time: while one is being scored no
//  other change is accepted, and one that fails puts back the corrections last scored.
//
//  The score is read as a rendition of the scored sheet (`SheetRendition`: the piece's options,
//  title and composer); adjusting always shows the sheet itself, every note, in the bars the
//  corrections are made in.
//

import Foundation
import Observation
import os

@MainActor
@Observable
final class SheetMusicModel {
    typealias Score = @Sendable (ScoreCorrections, @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> ScoredSheet
    /// Writes a scored sheet for reading (the player's `SheetScoreSession` caches them).
    typealias Render = @Sendable (ScoredSheet, SheetRendition.Key) async throws -> SheetRendition

    enum Phase {
        case scoring(SheetMusicProgress?)
        /// Nothing is scored until the user goes ahead (`acceptRisk`).
        case risky(ScoringRisk)
        case failed(String)
        case ready
    }

    /// Plain words for a change the beats can't take.
    static let infeasibleMessage = "That doesn't fit the beats here."
    /// A change that was scored but could not be stored with the transcription.
    static let unsavedMessage = "That change couldn't be saved."
    /// Why Adjust is unavailable for corrections a newer version of the app made.
    static let readOnlyMessage = "These corrections were made with a newer version of PianoTranscriber. Update the app to change them."

    private(set) var phase: Phase = .scoring(nil)
    /// The last scored sheet; kept on screen while a change is being scored.
    private(set) var sheet: ScoredSheet?
    /// What is applied (or being applied) now.
    private(set) var corrections: ScoreCorrections
    private(set) var undoStack: [ScoreCorrections] = []
    /// Progress of a re-score after a change, nil when none is running.
    private(set) var updating: SheetMusicProgress?
    /// A short message about the last change, such as a change that was undone because it can't work.
    var notice: String?
    /// Adjusting shows the sheet as scored (every note); reading shows the rendition.
    var isAdjusting = false {
        didSet { if isAdjusting != oldValue { displayChanged() } }
    }
    /// The piece's options (what the score prints when read, shared and exported).
    private(set) var options: ScoreOptions
    /// The title and composer the score is written with (a nil title: the one it was scored with).
    private(set) var title: String?
    private(set) var composer: String
    /// The sheet written for reading with the options, title and composer: always of `sheet`
    /// once it is current (`isRenditionCurrent`), else the last one while the next is written.
    private(set) var rendition: SheetRendition?
    /// True while a rendition is being written after the options, title or composer changed.
    private(set) var isWriting = false
    var selectedSection = 0
    /// Seconds the last re-score after a change took.
    private(set) var lastUpdateSeconds: Double?
    /// Stored corrections this version can't read: the score is shown without them, and they are
    /// never changed or overwritten (Adjust is unavailable).
    private(set) var ignoredNewerCorrections = false
    /// Stored corrections that could not be read at all (damaged): the score is shown without them,
    /// and they stay stored, untouched, until the user removes them.
    private(set) var ignoredUnreadableCorrections = false
    /// The score is shown without the stored corrections, which failed to score ("Show Without
    /// Corrections"): they stay stored, untouched, until the user removes them.
    private(set) var bypassingCorrections = false
    /// Adjust is unavailable: editing would overwrite stored corrections the score leaves out.
    var isReadOnly: Bool { ignoredNewerCorrections || ignoredUnreadableCorrections || bypassingCorrections }
    /// Why Adjust is unavailable, and whether removing the stored corrections (asked for
    /// explicitly) makes it available again.
    var readOnlyReason: (title: String, message: String, canRemove: Bool)? {
        if ignoredNewerCorrections { return ("Corrections from a newer version", Self.readOnlyMessage, false) }
        if ignoredUnreadableCorrections {
            return ("Corrections can't be read",
                    "The saved corrections to this piece are damaged, so the score is shown without them. Remove them to adjust the score again.", true)
        }
        if bypassingCorrections {
            return ("Shown without corrections",
                    "The score is shown without your corrections because they couldn't be scored. Remove them to adjust the score again, or try again later.", true)
        }
        return nil
    }
    /// Bumped whenever `document` changes (a new sheet or rendition, adjusting or not), so the
    /// view can tell when it has drawn it.
    private(set) var sheetRevision = 0

    private let score: Score
    private let risk: (ScoreCorrections) -> ScoringRisk?
    private let onAcceptRisk: () -> Void
    private let render: Render
    private let save: (ScoreCorrections) throws -> Void
    private let saveOptions: (ScoreOptions) throws -> Void
    private var renditionTask: Task<Void, Never>?
    private var renditionGeneration = 0
    private var scoreTask: Task<Void, Never>?
    private(set) var recoveryTask: Task<Void, Never>?
    private var generation = 0
    /// The scoring now running (load or change), nil when none is; progress from any other is dropped.
    private var running: Int?
    /// A change being scored: what to put back if it fails or is abandoned.
    private var pending: (corrections: ScoreCorrections, undoStack: [ScoreCorrections])?

    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// `stored` is what the library holds for the transcription (nil for none). `save` stores the
    /// corrections after a change was scored; if it throws, the change is undone.
    /// `options` are the piece's (`saveOptions` stores a change; if it throws, the change is not
    /// made). `render` writes a sheet for reading (default: here, off the main actor).
    /// `risk` says why to ask before scoring given corrections; it is told of a yes with
    /// `onAcceptRisk`, and then returns nil.
    init(stored: Data?, options: ScoreOptions = ScoreOptions(), title: String? = nil, composer: String = "",
         score: @escaping Score, render: Render? = nil,
         risk: @escaping (ScoreCorrections) -> ScoringRisk? = { _ in nil }, onAcceptRisk: @escaping () -> Void = {},
         save: @escaping (ScoreCorrections) throws -> Void,
         saveOptions: @escaping (ScoreOptions) throws -> Void = { _ in }) {
        self.score = score
        self.risk = risk
        self.onAcceptRisk = onAcceptRisk
        self.render = render ?? { sheet, key in try await Self.write(sheet, key) }
        self.save = save
        self.saveOptions = saveOptions
        self.options = options
        self.title = title
        self.composer = composer
        if let stored {
            do {
                corrections = try ScoreCorrections.decode(stored)
            } catch {
                Self.logger.error("Stored score corrections ignored: \(String(describing: error), privacy: .public)")
                corrections = ScoreCorrections()
                ignoredNewerCorrections = error as? ScoreCorrections.DecodingFailure != nil
                ignoredUnreadableCorrections = !ignoredNewerCorrections
            }
        } else {
            corrections = ScoreCorrections()
        }
    }

    var sections: [ScoreSection] { sheet?.sections ?? [] }
    /// The document on screen: the sheet while adjusting, its rendition while reading.
    var document: String? { isAdjusting ? sheet?.document : rendition?.document }
    /// The document to share and export: the rendition for reading.
    var readingDocument: String? { rendition?.document }
    /// The score for reading prints a passage once that was played twice.
    var foldsPassages: Bool { rendition?.bars.bars.contains { $0.pass != nil } ?? false }
    var canUndo: Bool { !undoStack.isEmpty && canEdit }
    /// The sheet includes every change made: nothing is still being scored.
    var isSheetUpToDate: Bool {
        guard case .ready = phase, sheet != nil else { return false }
        return pending == nil && updating == nil
    }
    /// The rendition is of the current sheet with the current options, title and composer.
    var isRenditionCurrent: Bool {
        guard let sheet, let rendition else { return false }
        return rendition.matches(sheet: sheet, key: renditionKey(for: sheet))
    }
    /// The score for reading includes every change and option: sharing waits for this, so a PDF
    /// or MusicXML never leaves out a change.
    var isUpToDate: Bool { isSheetUpToDate && isRenditionCurrent }
    /// A change can be made now: the score is ready, nothing is being scored, and the corrections
    /// are this version's. (The view also waits for the score to be drawn.)
    var canEdit: Bool { isSheetUpToDate && !isReadOnly }

    func renditionKey(for sheet: ScoredSheet) -> SheetRendition.Key {
        SheetRendition.Key(notes: options.notes, foldRepeats: options.foldRepeats, title: title ?? sheet.title,
                           composer: composer)
    }

    var selected: ScoreSection? {
        let all = sections
        return all.isEmpty ? nil : all[min(max(0, selectedSection), all.count - 1)]
    }

    // MARK: Scoring

    /// Scores the corrections last scored or saved (first load or "Try again"). A change still
    /// being scored is abandoned: it was never saved, so it is not shown either.
    func load() async {
        abandonPending()
        notice = nil
        bypassingCorrections = false
        generation += 1
        if let risk = risk(corrections) {
            phase = .risky(risk)
            return
        }
        phase = .scoring(nil)
        await run(generation: generation, wanted: corrections, isLoad: true)
    }

    /// The user goes ahead in spite of the risk; `load` then scores.
    func acceptRisk() {
        onAcceptRisk()
    }

    /// Runs `showWithoutCorrections` or `discardCorrections` for a button, until the screen goes
    /// away (`cancel`), as the view's own task does `load`.
    func recover(_ action: @escaping @MainActor (SheetMusicModel) async -> Void) {
        recoveryTask?.cancel()
        recoveryTask = Task { [weak self] in
            // A task cancelled before its first turn still runs its body.
            guard let self, !Task.isCancelled else { return }
            await action(self)
        }
    }

    /// After scoring with the stored corrections failed: shows the score without them, leaving
    /// them stored (Adjust is unavailable meanwhile, so nothing overwrites them).
    func showWithoutCorrections() async {
        guard corrections.changesScore else { return }
        abandonPending()
        notice = nil
        bypassingCorrections = true
        generation += 1
        phase = .scoring(nil)
        await run(generation: generation, wanted: ScoreCorrections(), isLoad: true)
    }

    /// Removes the stored corrections (asked for explicitly, after scoring with them failed or
    /// when they are damaged) and scores without them. Not done if they can't be saved.
    func discardCorrections() async {
        guard !ignoredNewerCorrections else { return }
        do {
            try save(ScoreCorrections())
        } catch {
            notice = Self.unsavedMessage
            return
        }
        abandonPending()
        corrections = ScoreCorrections()
        undoStack = []
        bypassingCorrections = false
        ignoredUnreadableCorrections = false
        await load()
    }

    /// What the score leaves out of the corrections, said on the reading screen (nil for nothing).
    var correctionsNote: String? {
        if bypassingCorrections { return "Shown without your corrections." }
        if ignoredNewerCorrections { return "Shown without corrections made by a newer version." }
        if ignoredUnreadableCorrections { return "Saved corrections couldn't be read and aren't applied." }
        if let sheet, sheet.unappliedCorrections > 0 { return "Some corrections couldn't be applied." }
        return nil
    }

    /// Stops any scoring (the screen went away): a change still being scored is abandoned and
    /// never saved, and nothing running now changes the model.
    func cancel() {
        abandonPending()
        recoveryTask?.cancel()
        generation += 1
        running = nil
        renditionGeneration += 1
        renditionTask?.cancel()
        isWriting = false
    }

    private func abandonPending() {
        scoreTask?.cancel()
        if let pending {
            corrections = pending.corrections
            undoStack = pending.undoStack
            self.pending = nil
        }
        updating = nil
    }

    /// Scores `wanted`. Only the newest scoring (by generation) may act on its outcome.
    private func run(generation mine: Int, wanted: ScoreCorrections, isLoad: Bool) async {
        let started = ContinuousClock.now
        running = mine
        defer { if running == mine { running = nil } }
        do {
            let sheet = try await score(wanted) { [weak self] progress in
                Task { @MainActor in
                    // Progress that arrives after its scoring finished (or was replaced) is dropped.
                    guard let self, self.running == mine else { return }
                    if isLoad { self.phase = .scoring(progress) } else { self.updating = progress }
                }
            }
            guard mine == generation, !Task.isCancelled else { return }
            // The first score shown, and a change made while reading, wait for their rendition; a
            // change made while adjusting is shown at once and written for reading after.
            var written: SheetRendition?
            if isLoad || !isAdjusting {
                let key = renditionKey(for: sheet)
                written = try await render(sheet, key)
                guard mine == generation, !Task.isCancelled else { return }
            }
            running = nil
            if !isLoad {
                // Saved before it is shown: a change that can't be stored is undone.
                do {
                    try save(wanted)
                } catch {
                    Self.logger.error("A change could not be saved (\(error.localizedDescription, privacy: .public)); reverting it")
                    notice = Self.unsavedMessage
                    abandonPending()
                    return
                }
            }
            self.sheet = sheet
            // Written for the options and names wanted when it started: if they changed while it
            // was written, the one for the current ones is written below.
            if let written, written.key == renditionKey(for: sheet) { rendition = written }
            phase = .ready
            updating = nil
            pending = nil
            selectedSection = min(selectedSection, max(0, sheet.sections.count - 1))
            displayChanged()
            refreshRendition()
            if !isLoad {
                let elapsed = ContinuousClock.now - started
                lastUpdateSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
                Self.logger.notice("Re-scored after a change in \(self.lastUpdateSeconds ?? 0, format: .fixed(precision: 3)) s")
            }
        } catch {
            guard mine == generation, !Task.isCancelled, !(error is CancellationError) else { return }
            running = nil
            if isLoad || sheet == nil {
                updating = nil
                phase = .failed(error.localizedDescription)
                return
            }
            let infeasible = (error as? SheetMusicError) == .infeasibleCorrections
            Self.logger.notice("A change could not be applied (\(infeasible ? "infeasible locks" : error.localizedDescription, privacy: .public)); reverting it")
            notice = infeasible ? Self.infeasibleMessage : error.localizedDescription
            abandonPending()
        }
    }

    /// Waits for the scoring in flight (tests).
    func waitForUpdate() async {
        await scoreTask?.value
    }

    /// Waits for the rendition being written (tests).
    func waitForRendition() async {
        await renditionTask?.value
    }

    // MARK: Options

    /// Changes the piece's options: saved first (one that can't be saved is not made), then the
    /// score is written with them.
    func setOptions(_ new: ScoreOptions) {
        guard new != options else { return }
        do {
            try saveOptions(new)
        } catch {
            Self.logger.error("Score options could not be saved: \(error.localizedDescription, privacy: .public)")
            notice = "That option couldn't be saved."
            return
        }
        options = new
        refreshRendition()
    }

    /// The title and composer the score is written with (the transcription was renamed).
    func setNames(title: String, composer: String) {
        guard title != self.title || composer != self.composer else { return }
        self.title = title
        self.composer = composer
        refreshRendition()
    }

    /// Writes the current sheet for reading if its rendition is not current. The last one stays
    /// on screen meanwhile; only the newest writing is shown.
    private func refreshRendition() {
        guard let sheet else { return }
        if isRenditionCurrent {
            // Back to what is shown: a writing still under way is not wanted any more.
            renditionGeneration += 1
            renditionTask?.cancel()
            isWriting = false
            return
        }
        let key = renditionKey(for: sheet)
        renditionGeneration += 1
        let mine = renditionGeneration
        renditionTask?.cancel()
        isWriting = true
        let render = render
        renditionTask = Task { [weak self] in
            do {
                let written = try await render(sheet, key)
                guard let self, mine == self.renditionGeneration, !Task.isCancelled else { return }
                self.isWriting = false
                guard self.sheet?.id == sheet.id else { return }
                self.rendition = written
                self.displayChanged()
                // Options or names changed while it was written.
                self.refreshRendition()
            } catch {
                guard let self, mine == self.renditionGeneration else { return }
                self.isWriting = false
                guard !(error is CancellationError) else { return }
                Self.logger.error("The score could not be written: \(error.localizedDescription, privacy: .public)")
                self.notice = "The score couldn't be written with these options."
            }
        }
    }

    private func displayChanged() {
        sheetRevision += 1
    }

    /// Writes `sheet` off the main actor (without a session).
    @concurrent
    nonisolated static func write(_ sheet: ScoredSheet, _ key: SheetRendition.Key) async throws -> SheetRendition {
        try sheet.rendition(key)
    }

    // MARK: Changes

    /// Applies a change to the corrections and re-scores; refused while another change is being
    /// scored. If the change turns out not to fit the beats it is undone and `notice` says so.
    func change(_ edit: (inout ScoreCorrections, [ScoreSection]) -> Void) {
        guard canEdit else { return }
        var next = corrections
        edit(&next, sections)
        guard next != corrections else { return }
        pending = (corrections, undoStack)
        undoStack.append(corrections)
        apply(next)
    }

    func undo() {
        guard canEdit, let previous = undoStack.last else { return }
        pending = (corrections, undoStack)
        undoStack.removeLast()
        apply(previous)
    }

    private func apply(_ next: ScoreCorrections) {
        corrections = next
        notice = nil
        generation += 1
        let mine = generation
        updating = .placingBars
        scoreTask = Task { [weak self] in
            await self?.run(generation: mine, wanted: next, isLoad: false)
        }
    }

    func setPins(_ pins: ScoreCorrections.Pins, section: Int) {
        change { c, derived in c.setPins(pins, section: section, derived: derived) }
    }

    /// Changes one setting of a section.
    func updatePins(section: Int, _ edit: (inout ScoreCorrections.Pins) -> Void) {
        change { c, derived in c.updatePins(section: section, derived: derived, edit) }
    }

    func split(atBar bar: Int) {
        guard canEdit, let seconds = barLineSeconds(bar) else { return }
        change { c, derived in c.split(at: seconds, derived: derived) }
        if let index = sections.lastIndex(where: { $0.startBar <= bar }) { selectedSection = index + 1 }
    }

    /// Refused onto a bar where a section already starts (that section would be hidden).
    func moveStart(ofSection index: Int, toBar bar: Int) {
        guard let seconds = barLineSeconds(bar), !sections.contains(where: { $0.startBar == bar }) else { return }
        change { c, derived in c.moveStart(ofSection: index, to: seconds, derived: derived) }
    }

    func mergeWithPrevious(section index: Int) {
        guard canEdit else { return }
        change { c, derived in c.mergeWithPrevious(section: index, derived: derived) }
        selectedSection = max(0, index - 1)
    }

    func reset(section index: Int) {
        change { c, derived in c.reset(section: index, derived: derived) }
    }

    /// Something was changed by hand: a split, a pin or a bar start.
    var hasCorrections: Bool { corrections != ScoreCorrections() }

    /// Removes every change in every section and re-scores once, giving the score as first made.
    /// One undo puts all of them back.
    func resetAll() {
        guard canEdit, hasCorrections else { return }
        change { c, _ in c = ScoreCorrections() }
        selectedSection = 0
    }

    func barStarts(atSeconds seconds: Double) {
        change { c, _ in c.addDownbeat(at: seconds) }
    }

    // MARK: Score positions

    /// Recording time of the bar line where `bar` (0-based) starts.
    func barLineSeconds(_ bar: Int) -> Double? {
        guard let lines = sheet?.barLines, bar > 0, bar < lines.count else { return nil }
        return lines[bar]
    }

    func sectionIndex(containingBar bar: Int) -> Int? {
        sections.lastIndex { $0.startBar <= bar }
    }

    /// Bars (0-based) a section's start can move to: after the previous section's first bar, up to
    /// its own last bar. Nil for the first section.
    func startBarRange(of section: ScoreSection) -> ClosedRange<Int>? {
        let all = sections
        guard section.index > 0, section.index < all.count else { return nil }
        let lo = all[section.index - 1].startBar + 1
        let hi = min(section.endBar - 1, barLineCount - 1)
        return lo <= hi ? lo...hi : nil
    }

    /// Bars (0-based) a section can be split at: any of its bars but the first.
    func splitBarRange(of section: ScoreSection) -> ClosedRange<Int>? {
        let lo = max(1, section.startBar + 1)
        let hi = min(section.endBar - 1, barLineCount - 1)
        return lo <= hi ? lo...hi : nil
    }

    /// Full bars of the document Adjust shows.
    private var barLineCount: Int { sheet?.barLines.count ?? 0 }

    /// Measures in the document (the page's measure indices run from 0 to this minus 1).
    var documentMeasureCount: Int { sheet?.bars.bars.count ?? 0 }

    /// Measure numbers of the document in order (0 is a pickup).
    var firstMeasureNumber: Int { sheet?.bars.bars.first?.number ?? 1 }

    /// The onset (recording seconds) of the note drawn `offset` quarter notes into the document's
    /// measure `measureIndex` (whose length on the page is `length` quarters) with MIDI pitch
    /// `pitch`. Read from the engine's notes, placed by its measure map (a pickup is aligned at its
    /// end, where it meets bar 1), at most `tapQuarters` from the tap: the engine draws a rolled
    /// chord on one onset though its notes are placed up to that far apart, and moves one that
    /// starts just before a bar line into the bar (so notes of the measure, and of the one before
    /// it played at most `rollAnticipationSeconds` before its bar line). A note placed where the
    /// tap is wins (the tap names no staff, so a rolled note of that pitch drawn there from
    /// elsewhere loses to it); otherwise the notes found must share one onset,
    /// or which was tapped is uncertain and nothing is found. Nothing without a pitch, or for a
    /// grace note (a bar doesn't start on one).
    func noteOnset(measureIndex: Int, offset: Double, length: Double, pitch: Int?, grace: Bool = false) -> (seconds: Double, startsBar: Bool)? {
        guard !grace, let pitch, let sheet, sheet.bars.bars.indices.contains(measureIndex), offset.isFinite, length.isFinite,
              length > 0, (0...length).contains(offset), let notes = sheet.score.score?.notes else { return nil }
        let number = sheet.bars.bars[measureIndex].number
        guard let entry = sheet.score.metadata.measureMap.first(where: { $0.measure == number }) else { return nil }
        let target = entry.isPickup ? entry.endQuarter - (length - offset) : entry.startQuarter + offset
        let candidates = notes.filter { n in
            !n.isGrace && n.pitch == pitch && abs(n.onsetQuarter - target) <= Self.tapQuarters + 1e-6
                && (n.measure == number || (n.measure == number - 1 && entry.startSec - n.onsetSec <= Self.rollAnticipationSeconds + 1e-9))
        }
        let atTap = candidates.filter { abs($0.onsetQuarter - target) < Self.samePlaceQuarters }
        let found = atTap.isEmpty ? candidates : atTap
        guard let best = found.first, found.allSatisfy({ abs($0.onsetSec - best.onsetSec) < 1e-6 }) else { return nil }
        // Judged by time, not by where the note is drawn: notes squeezed onto a bar's first beat
        // can be played well before its bar line.
        let startsBar = sheet.barLines.contains { abs($0 - best.onsetSec) < Self.sameOnsetSeconds }
        return (best.onsetSec, startsBar)
    }

    /// A note this close to a bar line already starts that bar.
    static let sameOnsetSeconds = 0.08
    /// How far (in quarters) a tapped note's placement may be from where it is drawn: upstream
    /// draws a rolled chord whose notes it placed up to half a quarter apart on one onset
    /// (`max_onset_quarter_spread` in `crates/score-engraving/src/interpretation/ornaments.rs`).
    static let tapQuarters = 0.5
    /// A note this close to the tap is where it is drawn.
    static let samePlaceQuarters = 0.001
    /// How early (seconds) a rolled note can be played before the bar line the engine draws it
    /// on: `max_bar_anticipation_sec` in the same file.
    static let rollAnticipationSeconds = 0.080

    /// The nearest section start (not the first) within `maxBars` of `bar`; none when a section
    /// already starts at `bar`.
    func nearbyBoundary(toBar bar: Int, maxBars: Int = 4) -> ScoreSection? {
        guard !sections.contains(where: { $0.startBar == bar }) else { return nil }
        return sections.dropFirst()
            .filter { $0.startBar != bar && abs($0.startBar - bar) <= maxBars }
            .min { abs($0.startBar - bar) < abs($1.startBar - bar) }
    }

    /// Bars of `section` as indices into the document's measures, for tinting (a pickup, index 0,
    /// with the first section; the grid can have a bar line after the last printed measure).
    func measureIndices(of section: ScoreSection) -> ClosedRange<Int> {
        let first = firstMeasureNumber
        let lo = section.startBar == 0 ? 0 : section.startBar + 1 - first
        let hi = max(lo, min(section.endBar - first, documentMeasureCount - 1))
        return lo...hi
    }

    // MARK: Choices

    /// The time signatures `section` can be pinned to, the likeliest there first, with its pin
    /// among them when it is another (one kept by merging, such as 5/8).
    func timeSignatureChoices(for section: ScoreSection) -> [String] {
        let probabilities = section.timeSignatureProbabilities
        let labels = MetreChoice.labels.enumerated().sorted { a, b in
            let pa = probabilities[a.element] ?? 0, pb = probabilities[b.element] ?? 0
            return pa != pb ? pa > pb : a.offset < b.offset
        }.map(\.element)
        guard let pinned = section.pins.timeSignature, !labels.contains(pinned) else { return labels }
        return labels + [pinned]
    }

    /// Below this probability for the time signature shown, a section is flagged as unsure.
    static let unsureTimeSignatureBelow = 0.5

    /// The networks' probability of the time signature the section shows, when it is low and the
    /// user has not pinned one.
    func unsureTimeSignature(_ section: ScoreSection) -> Double? {
        guard section.pins.timeSignature == nil, let p = section.timeSignatureProbabilities[section.timeSignature],
              p < Self.unsureTimeSignatureBelow else { return nil }
        return p
    }

    /// Every key, best match for the section's notes first.
    func keyChoices(for section: ScoreSection) -> [ScoreKey] {
        ScoreKey.ranked(for: (sheet?.score.score?.notes ?? []).filter { section.covers(seconds: $0.onsetSec) })
    }
}
