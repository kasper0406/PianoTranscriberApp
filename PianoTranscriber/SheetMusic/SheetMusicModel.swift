//
//  SheetMusicModel.swift
//  PianoTranscriber
//
//  State of the sheet music screen: scoring, the corrections being adjusted, undo, and
//  re-scoring after each change. Changes are made one at a time: while one is being scored no
//  other change is accepted, and one that fails puts back the corrections last scored.
//

import Foundation
import Observation
import os

@MainActor
@Observable
final class SheetMusicModel {
    typealias Score = @Sendable (ScoreCorrections, @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> ScoredSheet

    enum Phase {
        case scoring(SheetMusicProgress?)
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
    var isAdjusting = false
    var selectedSection = 0
    /// Seconds the last re-score after a change took.
    private(set) var lastUpdateSeconds: Double?
    /// Stored corrections this version can't read: the score is shown without them, and they are
    /// never changed or overwritten (Adjust is unavailable).
    private(set) var ignoredNewerCorrections = false
    var isReadOnly: Bool { ignoredNewerCorrections }
    /// Bumped whenever a new sheet is shown, so the view can tell when it has drawn it.
    private(set) var sheetRevision = 0

    private let score: Score
    private let save: (ScoreCorrections) throws -> Void
    private var scoreTask: Task<Void, Never>?
    private var generation = 0
    /// The scoring now running (load or change), nil when none is; progress from any other is dropped.
    private var running: Int?
    /// A change being scored: what to put back if it fails or is abandoned.
    private var pending: (corrections: ScoreCorrections, undoStack: [ScoreCorrections])?

    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// `stored` is what the library holds for the transcription (nil for none). `save` stores the
    /// corrections after a change was scored; if it throws, the change is undone.
    init(stored: Data?, score: @escaping Score, save: @escaping (ScoreCorrections) throws -> Void) {
        self.score = score
        self.save = save
        if let stored {
            do {
                corrections = try ScoreCorrections.decode(stored)
            } catch {
                Self.logger.error("Stored score corrections ignored: \(String(describing: error), privacy: .public)")
                corrections = ScoreCorrections()
                ignoredNewerCorrections = error as? ScoreCorrections.DecodingFailure != nil
            }
        } else {
            corrections = ScoreCorrections()
        }
    }

    var sections: [ScoreSection] { sheet?.sections ?? [] }
    var document: String? { sheet?.document }
    var canUndo: Bool { !undoStack.isEmpty && canEdit }
    /// The score on screen includes every change made: nothing is still being scored. Sharing
    /// waits for this, so a PDF or MusicXML never leaves out a change.
    var isUpToDate: Bool {
        guard case .ready = phase, sheet != nil else { return false }
        return pending == nil && updating == nil
    }
    /// A change can be made now: the score is ready, nothing is being scored, and the corrections
    /// are this version's. (The view also waits for the score to be drawn.)
    var canEdit: Bool { isUpToDate && !isReadOnly }

    var selected: ScoreSection? {
        let all = sections
        return all.isEmpty ? nil : all[min(max(0, selectedSection), all.count - 1)]
    }

    // MARK: Scoring

    /// Scores the corrections last scored or saved (first load or "Try again"). A change still
    /// being scored is abandoned: it was never saved, so it is not shown either.
    func load() async {
        abandonPending()
        generation += 1
        phase = .scoring(nil)
        await run(generation: generation, wanted: corrections, isLoad: true)
    }

    /// Stops any scoring (the screen went away): a change still being scored is abandoned and
    /// never saved, and nothing running now changes the model.
    func cancel() {
        abandonPending()
        generation += 1
        running = nil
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
            sheetRevision += 1
            phase = .ready
            updating = nil
            pending = nil
            selectedSection = min(selectedSection, max(0, sheet.sections.count - 1))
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
            let infeasible = (error as? ReconcilerError) == .infeasibleLocks
            Self.logger.notice("A change could not be applied (\(infeasible ? "infeasible locks" : error.localizedDescription, privacy: .public)); reverting it")
            notice = infeasible ? Self.infeasibleMessage : error.localizedDescription
            abandonPending()
        }
    }

    /// Waits for the scoring in flight (tests).
    func waitForUpdate() async {
        await scoreTask?.value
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
        guard let lines = sheet?.result.grid.downbeatsSec, bar > 0, bar < barLineCount else { return nil }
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

    /// Bars with a bar line that are printed: the grid can have a bar line after the last measure.
    private var barLineCount: Int {
        guard let sheet else { return 0 }
        return min(sheet.result.grid.downbeatsSec.count, MusicXMLWriter.buildLayout(sheet.drawn).lastMeasure)
    }

    /// Measures in the document (the page's measure indices run from 0 to this minus 1).
    var documentMeasureCount: Int {
        guard let sheet else { return 0 }
        let layout = MusicXMLWriter.buildLayout(sheet.drawn)
        return max(0, layout.lastMeasure - layout.firstMeasure + 1)
    }

    /// Measure numbers of the document in order (0 is a pickup).
    var firstMeasureNumber: Int {
        guard let sheet else { return 1 }
        return MusicXMLWriter.buildLayout(sheet.drawn).firstMeasure
    }

    /// The onset (recording seconds) of the note drawn at `quarter` (quarter notes from the start of
    /// the document, as the page measures them) in `measure` with MIDI pitch `pitch`, if one is
    /// close. Only a note of that pitch is taken, and none for a grace note (a bar doesn't start on
    /// one): a tapped grace note gives nothing, and a tapped principal note is never matched to a
    /// grace note drawn beside it.
    func noteOnset(measure: Int, quarter: Double, pitch: Int?, grace: Bool = false) -> (seconds: Double, startsBar: Bool)? {
        guard !grace, let sheet else { return nil }
        // The document can start later than the result (a pickup trimmed to its first note, a
        // silent one dropped): find the note where the result has it. A rolled chord is drawn at
        // one onset, so look among the notes as drawn (their onset times are the played ones).
        guard let offset = MusicXMLWriter.buildLayout(sheet.drawn).resultOffsetQuarters(measure: measure) else { return nil }
        let target = quarter + offset
        let candidates = sheet.drawn.notes.filter { n in
            !n.isGrace && abs(n.onsetQuarter - target) < 0.26 && (pitch.map { n.pitch == $0 } ?? true)
        }
        guard let best = candidates.min(by: { abs($0.onsetQuarter - target) < abs($1.onsetQuarter - target) }) else { return nil }
        // Judged by time, not by where the note is drawn: notes squeezed onto a bar's first beat
        // can be played well before its bar line.
        let startsBar = sheet.result.grid.downbeatsSec.contains { abs($0 - best.onsetSec) < Self.sameOnsetSeconds }
        return (best.onsetSec, startsBar)
    }

    /// A note this close to a bar line already starts that bar.
    static let sameOnsetSeconds = 0.08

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

    // MARK: Model evidence

    /// The pinnable time signatures, most likely first by Model 1 over the section.
    func timeSignatureChoices(for section: ScoreSection) -> [(label: String, probability: Double?)] {
        let probs = sheet?.evidence.timeSignatureProbabilities(from: section.startSec, to: sectionEndSeconds(section))
        let labels = MetreChoice.labels.enumerated().sorted { a, b in
            let pa = probs?[a.element] ?? 0, pb = probs?[b.element] ?? 0
            return pa != pb ? pa > pb : a.offset < b.offset
        }.map(\.element)
        return labels.map { ($0, probs?[$0]) }
    }

    /// Model 1's probability of the time signature the section shows, if it has one.
    func timeSignatureConfidence(for section: ScoreSection) -> Double? {
        guard let probs = sheet?.evidence.timeSignatureProbabilities(from: section.startSec, to: sectionEndSeconds(section)) else { return nil }
        return probs[section.timeSignature.description]
    }

    /// Below this Model 1 probability for the time signature shown, a section is flagged as unsure.
    static let unsureTimeSignatureBelow = 0.5

    func isUnsure(_ section: ScoreSection) -> Bool {
        guard section.pins.timeSignature == nil, let p = timeSignatureConfidence(for: section) else { return false }
        return p < Self.unsureTimeSignatureBelow
    }

    /// Every key, best match for the section's notes first.
    func keyChoices(for section: ScoreSection) -> [ScoreKey] {
        let scores = sheet?.evidence.keyScores(from: section.startSec, to: sectionEndSeconds(section))
        return ScoreKey.all.enumerated().sorted { a, b in
            let sa = scores?[a.element] ?? 0, sb = scores?[b.element] ?? 0
            if sa != sb { return sa > sb }
            if abs(a.element.fifths) != abs(b.element.fifths) { return abs(a.element.fifths) < abs(b.element.fifths) }
            return a.offset < b.offset
        }.map(\.element)
    }

    private func sectionEndSeconds(_ section: ScoreSection) -> Double? {
        let all = sections
        return section.index + 1 < all.count ? all[section.index + 1].startSec : nil
    }
}
