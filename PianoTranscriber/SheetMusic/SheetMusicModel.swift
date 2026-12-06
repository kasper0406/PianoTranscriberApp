//
//  SheetMusicModel.swift
//  PianoTranscriber
//
//  State of the sheet music screen: scoring, the corrections being adjusted, undo, and
//  re-scoring after each change (the newest change cancels a re-score still running).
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
    /// Stored corrections this version can't read: shown without them and never overwritten
    /// unless the user changes something.
    private(set) var ignoredNewerCorrections = false

    private let score: Score
    private let save: (ScoreCorrections) -> Void
    private var scoreTask: Task<Void, Never>?
    private var generation = 0

    private static let logger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// `stored` is what the library holds for the transcription (nil for none).
    init(stored: Data?, score: @escaping Score, save: @escaping (ScoreCorrections) -> Void) {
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
    var canUndo: Bool { !undoStack.isEmpty }

    var selected: ScoreSection? {
        let all = sections
        return all.isEmpty ? nil : all[min(max(0, selectedSection), all.count - 1)]
    }

    // MARK: Scoring

    /// Scores with the current corrections (first load or "Try again").
    func load() async {
        phase = .scoring(nil)
        await rescore(showProgressInPhase: true)
    }

    private func rescore(showProgressInPhase: Bool, revertTo previous: ScoreCorrections? = nil) async {
        generation += 1
        let mine = generation
        let wanted = corrections
        let started = ContinuousClock.now
        do {
            let sheet = try await score(wanted) { [weak self] progress in
                Task { @MainActor in
                    guard let self, self.generation == mine else { return }
                    if case .scoring = self.phase, showProgressInPhase { self.phase = .scoring(progress) } else { self.updating = progress }
                }
            }
            guard mine == generation, !Task.isCancelled else { return }
            self.sheet = sheet
            phase = .ready
            updating = nil
            selectedSection = min(selectedSection, max(0, sheet.sections.count - 1))
            if !showProgressInPhase {
                let elapsed = ContinuousClock.now - started
                lastUpdateSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
                Self.logger.notice("Re-scored after a change in \(self.lastUpdateSeconds ?? 0, format: .fixed(precision: 3)) s")
                save(wanted)
            }
        } catch is CancellationError {
            // A newer change replaced this one.
        } catch let error as ReconcilerError where error == .infeasibleLocks && previous != nil {
            guard mine == generation else { return }
            Self.logger.notice("A change could not be applied (infeasible locks); reverting it")
            corrections = previous!
            if undoStack.last == previous { undoStack.removeLast() }
            notice = Self.infeasibleMessage
            updating = nil
            // The sheet on screen already shows `previous` unless other changes were still being scored.
            if sheet?.corrections != previous {
                startRescore(revertTo: nil)
            }
        } catch {
            guard mine == generation else { return }
            updating = nil
            if sheet == nil || showProgressInPhase {
                phase = .failed(error.localizedDescription)
            } else {
                notice = error.localizedDescription
            }
        }
    }

    private func startRescore(revertTo previous: ScoreCorrections?) {
        scoreTask?.cancel()
        updating = .placingBars
        scoreTask = Task { [weak self] in
            await self?.rescore(showProgressInPhase: false, revertTo: previous)
        }
    }

    /// Waits for the re-score in flight (tests).
    func waitForUpdate() async {
        await scoreTask?.value
    }

    // MARK: Changes

    /// Applies a change to the corrections and re-scores. If the change turns out not to fit the
    /// beats it is undone and `notice` says so.
    func change(_ edit: (inout ScoreCorrections, [ScoreSection]) -> Void) {
        var next = corrections
        edit(&next, sections)
        guard next != corrections else { return }
        let previous = corrections
        undoStack.append(previous)
        corrections = next
        notice = nil
        ignoredNewerCorrections = false
        startRescore(revertTo: previous)
    }

    func undo() {
        guard let previous = undoStack.popLast() else { return }
        corrections = previous
        notice = nil
        startRescore(revertTo: nil)
    }

    func setPins(_ pins: ScoreCorrections.Pins, section: Int) {
        change { c, derived in c.setPins(pins, section: section, derived: derived) }
    }

    func split(atBar bar: Int) {
        guard let seconds = barLineSeconds(bar) else { return }
        change { c, derived in c.split(at: seconds, derived: derived) }
        if let index = sections.lastIndex(where: { $0.startBar <= bar }) { selectedSection = index + 1 }
    }

    func moveStart(ofSection index: Int, toBar bar: Int) {
        guard let seconds = barLineSeconds(bar) else { return }
        change { c, derived in c.moveStart(ofSection: index, to: seconds, derived: derived) }
    }

    func mergeWithPrevious(section index: Int) {
        change { c, derived in c.mergeWithPrevious(section: index, derived: derived) }
        selectedSection = max(0, index - 1)
    }

    func reset(section index: Int) {
        change { c, derived in c.reset(section: index, derived: derived) }
    }

    func barStarts(atSeconds seconds: Double) {
        change { c, _ in c.addDownbeat(at: seconds) }
    }

    // MARK: Score positions

    /// Recording time of the bar line where `bar` (0-based) starts.
    func barLineSeconds(_ bar: Int) -> Double? {
        guard let lines = sheet?.result.grid.downbeatsSec, bar > 0, bar < lines.count else { return nil }
        return lines[bar]
    }

    func sectionIndex(containingBar bar: Int) -> Int? {
        sections.lastIndex { $0.startBar <= bar }
    }

    /// Measure numbers of the document in order (0 is a pickup).
    var firstMeasureNumber: Int {
        guard let sheet else { return 1 }
        return MusicXMLWriter.buildLayout(sheet.result).firstMeasure
    }

    /// The onset (recording seconds) of the note drawn at `quarter` (quarter notes from the start of
    /// the score) in `measure` with MIDI pitch `pitch`, if one is close.
    func noteOnset(measure: Int, quarter: Double, pitch: Int?) -> (seconds: Double, startsBar: Bool)? {
        guard let notes = sheet?.result.notes else { return nil }
        let candidates = notes.filter { abs($0.onsetQuarter - quarter) < 0.26 && !$0.isGrace }
        let best = candidates.min { a, b in
            func cost(_ n: QuantizedNote) -> Double {
                abs(n.onsetQuarter - quarter) + (pitch.map { n.pitch == $0 ? 0 : 0.5 + Double(abs(n.pitch - $0)) / 100 } ?? 0)
            }
            return cost(a) < cost(b)
        }
        guard let best, let sheet else { return nil }
        // Judged by time, not by where the note is drawn: notes squeezed onto a bar's first beat
        // can be played well before its bar line.
        let startsBar = sheet.result.grid.downbeatsSec.contains { abs($0 - best.onsetSec) < Self.sameOnsetSeconds }
        return (best.onsetSec, startsBar)
    }

    /// A note this close to a bar line already starts that bar.
    static let sameOnsetSeconds = 0.08

    /// The nearest section start (not the first) within `maxBars` of `bar`, other than at `bar`.
    func nearbyBoundary(toBar bar: Int, maxBars: Int = 4) -> ScoreSection? {
        sections.dropFirst()
            .filter { $0.startBar != bar && abs($0.startBar - bar) <= maxBars }
            .min { abs($0.startBar - bar) < abs($1.startBar - bar) }
    }

    /// Bars of `section` as indices into the document's measures, for tinting.
    func measureIndices(of section: ScoreSection) -> ClosedRange<Int> {
        let first = firstMeasureNumber
        let lo = section.startBar == 0 ? 0 : section.startBar + 1 - first
        let hi = max(lo, section.endBar - first)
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
