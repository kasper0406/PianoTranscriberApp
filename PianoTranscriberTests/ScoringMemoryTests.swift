//
//  ScoringMemoryTests.swift
//  PianoTranscriberTests
//
//  Asking before scoring on an old device (`ScoringMemory`): when it asks, what it remembers of a
//  scoring that never ended, and that the roll and the sheet wait for the user's answer.
//

import UIKit
import XCTest
@testable import PianoTranscriber

@MainActor
final class ScoringMemoryTests: XCTestCase {
    private static let old: UInt64 = 3_900_000_000
    private static let new: UInt64 = 5_600_000_000
    private static let plenty = 4_000_000_000
    private static let little = 1_500_000_000

    private var suite = ""
    private var defaults: UserDefaults!
    private let center = NotificationCenter()

    override func setUp() async throws {
        suite = "ScoringMemoryTests-\(UUID().uuidString)"
        defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    }

    override func tearDown() async throws {
        defaults.removePersistentDomain(forName: suite)
    }

    /// The app's state as a new launch reads it.
    private func launch(total: UInt64 = old, available: Int = plenty, isActive: Bool = true) -> ScoringMemory {
        ScoringMemory(totalMemory: total, availableMemory: { available }, defaults: defaults, center: center, isActive: isActive)
    }

    private var marked: [String] { defaults.stringArray(forKey: ScoringMemory.unfinishedKey) ?? [] }

    // MARK: The decision

    func testExpectedPeakGrowsWithTheLength() {
        XCTAssertEqual(ScoringMemory.expectedPeak(seconds: 0), 2_200_000_000)
        XCTAssertEqual(ScoringMemory.expectedPeak(seconds: 240), 2_200_000_000)
        XCTAssertEqual(ScoringMemory.expectedPeak(seconds: 1920), 2_550_000_000)
        XCTAssertEqual(ScoringMemory.expectedPeak(seconds: 3600), 2_900_000_000)
        XCTAssertEqual(ScoringMemory.expectedPeak(seconds: 9000), 2_900_000_000)
    }

    func testAsksWhenMemoryIsShortUntilAScoringSucceeded() {
        XCTAssertEqual(launch(available: 2_199_999_999).risk(piece: nil, seconds: 60), .lowMemory)
        XCTAssertNil(launch(available: 2_200_000_000).risk(piece: nil, seconds: 60))
        XCTAssertEqual(launch(available: 2_800_000_000).risk(piece: nil, seconds: 3600), .lowMemory)
        XCTAssertNil(launch(available: 0).risk(piece: nil, seconds: 60), "unknown counts as enough")

        let memory = launch(available: Self.little)
        memory.ended(memory.began(UUID(), seconds: 60), .failed)
        memory.ended(memory.began(UUID(), seconds: 60), .cancelled)
        XCTAssertEqual(memory.risk(piece: nil, seconds: 60), .lowMemory)
        memory.ended(memory.began(UUID(), seconds: 60), .succeeded)
        XCTAssertNil(memory.risk(piece: nil, seconds: 240), "only the first scoring of a launch takes that much")
        XCTAssertEqual(memory.risk(piece: nil, seconds: 1200), .lowMemory, "but a much longer piece takes more")
        memory.ended(memory.began(UUID(), seconds: 1200), .succeeded)
        XCTAssertNil(memory.risk(piece: nil, seconds: 1200))
    }

    /// Neither short memory nor a mark left behind makes a newer device ask, and it stores nothing.
    func testNewerDevicesAreNeverAsked() {
        let piece = UUID()
        defaults.set([piece.uuidString], forKey: ScoringMemory.unfinishedKey)
        for total in [Self.new, 8_000_000_000, 12_000_000_000, 0] {
            let memory = launch(total: total, available: Self.little)
            XCTAssertFalse(memory.isOldDevice)
            XCTAssertNil(memory.risk(piece: piece, seconds: 3600), "\(total)")
            _ = memory.began(UUID(), seconds: 60)
            XCTAssertEqual(marked, [piece.uuidString], "\(total)")
        }
        for total in [2_900_000_000, Self.old, 4_294_967_296] {
            XCTAssertTrue(launch(total: total).isOldDevice, "\(total)")
        }
    }

    // MARK: The mark

    func testAScoringThatNeverEndedIsAskedAboutInTheNextLaunch() {
        let piece = UUID(), other = UUID()
        let first = launch()
        _ = first.began(piece, seconds: 60)
        XCTAssertNil(first.risk(piece: piece, seconds: 60), "it is only under way")

        let second = launch()
        XCTAssertEqual(second.risk(piece: piece, seconds: 60), .unfinished)
        XCTAssertNil(second.risk(piece: other, seconds: 60))
        // Another piece's success does not vouch for this one; a cancelled try says nothing.
        second.ended(second.began(other, seconds: 60), .succeeded)
        second.ended(second.began(piece, seconds: 60), .cancelled)
        XCTAssertEqual(second.risk(piece: piece, seconds: 60), .unfinished)
        second.ended(second.began(piece, seconds: 60), .succeeded)
        XCTAssertNil(second.risk(piece: piece, seconds: 60))
        XCTAssertNil(launch().risk(piece: piece, seconds: 60))
    }

    func testEveryEndRemovesTheMark() {
        for outcome in [ScoringMemory.Outcome.succeeded, .failed, .cancelled] {
            let memory = launch(), piece = UUID()
            let run = memory.began(piece, seconds: 60)
            XCTAssertEqual(marked, [piece.uuidString])
            memory.ended(run, outcome)
            XCTAssertEqual(marked, [], "\(outcome)")
        }
        // Two scorings of one piece (the first cancelled, still winding down): marked until both ended.
        let memory = launch(), piece = UUID()
        let runs = [memory.began(piece, seconds: 60), memory.began(piece, seconds: 60)]
        memory.ended(runs[0], .cancelled)
        XCTAssertEqual(marked, [piece.uuidString])
        memory.ended(runs[1], .succeeded)
        XCTAssertEqual(marked, [])
    }

    func testNotMarkedWhileTheAppIsNotActive() {
        let memory = launch(), piece = UUID(), left = UUID()
        let run = memory.began(piece, seconds: 60)
        center.post(name: UIApplication.willResignActiveNotification, object: nil)
        XCTAssertEqual(marked, [], "swiping the app away is not scoring's doing")
        _ = memory.began(left, seconds: 60)
        XCTAssertEqual(marked, [])
        center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        XCTAssertEqual(marked, [piece.uuidString, left.uuidString].sorted(), "back, and still scoring")
        center.post(name: UIApplication.willResignActiveNotification, object: nil)
        memory.ended(run, .succeeded)
        center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        XCTAssertEqual(marked, [left.uuidString])
    }

    /// Created as the app is being left (the first player opens when an import ends).
    func testNotMarkedWhenItStartsWhileTheAppIsNotActive() {
        let memory = launch(isActive: false), piece = UUID()
        _ = memory.began(piece, seconds: 60)
        XCTAssertEqual(marked, [])
        center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        XCTAssertEqual(marked, [piece.uuidString])
    }

    // MARK: The roll and the sheet

    private func session(_ memory: ScoringMemory, piece: UUID = UUID(),
                         afterCall: @escaping @Sendable () -> Void = {}) throws -> (SheetScoreSession, RollBarsSource.Request) {
        let reference = try EngineReference.load("fixture")
        let replay = ReplayScoreModels(reference)
        replay.afterCall = { _ in afterCall() }
        let session = SheetScoreSession(engine: SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay }, memory: memory)
        let transcription = reference.transcription
        session.subject = SheetScoreSession.Subject(transcription: transcription, noteOffsets: reference.noteOffsets, piece: piece)
        let events = try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals, noteEnd: transcription.noteEnd).encoded()
        return (session, RollBarsSource.Request(title: "Fixture", eventsData: events, corrections: nil, storedBars: nil))
    }

    private func source() -> RollBarsSource {
        let source = RollBarsSource()
        source.coldStartDelay = .zero
        return source
    }

    func testTheRollWaitsForTheUserWhereScoringIsRisky() async throws {
        let (scores, request) = try session(launch(available: Self.little))
        let roll = source()
        var saved: [Data] = []
        await roll.update(request, session: scores) { saved.append($0) }
        XCTAssertEqual(roll.risk, .lowMemory)
        XCTAssertNil(roll.bars)
        XCTAssertFalse(roll.isScoring)
        XCTAssertEqual(scores.scoringsStarted, 0)

        scores.acceptRisk()
        await roll.update(request, session: scores) { saved.append($0) }
        XCTAssertNil(roll.risk)
        let bars = try XCTUnwrap(roll.bars)
        XCTAssertEqual(scores.scoringsStarted, 1)

        // Saved bars are shown without asking, also for a piece that did not finish.
        let piece = UUID()
        defaults.set([piece.uuidString], forKey: ScoringMemory.unfinishedKey)
        let (reopened, _) = try session(launch(available: Self.little), piece: piece)
        var savedRequest = request
        savedRequest.storedBars = saved.first
        let again = source()
        await again.update(savedRequest, session: reopened) { _ in }
        XCTAssertEqual(again.bars, bars)
        XCTAssertNil(again.risk)
        XCTAssertEqual(reopened.scoringsStarted, 0)
    }

    func testADismissedNoteStaysAway() async throws {
        let (scores, request) = try session(launch(available: Self.little))
        let roll = source()
        await roll.update(request, session: scores) { _ in }
        XCTAssertNotNil(roll.risk)
        roll.dismissRisk()
        XCTAssertNil(roll.risk)
        await roll.update(request, session: scores) { _ in }
        XCTAssertNil(roll.risk)
        XCTAssertEqual(scores.scoringsStarted, 0, "and it still does not score by itself")
    }

    /// A newer device with little memory available and a mark left behind scores by itself.
    func testTheRollOfANewerDeviceScoresByItself() async throws {
        let piece = UUID()
        defaults.set([piece.uuidString], forKey: ScoringMemory.unfinishedKey)
        let (scores, request) = try session(launch(total: Self.new, available: Self.little), piece: piece)
        let roll = source()
        await roll.update(request, session: scores) { _ in }
        XCTAssertNil(roll.risk)
        XCTAssertNotNil(roll.bars)
        XCTAssertEqual(scores.scoringsStarted, 1)
    }

    func testTheSheetAsksAndItsAnswerCountsForTheRoll() async throws {
        let (scores, request) = try session(launch(available: Self.little))
        let model = SheetMusicModel(stored: nil, title: "Fixture", score: { corrections, progress in
            try await scores.sheet(title: "Fixture", corrections: corrections, progress: progress)
        }, risk: { scores.riskOfScoring(title: "Fixture", corrections: $0) }, onAcceptRisk: { scores.acceptRisk() }, save: { _ in })
        await model.load()
        guard case .risky(.lowMemory) = model.phase else { return XCTFail("\(model.phase)") }
        XCTAssertEqual(scores.scoringsStarted, 0)

        model.acceptRisk()
        await model.load()
        guard case .ready = model.phase else { return XCTFail("\(model.phase)") }
        let roll = source()
        await roll.update(request, session: scores) { _ in }
        XCTAssertNil(roll.risk)
        XCTAssertNotNil(roll.bars)
        XCTAssertEqual(scores.scoringsStarted, 1, "the sheet's")
    }

    /// The session marks the piece while its scorer runs, and asks nothing about a scoring under way.
    func testTheSessionMarksThePieceWhileItIsScored() async throws {
        let piece = UUID()
        let (scores, _) = try session(launch(available: Self.little), piece: piece, afterCall: { Thread.sleep(forTimeInterval: 0.1) })
        XCTAssertEqual(scores.riskOfScoring(title: "Fixture", corrections: ScoreCorrections()), .lowMemory)
        let scoring = Task { try await scores.sheet(title: "Fixture", corrections: ScoreCorrections()) }
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(marked, [piece.uuidString])
        XCTAssertNil(scores.riskOfScoring(title: "Fixture", corrections: ScoreCorrections()), "under way")
        _ = try await scoring.value
        XCTAssertEqual(marked, [])

        // Dropped with its session: no longer marked once the scorer has stopped.
        var closed: SheetScoreSession? = try session(launch(), piece: piece, afterCall: { Thread.sleep(forTimeInterval: 0.1) }).0
        let abandoned = Task { [closed] in _ = try await closed?.sheet(title: "Fixture", corrections: ScoreCorrections()) }
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(marked, [piece.uuidString])
        abandoned.cancel()
        _ = try? await abandoned.value
        closed = nil
        for _ in 0..<100 where !marked.isEmpty { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertEqual(marked, [])
    }
}
