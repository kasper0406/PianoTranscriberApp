//
//  MacInputTests.swift
//  PianoTranscriberTests
//
//  Dropped audio files, the menu commands and their shortcuts, and trackpad scrolling and pinching.
//

import SwiftData
import SwiftUI
import UniformTypeIdentifiers
import XCTest
@testable import PianoTranscriber

private struct Undelivered: LocalizedError {
    var errorDescription: String? { "The file was not delivered." }
}

@MainActor
final class DroppedAudioTests: XCTestCase {
    private var folder: URL!

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "DroppedAudioTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    private func provider(for name: String, contents: String = "audio") throws -> NSItemProvider {
        let url = folder.appending(path: name)
        try Data(contents.utf8).write(to: url)
        let provider = try XCTUnwrap(NSItemProvider(contentsOf: url))
        // As the Finder and Files do.
        provider.suggestedName = url.deletingPathExtension().lastPathComponent
        return provider
    }

    private func load(_ providers: [NSItemProvider]) async -> [DroppedAudio.Item] {
        await withCheckedContinuation { continuation in
            DroppedAudio.load(providers) { continuation.resume(returning: $0) }
        }
    }

    func testOnlyAudioIsAccepted() throws {
        XCTAssertNotNil(DroppedAudio.audioType(of: try provider(for: "Piece.wav")))
        XCTAssertNotNil(DroppedAudio.audioType(of: try provider(for: "Piece.m4a")))
        XCTAssertNotNil(DroppedAudio.audioType(of: try provider(for: "Piece.mp3")))
        XCTAssertNil(DroppedAudio.audioType(of: try provider(for: "Notes.txt")))
        XCTAssertNil(DroppedAudio.audioType(of: NSItemProvider(object: "text" as NSString)))
    }

    func testFilesAreCopiedInOrderUnderTheirOwnNamesWithoutTheOthers() async throws {
        let items = await load([
            try provider(for: "B.wav", contents: "first"),
            try provider(for: "Notes.txt"),
            try provider(for: "A.m4a", contents: "second"),
        ])

        let copies = items.compactMap { if case .file(let url) = $0 { url } else { nil } }
        defer { copies.forEach { try? FileManager.default.removeItem(at: $0.deletingLastPathComponent()) } }
        XCTAssertEqual(items.count, 2)
        XCTAssertEqual(copies.map(\.lastPathComponent), ["B.wav", "A.m4a"])
        XCTAssertEqual(try copies.map { try String(contentsOf: $0, encoding: .utf8) }, ["first", "second"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appending(path: "B.wav").path), "The original stays")
    }

    func testTheSuggestedNameIsKeptWithTheFilesOwnExtension() {
        let lent = URL(filePath: "/tmp/export-1234.m4a")
        func name(_ suggested: String?) -> String { DroppedAudio.fileName(for: lent, suggestedName: suggested) }
        XCTAssertEqual(name("Evening Practice"), "Evening Practice.m4a")
        XCTAssertEqual(name("Evening Practice.M4A"), "Evening Practice.M4A")
        XCTAssertEqual(name("Prelude No. 5"), "Prelude No. 5.m4a")
        XCTAssertEqual(name("../a/b"), "export-1234.m4a")
        XCTAssertEqual(name("a/b"), "a-b.m4a")
        XCTAssertEqual(name(" "), "export-1234.m4a")
        XCTAssertEqual(name(nil), "export-1234.m4a")
    }

    func testAFileThatIsNotDeliveredIsNamed() async throws {
        let provider = NSItemProvider()
        provider.suggestedName = "Cloud piece"
        provider.registerFileRepresentation(forTypeIdentifier: UTType.wav.identifier, visibility: .all) { completion in
            completion(nil, false, Undelivered())
            return nil
        }

        let items = await load([provider])

        guard case .unreadable(let name, _)? = items.first else { return XCTFail("Expected a failure") }
        XCTAssertEqual(name, "Cloud piece")
        XCTAssertEqual(items.count, 1)
    }
}

@MainActor
final class AppCommandCenterTests: XCTestCase {
    private var folder: URL!
    private var container: ModelContainer!
    private var library: TranscriptionLibrary!
    private var microphone: SilentRecorder!
    private var importer: ImportController!
    private var recorder: RecordingController!
    private var commands: AppCommandCenter!
    private var presentationCount = 0
    private var openedSheetMusic = 0

    /// A microphone that writes a placeholder file.
    private final class SilentRecorder: AudioRecording {
        var permission: MicrophonePermission = .granted
        var onEvent: (@MainActor (RecorderEvent) -> Void)?
        var currentTime: TimeInterval = 0

        func requestPermission() async -> Bool { true }
        func start(writingTo url: URL, maximumDuration: TimeInterval) throws { try Data([0]).write(to: url) }
        func stop() {}
        func averagePower() -> Float { -160 }
    }

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "AppCommandCenterTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        library = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: folder)
        importer = ImportController(library: library, transcribe: { _ in throw Undelivered() }, keepScreenAwake: { _ in })
        microphone = SilentRecorder()
        recorder = RecordingController(recorder: microphone, library: library, releasePlayback: {}, handOff: { _ in },
                                       setIdleTimerDisabled: { _ in }, fileDuration: { _ in 12 }, now: { .now })
        commands = AppCommandCenter(importer: importer, recorder: recorder, presentationCount: { [unowned self] in presentationCount })
    }

    override func tearDown() async throws {
        commands = nil
        recorder = nil
        importer = nil
        library = nil
        container = nil
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    private func showPlayer(hasNotes: Bool = true) -> RollPlayback {
        let playback = RollPlayback()
        commands.showPlayer(.init(playback: playback, hasNotes: hasNotes, openSheetMusic: { [unowned self] in openedSheetMusic += 1 }))
        return playback
    }

    /// The commands that stand in for the system's before iOS 26.
    func testTheReplacedMenuCommandsFollowWhatIsAvailable() async {
        func enabled() -> [Bool] {
            (AppDelegate.fileCommands(for: commands) + AppDelegate.searchCommands(for: commands)).map { !$0.attributes.contains(.disabled) }
        }
        XCTAssertEqual(enabled(), [true, true, false], "nothing to search yet")
        commands.hasTranscriptions = true
        XCTAssertEqual(enabled(), [true, true, true])
        commands.isLibraryInFront = false
        XCTAssertEqual(enabled(), [true, false, false], "in the player")
        commands.isLibraryInFront = true
        commands.isLibraryBlocked = true
        XCTAssertEqual(enabled(), [false, false, false])
        commands.isLibraryBlocked = false

        XCTAssertEqual(AppDelegate.fileCommands(for: commands).last?.title, "Record Audio")
        await commands.toggleRecording()
        XCTAssertEqual(AppDelegate.fileCommands(for: commands).last?.title, "Stop Recording")
        XCTAssertEqual(enabled(), [false, true, false], "recording can only be stopped")
        await commands.toggleRecording()
        XCTAssertTrue(AppDelegate.fileCommands(for: nil).allSatisfy { $0.attributes.contains(.disabled) })
    }

    private func failAnImport() async {
        importer.reportUnreadableFile(named: "Broken.wav", error: Undelivered())
        for _ in 0..<200 where importer.isImporting { await Task.yield() }
    }

    func testImportOpensTheFilePickerOnce() {
        commands.importAudio()
        XCTAssertTrue(commands.isPickingFile)
        XCTAssertFalse(commands.canImport, "The picker is already open")
        XCTAssertFalse(commands.canToggleRecording)
    }

    func testNothingStartsBehindASheetOrAlert() async {
        commands.hasTranscriptions = true
        presentationCount = 1
        commands.importAudio()
        commands.search()
        await commands.toggleRecording()
        XCTAssertFalse(commands.isPickingFile)
        XCTAssertFalse(commands.isSearching)
        XCTAssertEqual(recorder.state, .idle)

        presentationCount = 0
        commands.isLibraryBlocked = true
        commands.importAudio()
        XCTAssertFalse(commands.isPickingFile)
    }

    func testSearchNeedsTheLibraryInFrontAndSomethingToSearch() {
        commands.search()
        XCTAssertFalse(commands.isSearching)

        commands.hasTranscriptions = true
        commands.isLibraryInFront = false
        commands.search()
        XCTAssertFalse(commands.isSearching)

        commands.isLibraryInFront = true
        commands.search()
        XCTAssertTrue(commands.isSearching)
    }

    func testRecordStartsAndStopsButOnlyStartsFromTheLibrary() async {
        commands.isLibraryInFront = false
        await commands.toggleRecording()
        XCTAssertEqual(recorder.state, .idle)

        commands.isLibraryInFront = true
        await commands.toggleRecording()
        XCTAssertEqual(recorder.state, .recording)
        XCTAssertTrue(commands.canToggleRecording)
        XCTAssertFalse(commands.canImport, "Neither the picker nor a drop interrupts a recording")

        presentationCount = 2
        await commands.toggleRecording()
        XCTAssertEqual(recorder.state, .recording, "Asking whether to discard it")

        presentationCount = 1
        await commands.toggleRecording()
        XCTAssertEqual(recorder.state, .idle)
    }

    func testPlayerCommandsNeedAnUncoveredPlayer() async {
        commands.openSheetMusic()
        XCTAssertEqual(openedSheetMusic, 0)

        _ = showPlayer()
        commands.openSheetMusic()
        XCTAssertEqual(openedSheetMusic, 1)

        presentationCount = 1
        var didSelect = false
        commands.openSheetMusic()
        commands.selectDesign { didSelect = true }
        XCTAssertFalse(didSelect)
        presentationCount = 0
        commands.selectDesign { didSelect = true }
        XCTAssertTrue(didSelect)
        await failAnImport()
        XCTAssertNil(commands.activePlayer, "The failure alert covers the player")
        commands.openSheetMusic()
        XCTAssertEqual(openedSheetMusic, 1)

        importer.acknowledgeFailures()
        XCTAssertNotNil(commands.activePlayer)
        _ = showPlayer(hasNotes: false)
        commands.openSheetMusic()
        XCTAssertEqual(openedSheetMusic, 1, "There are no notes to write")
    }

    func testAPlayerThatGoesAwayDoesNotHideTheNextOne() {
        let first = showPlayer()
        let second = showPlayer()
        commands.hidePlayer(first)
        XCTAssertTrue(commands.activePlayer?.playback === second)
        commands.hidePlayer(second)
        XCTAssertNil(commands.activePlayer)
    }

    func testAnUndeliveredFileIsReportedByNameAndTheQueueGoesOn() async {
        await failAnImport()
        XCTAssertTrue(importer.failureMessage?.hasPrefix("Broken.wav: ") == true)
        XCTAssertFalse(commands.canImport, "A drop is refused until the message is dismissed")
        importer.acknowledgeFailures()
        XCTAssertTrue(commands.canImport)
    }

    func testDroppedFilesWaitForWhatCameUpWhileTheyWereCopied() async {
        XCTAssertTrue(commands.canTakeDroppedFiles)
        await recorder.start()
        XCTAssertFalse(commands.canTakeDroppedFiles)
        await recorder.stop()
        commands.isPickingFile = true
        XCTAssertFalse(commands.canTakeDroppedFiles)
        commands.isPickingFile = false
        presentationCount = 1
        XCTAssertFalse(commands.canTakeDroppedFiles, "A share sheet")
        await failAnImport()
        XCTAssertTrue(commands.canTakeDroppedFiles, "The importer's own screen: they queue up")
    }

    func testTheCopyOfADroppedFileIsRemovedWithItsFolder() async throws {
        let folder = DroppedAudio.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let copy = folder.appending(path: "Piece.wav")
        try Data("audio".utf8).write(to: copy)

        importer.importFile(at: copy, removeSourceAfterImport: true)
        for _ in 0..<1000 where importer.isImporting { try await Task.sleep(for: .milliseconds(5)) }

        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: DroppedAudio.temporaryDirectory.path))
        XCTAssertNil(DroppedAudio.folder(ofCopy: URL(filePath: "/Documents/Inbox/Piece.wav")))
    }
}

@MainActor
final class RollTrackpadTests: XCTestCase {
    /// Records what a scroll does to the roll.
    private final class DragDesign: RollDesign {
        private let base = WaterfallDesign(playback: RollPlayback())
        var isDraggable = true
        var changes: [CGPoint] = []
        var ends: [(point: CGPoint, velocity: CGVector)] = []
        var cancellations = 0
        var axis: Axis?
        var wheelMovesAlongTime = false

        let id: RollDesignID = .waterfall
        let needsAnimationFrames = false
        func draw(in context: inout GraphicsContext, frame: RollFrame) {}
        func beginDrag(at point: CGPoint) -> RollDragHandler? {
            guard isDraggable else { return nil }
            return RollDragHandler(changed: { [unowned self] in changes.append($0) },
                                   ended: { [unowned self] in ends.append(($0, $1)) },
                                   cancelled: { [unowned self] in cancellations += 1 }, axis: axis,
                                   wheelMovesAlongTime: wheelMovesAlongTime)
        }
        func beginPinch(_ pinch: RollPinch) {}
        func pinch(_ pinch: RollPinch) {}
        func endPinch() {}
        func chromeStyle(in palette: RollPalette) -> RollChromeStyle { base.chromeStyle(in: palette) }
        var transportMiddle: RollTransportMiddle { base.transportMiddle }
        let accessorySections: [RollAccessorySection] = []
        let accessibilitySummary: String? = nil
    }

    func testATrackpadPinchZoomsAroundThePointerByItsScale() {
        let pinch = RollPinch.trackpad(scale: 1.5, at: CGPoint(x: 30, y: 40))
        XCTAssertEqual(pinch.anchor, CGPoint(x: 30, y: 40))
        XCTAssertEqual(pinch.axis, .both)
        XCTAssertEqual(pinch.axisScale, 1.5)
        XCTAssertEqual(pinch.scaleX, 1.5)
        XCTAssertEqual(pinch.scaleY, 1.5)
    }

    func testAScrollIsADragFromThePointer() throws {
        let design = DragDesign()
        var scroll = try XCTUnwrap(RollScrollTracker(at: CGPoint(x: 100, y: 50), design: design))
        scroll.scroll(by: CGPoint(x: -20, y: 5))
        scroll.scroll(by: CGPoint(x: -2, y: 0))
        scroll.end(velocity: CGVector(dx: -300, dy: 0))
        XCTAssertEqual(design.changes, [CGPoint(x: 80, y: 55), CGPoint(x: 98, y: 50)])
        XCTAssertEqual(design.ends.map(\.point), [CGPoint(x: 98, y: 50)])
        XCTAssertEqual(design.ends.first?.velocity, CGVector(dx: -300, dy: 0))
        XCTAssertEqual(design.cancellations, 0)
    }

    func testATinyScrollIsNotATap() throws {
        let design = DragDesign()
        var scroll = try XCTUnwrap(RollScrollTracker(at: .zero, design: design))
        scroll.scroll(by: CGPoint(x: 3, y: 2))
        scroll.end(velocity: .zero)
        XCTAssertTrue(design.changes.isEmpty, "Nothing moves either")
        XCTAssertTrue(design.ends.isEmpty)
        XCTAssertEqual(design.cancellations, 1)
    }

    func testAScrollAcrossTheOnlyDirectionOfAControlDoesNothing() throws {
        let design = DragDesign()
        design.axis = .horizontal
        var scroll = try XCTUnwrap(RollScrollTracker(at: .zero, design: design))
        scroll.scroll(by: CGPoint(x: 3, y: 60))
        scroll.end(velocity: .zero)
        XCTAssertTrue(design.changes.isEmpty)
        XCTAssertTrue(design.ends.isEmpty)
        XCTAssertEqual(design.cancellations, 1)
    }

    func testAWheelMovesAlongTimeWhereTheDesignAsksForIt() throws {
        let design = DragDesign()
        design.axis = .horizontal
        design.wheelMovesAlongTime = true
        var scroll = try XCTUnwrap(RollScrollTracker(at: CGPoint(x: 100, y: 50), input: .wheel, design: design))
        scroll.scroll(by: CGPoint(x: 0, y: -40))
        scroll.end(velocity: CGVector(dx: 0, dy: -300))
        XCTAssertEqual(design.changes, [CGPoint(x: 60, y: 50)])
        XCTAssertEqual(design.ends.map(\.point), [CGPoint(x: 60, y: 50)])
        XCTAssertEqual(design.ends.first?.velocity, CGVector(dx: -300, dy: 0))

        // Shift and the wheel.
        scroll = try XCTUnwrap(RollScrollTracker(at: .zero, input: .wheel, design: design))
        scroll.scroll(by: CGPoint(x: -40, y: 0))
        XCTAssertEqual(design.changes.last, CGPoint(x: -40, y: 0))
        scroll.cancel()
    }

    func testAWheelDoesNothingAcrossOtherControls() throws {
        let design = DragDesign()
        design.axis = .horizontal
        var scroll = try XCTUnwrap(RollScrollTracker(at: .zero, input: .wheel, design: design))
        scroll.scroll(by: CGPoint(x: 0, y: -60))
        scroll.end(velocity: .zero)
        XCTAssertTrue(design.changes.isEmpty)
        XCTAssertEqual(design.cancellations, 1)
    }

    func testATrackpadStaysDirectionalWhereAWheelMovesAlongTime() throws {
        let design = DragDesign()
        design.axis = .horizontal
        design.wheelMovesAlongTime = true
        var scroll = try XCTUnwrap(RollScrollTracker(at: .zero, input: .trackpad, design: design))
        scroll.scroll(by: CGPoint(x: 0, y: -60))
        scroll.end(velocity: .zero)
        XCTAssertTrue(design.changes.isEmpty)
        XCTAssertEqual(design.cancellations, 1)
    }

    func testNothingToDragIsIgnored() {
        let design = DragDesign()
        design.isDraggable = false
        XCTAssertNil(RollScrollTracker(at: .zero, design: design))
    }
}
