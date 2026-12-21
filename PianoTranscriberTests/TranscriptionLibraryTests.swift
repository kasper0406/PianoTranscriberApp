//
//  TranscriptionLibraryTests.swift
//  PianoTranscriberTests
//

import XCTest
import SwiftData
@testable import PianoTranscriber

@MainActor
final class TranscriptionLibraryTests: XCTestCase {

    private var tempDir: URL!
    private var audioDir: URL!
    private var container: ModelContainer!
    private var library: TranscriptionLibrary!

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("TranscriptionLibraryTests-\(UUID().uuidString)", isDirectory: true)
        audioDir = tempDir.appendingPathComponent("Audio", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        library = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: audioDir)
    }

    override func tearDown() async throws {
        library = nil
        container = nil
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    // MARK: - Helpers

    /// A copy of the 20 s fixture under a user-facing name, standing in for a picked file.
    private func sourceAudio(named name: String = "Moonlight Sonata.wav") throws -> URL {
        let bundle = Bundle(for: Self.self)
        guard let fixture = bundle.url(forResource: "fixture", withExtension: "wav", subdirectory: "Fixtures") else {
            throw XCTSkip("Fixtures/fixture.wav is not in the test bundle")
        }
        let folder = tempDir.appendingPathComponent("Source", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent(name)
        try FileManager.default.copyItem(at: fixture, to: url)
        return url
    }

    private func audioDirectoryContents() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: audioDir.path).sorted()
    }

    /// Records as seen by a fresh context, i.e. what was actually saved.
    private func savedRecords() throws -> [TranscriptionRecord] {
        try ModelContext(container).fetch(FetchDescriptor<TranscriptionRecord>())
    }

    @MainActor
    private final class Box<Value> {
        var value: Value
        init(_ value: Value) { self.value = value }
    }

    /// Values that do not survive a round trip through Float or decimal text.
    private let notes = [
        TranscribedNote(onset: 0.1 + 0.2, offset: 1.0 / 3.0, key: 21, velocity: 1),
        TranscribedNote(onset: 0.0, offset: 2.718281828459045, key: 108, velocity: 127),
        TranscribedNote(onset: 0.30000000000000004, offset: 0.30000000000000004.nextUp, key: 60, velocity: 64),
        TranscribedNote(onset: 12.345678901234567, offset: 19.999999999999996, key: 61, velocity: 99),
    ]
    private let pedals = [
        SustainPedalEvent(onset: 0.123456789012345, offset: 9.87654321098765),
        SustainPedalEvent(onset: 1e-9, offset: Double.pi),
    ]

    // MARK: - Import

    func testImportCopiesAudioTranscribesTheCopyAndPersistsEventsExactly() async throws {
        let source = try sourceAudio()
        let transcribedURL = Box<URL?>(nil)
        let notes = notes, pedals = pedals
        let record = try await library.importAudio(from: source) { url in
            transcribedURL.value = url
            return Transcription(audioFileUrl: url, notes: notes, pedals: pedals)
        }

        // The copy lives in the library under a UUID-based name and is what got transcribed.
        let audioURL = library.audioURL(for: record)
        XCTAssertEqual(transcribedURL.value?.standardizedFileURL, audioURL.standardizedFileURL)
        XCTAssertEqual(record.audioFilename, "\(record.id.uuidString).wav")
        XCTAssertFalse(record.audioFilename.contains("/"), "Only a relative file name is stored")
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
        XCTAssertEqual(try Data(contentsOf: audioURL), try Data(contentsOf: source))
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path), "The picked file is left alone")

        XCTAssertEqual(record.title, "Moonlight Sonata")
        XCTAssertEqual(record.source, .imported)
        XCTAssertEqual(record.noteCount, notes.count)
        XCTAssertEqual(record.modelIdentifier, TranscriptionEngine.modelIdentifier)
        XCTAssertEqual(record.modelIdentifier, "v0.7.0")
        XCTAssertEqual(record.duration, 20, accuracy: 0.01)

        // Saved, and the events read back bit-for-bit (in the transcription's sorted order).
        let expected = Transcription(audioFileUrl: audioURL, notes: notes, pedals: pedals)
        let saved = try XCTUnwrap(try savedRecords().first)
        XCTAssertEqual(try savedRecords().count, 1)
        XCTAssertEqual(saved.id, record.id)
        let events = try TranscriptionEvents.decode(saved.eventsData)
        XCTAssertEqual(events.notes, expected.notes)
        XCTAssertEqual(events.pedals, expected.pedals)
        XCTAssertEqual(events.notes.map(\.onset.bitPattern), expected.notes.map(\.onset.bitPattern))
        XCTAssertEqual(events.notes.map(\.offset.bitPattern), expected.notes.map(\.offset.bitPattern))
        XCTAssertEqual(events.pedals.map(\.offset.bitPattern), expected.pedals.map(\.offset.bitPattern))
        XCTAssertEqual(events.formatVersion, 2)
        XCTAssertEqual(events.noteEnd, .keyRelease)

        let reopened = try await library.transcription(for: saved)
        XCTAssertEqual(reopened.audioFileUrl.standardizedFileURL, audioURL.standardizedFileURL)
        XCTAssertEqual(reopened.notes, expected.notes)
        XCTAssertEqual(reopened.pedals, expected.pedals)
        XCTAssertEqual(reopened.noteEnd, .keyRelease)
        // The scorer reads its key releases as such, and gets its pedal.
        let scorerInput = try SheetMusicPipeline.input(from: reopened)
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: reopened.noteEnd), .keyRelease)
        XCTAssertEqual(scorerInput.pedals.map(\.onset), expected.pedals.map(\.onset))
    }

    /// A record saved before v0.5.0: format 1, written by the previous app as a binary property
    /// list `{formatVersion: 1, notes: [[onset, offset, key, velocity]], pedals: [[onset, offset]]}`
    /// (the events' own unkeyed encoding, which has not changed). It must open with its notes and
    /// pedals unchanged and be marked as sound-end notes, so the roll draws it as before; its MIDI
    /// (playback and export) is byte for byte what it was.
    func testRecordsOfTheEarlierFormatOpenUnchanged() async throws {
        struct LegacyEvents: Encodable {
            var formatVersion = 1
            var notes: [TranscribedNote]
            var pedals: [SustainPedalEvent]
        }
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        let legacyNotes = notes.sorted { ($0.onset, $0.key) < ($1.onset, $1.key) }
        let legacyData = try encoder.encode(LegacyEvents(notes: legacyNotes, pedals: pedals))
        let events = try TranscriptionEvents.decode(legacyData)
        XCTAssertEqual(events.formatVersion, 1)
        XCTAssertEqual(events.noteEnd, .soundEnd)
        XCTAssertEqual(events.notes, legacyNotes)
        XCTAssertEqual(events.pedals, pedals)

        let source = try sourceAudio()
        let record = try await library.importAudio(from: source) { url in Transcription(audioFileUrl: url, notes: []) }
        record.eventsData = legacyData
        record.modelIdentifier = "v0.4.0"
        let reopened = try await library.transcription(for: record)
        XCTAssertEqual(reopened.noteEnd, .soundEnd)
        XCTAssertEqual(reopened.notes, legacyNotes)
        XCTAssertEqual(reopened.pedals.count, pedals.count)
        XCTAssertEqual(RollModel(transcription: reopened, duration: 20).noteEnd, .soundEnd)
        // The scorer keeps reading its sounding lengths as sustain-extended, with its pedal.
        let scorerInput = try SheetMusicPipeline.input(from: reopened)
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: reopened.noteEnd), .sustainExtended)
        XCTAssertEqual(scorerInput.pedals.map(\.onset), reopened.pedals.map(\.onset))
        XCTAssertEqual(try MidiExport(title: "Old", eventsData: legacyData).midiData(),
                       StandardMidiFile.data(notes: legacyNotes, pedals: pedals))

        // Saving a sound-end transcription keeps format 1; a new one is format 2.
        XCTAssertEqual(TranscriptionEvents(notes: [], pedals: [], noteEnd: .soundEnd).formatVersion, 1)
        XCTAssertEqual(TranscriptionEvents(notes: [], pedals: []).formatVersion, TranscriptionEvents.currentFormatVersion)
        XCTAssertEqual(try TranscriptionEvents.decode(try TranscriptionEvents(notes: notes, pedals: pedals, noteEnd: .soundEnd).encoded()).noteEnd, .soundEnd)

        // A version this build does not know is refused rather than given a guessed meaning.
        for unknown in [0, TranscriptionEvents.currentFormatVersion + 1] {
            let data = try encoder.encode(LegacyEvents(formatVersion: unknown, notes: legacyNotes, pedals: pedals))
            XCTAssertThrowsError(try TranscriptionEvents.decode(data), "format version \(unknown)")
        }
    }

    func testImportWithTheRealModelPersistsTheTranscriptionExactly() async throws {
        let source = try sourceAudio(named: "fixture.wav")
        let engine = try modelEngine()
        let produced = Box<Transcription?>(nil)
        let record = try await library.importAudio(from: source) { url in
            let transcription = try await engine.transcribe(url) { _ in }
            produced.value = transcription
            return transcription
        }
        let transcription = try XCTUnwrap(produced.value)
        XCTAssertGreaterThan(transcription.notes.count, 0)
        XCTAssertEqual(record.noteCount, transcription.notes.count)

        let saved = try XCTUnwrap(try savedRecords().first)
        let events = try TranscriptionEvents.decode(saved.eventsData)
        XCTAssertEqual(events.notes, transcription.notes)
        XCTAssertEqual(events.pedals, transcription.pedals)
        // The stored blob is compact: well under 40 bytes per event.
        XCTAssertLessThan(saved.eventsData.count, 40 * (events.notes.count + events.pedals.count) + 200)
    }

    func testFailedTranscriptionLeavesNoAudioAndNoRecord() async throws {
        let source = try sourceAudio()
        do {
            _ = try await library.importAudio(from: source) { _ in
                throw TranscriptionError.decodingFailed
            }
            XCTFail("Expected the import to fail")
        } catch TranscriptionError.decodingFailed {
            // expected
        }
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
    }

    func testCancelledTranscriptionLeavesNoAudioAndNoRecord() async throws {
        let source = try sourceAudio()
        let started = Box(false)
        let library = try XCTUnwrap(library)
        let task = Task {
            _ = try await library.importAudio(from: source) { url in
                started.value = true
                try await Task.sleep(for: .seconds(60))
                return Transcription(audioFileUrl: url, notes: [])
            }
        }
        while !started.value {
            await Task.yield()
        }
        XCTAssertEqual(try audioDirectoryContents().count, 1, "The copy exists while transcribing")
        task.cancel()
        do {
            try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    func testCancelledCopyThrowsCancellationAndLeavesNothing() async throws {
        let source = try sourceAudio()
        let library = try XCTUnwrap(library)
        let task = Task { () throws in
            // Cancelled before the copy starts.
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try await library.importAudio(from: source) { url in
                Transcription(audioFileUrl: url, notes: [])
            }
        }
        do {
            try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected, not wrapped as a copy failure
        }
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    func testCancellationAfterTheEngineFinishedSavesNothing() async throws {
        let source = try sourceAudio()
        let notes = notes
        do {
            _ = try await library.importAudio(from: source) { url in
                // The user cancels just as the engine returns its result.
                withUnsafeCurrentTask { $0?.cancel() }
                return Transcription(audioFileUrl: url, notes: notes)
            }
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    func testUnreadableSourceFailsWithoutLeavingFiles() async throws {
        let missing = tempDir.appendingPathComponent("does-not-exist.m4a")
        do {
            _ = try await library.importAudio(from: missing) { url in
                XCTFail("Nothing to transcribe")
                return Transcription(audioFileUrl: url, notes: [])
            }
            XCTFail("Expected the import to fail")
        } catch LibraryError.audioCopyFailed {
            // expected
        }
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    // MARK: - Editing

    func testDeleteRemovesTheRecordAndItsAudio() async throws {
        let notes = notes
        let first = try await library.importAudio(from: try sourceAudio(named: "one.wav")) { url in
            Transcription(audioFileUrl: url, notes: notes)
        }
        let second = try await library.importAudio(from: try sourceAudio(named: "two.wav")) { url in
            Transcription(audioFileUrl: url, notes: notes)
        }
        let firstFile = first.audioFilename, secondFile = second.audioFilename
        XCTAssertEqual(try audioDirectoryContents(), [firstFile, secondFile].sorted())

        try library.delete(first)
        XCTAssertEqual(try audioDirectoryContents(), [secondFile])
        XCTAssertEqual(try savedRecords().map(\.audioFilename), [secondFile])
    }

    func testRenamePersistsTrimmedTitlesAndIgnoresBlankOnes() async throws {
        let record = try await library.importAudio(from: try sourceAudio()) { url in
            Transcription(audioFileUrl: url, notes: [])
        }
        try library.rename(record, to: "  Für Elise \n", composer: "")
        XCTAssertEqual(try savedRecords().first?.title, "Für Elise")

        try library.rename(record, to: "   ", composer: "")
        XCTAssertEqual(record.title, "Für Elise")
        XCTAssertEqual(try savedRecords().first?.title, "Für Elise")
    }

    func testOrphanedAudioFilesAreRemoved() async throws {
        let record = try await library.importAudio(from: try sourceAudio()) { url in
            Transcription(audioFileUrl: url, notes: [])
        }
        // Leftovers of an import interrupted mid-transcription and mid-copy.
        try Data([1, 2, 3]).write(to: audioDir.appendingPathComponent("\(UUID().uuidString).m4a"))
        try Data([4]).write(to: audioDir.appendingPathComponent(".\(UUID().uuidString).partial"))
        XCTAssertEqual(try audioDirectoryContents().count, 3)

        let removed = try library.removeOrphanedAudioFiles()
        XCTAssertEqual(removed.count, 2)
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    // MARK: - Sharing

    func testMidiExportWritesTheStandardMidiFileUnderTheTitle() async throws {
        let notes = notes, pedals = pedals
        let record = try await library.importAudio(from: try sourceAudio(), title: "Nocturne: Op. 9/2") { url in
            Transcription(audioFileUrl: url, notes: notes, pedals: pedals)
        }
        let export = MidiExport(record: record)
        XCTAssertEqual(export.fileName, "Nocturne- Op. 9-2.mid")

        let url = try export.writeTemporaryFile()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        XCTAssertEqual(url.lastPathComponent, "Nocturne- Op. 9-2.mid")
        let sorted = Transcription(audioFileUrl: url, notes: notes, pedals: pedals)
        XCTAssertEqual(try Data(contentsOf: url), StandardMidiFile.data(notes: sorted.notes, pedals: sorted.pedals))

        XCTAssertEqual(MidiExport(title: "  ", eventsData: Data()).fileName, "Transcription.mid")
    }

    func testLongTitlesGiveABoundedFileNameAndFailedExportsLeaveNothing() throws {
        let long = String(repeating: "Sonate für Klavier / ", count: 40)
        let name = MidiExport(title: long, eventsData: Data()).fileName
        XCTAssertLessThanOrEqual(name.utf8.count, MidiExport.maximumFileNameBytes)
        XCTAssertTrue(name.hasSuffix(".mid"))
        XCTAssertFalse(name.contains("/"))
        XCTAssertEqual(MidiExport(title: String(repeating: "界", count: 200), eventsData: Data()).fileName.utf8.count <= MidiExport.maximumFileNameBytes, true)

        let before = (try? FileManager.default.contentsOfDirectory(atPath: MidiExport.temporaryDirectory.path)) ?? []
        XCTAssertThrowsError(try MidiExport(title: long, eventsData: Data("not events".utf8)).writeTemporaryFile())
        let after = (try? FileManager.default.contentsOfDirectory(atPath: MidiExport.temporaryDirectory.path)) ?? []
        XCTAssertEqual(before, after)
    }

    /// All notes are drawn up to the limit, and as many as the limit, from the whole piece, above it.
    func testThumbnailDrawsAtMostItsMaximumOfNotes() async throws {
        let limit = NotesThumbnail.Thumbnail.maximumNotes
        for count in [1, limit - 1, limit, limit + 1, 2 * limit - 1, 2 * limit, 2 * limit + 1] {
            let notes = (0..<count).map { TranscribedNote(onset: Double($0), offset: Double($0) + 0.5, key: 60, velocity: 80) }
            let data = try TranscriptionEvents(notes: notes, pedals: []).encoded()
            let drawn = await NotesThumbnail.Thumbnail.make(from: data).notes
            XCTAssertEqual(drawn.count, min(count, limit), "\(count) notes")
            XCTAssertEqual(Set(drawn.map(\.start)).count, drawn.count, "\(count) notes: none twice")
            XCTAssertEqual(drawn.first?.start, 0)
            XCTAssertGreaterThan(try XCTUnwrap(drawn.last).end, 0.99, "\(count) notes: up to the end")
        }
    }

    func testStaleInboxFilesAreSweptButFreshOnesKept() throws {
        let inbox = tempDir.appendingPathComponent("Inbox", isDirectory: true)
        try FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
        try Data([1]).write(to: inbox.appendingPathComponent("old.m4a"))
        XCTAssertEqual(ImportController.removeStaleFiles(in: inbox, olderThan: 120), 0, "A just-delivered file stays")
        XCTAssertEqual(ImportController.removeStaleFiles(in: inbox, olderThan: 120, now: .now.addingTimeInterval(3600)), 1)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: inbox.path), [])
    }

    func testInboxCopiesAreRecognised() throws {
        let documents = try XCTUnwrap(FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first)
        XCTAssertTrue(ImportController.isInboxCopy(documents.appendingPathComponent("Inbox/Memo.m4a")))
        XCTAssertFalse(ImportController.isInboxCopy(documents.appendingPathComponent("Inbox")))
        XCTAssertFalse(ImportController.isInboxCopy(documents.appendingPathComponent("Memo.m4a")))
        XCTAssertFalse(ImportController.isInboxCopy(tempDir.appendingPathComponent("Inbox/Memo.m4a")))
    }
}
