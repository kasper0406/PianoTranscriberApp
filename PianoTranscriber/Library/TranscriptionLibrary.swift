//
//  TranscriptionLibrary.swift
//  PianoTranscriber
//

import AVFoundation
import Foundation
import SwiftData

enum LibraryError: LocalizedError {
    case audioCopyFailed(Error)
    case recordingNotMoved(Error)
    case saveFailed(Error)
    case eventsUnreadable(Error)
    case audioUnreadable

    var errorDescription: String? {
        switch self {
        case .audioCopyFailed(let error):
            "The audio file could not be copied into the app: \(error.localizedDescription)"
        case .recordingNotMoved(let error):
            "The recording could not be added to the library: \(error.localizedDescription)"
        case .saveFailed(let error):
            "The library could not be saved: \(error.localizedDescription)"
        case .eventsUnreadable(let error):
            "The saved notes could not be read: \(error.localizedDescription)"
        case .audioUnreadable:
            "The audio file could not be read."
        }
    }
}

/// Saved transcriptions: the SwiftData records plus their audio files.
///
/// Every audio file belongs to exactly one record and is stored under a UUID-based name in
/// `audioDirectory`; records keep only that file name.
///
/// Imports copy the source first, transcribe the copy and save a record only on success: the
/// user still has the source, so a failed import leaves nothing behind. Recordings are the only
/// copy of a performance, so they are saved first and transcribed second: the finished file is
/// adopted in place and its record saved as not transcribed (`isTranscribed == false`), and
/// `transcribe(_:transcribe:)` fills in the notes later. A failed, cancelled or interrupted
/// transcription leaves the record and its audio as they were.
@MainActor
final class TranscriptionLibrary {
    /// Transcribes the audio at the given URL (the library's own copy). Throws
    /// `CancellationError` when the calling task is cancelled.
    typealias Transcribe = @MainActor (URL) async throws -> Transcription

    let modelContext: ModelContext
    let audioDirectory: URL
    let modelIdentifier: String

    /// Files in the audio directory that belong to work in progress (a recording, an import being
    /// transcribed) and have no record yet; the orphan sweep leaves them alone.
    private var filesInUse: Set<String> = []

    init(modelContext: ModelContext, audioDirectory: URL, modelIdentifier: String = TranscriptionEngine.modelIdentifier) throws {
        self.modelContext = modelContext
        self.audioDirectory = audioDirectory
        self.modelIdentifier = modelIdentifier
        try FileManager.default.createDirectory(at: audioDirectory, withIntermediateDirectories: true)
    }

    /// `Application Support/Transcriptions/Audio`.
    static func defaultAudioDirectory() throws -> URL {
        try FileManager.default
            .url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appending(path: "Transcriptions/Audio", directoryHint: .isDirectory)
    }

    func audioURL(for record: TranscriptionRecord) -> URL {
        audioDirectory.appending(path: record.audioFilename, directoryHint: .notDirectory)
    }

    // MARK: - Recording

    /// Recordings are AAC in an MPEG-4 container; `AVAudioRecorder` picks the container from this.
    static let recordingExtension = "m4a"

    /// Recordings shorter than this are not worth keeping (nothing useful to transcribe).
    static let minimumRecordingDuration: TimeInterval = 1

    /// How long an abandoned recording that cannot be read is kept.
    private static let unreadableRecordingLifetime: TimeInterval = 7 * 24 * 60 * 60

    private static let recordingSuffix = ".recording.\(recordingExtension)"

    private static func recordingFilename(for id: UUID) -> String {
        ".\(id.uuidString)\(recordingSuffix)"
    }

    /// The id in a name made by `makeRecordingURL()`; it becomes the record's id, so the sweep can
    /// tell which record a recording that was not renamed yet belongs to.
    private static func recordingID(inName name: String) -> UUID? {
        guard name.hasPrefix("."), name.hasSuffix(recordingSuffix) else { return nil }
        return UUID(uuidString: String(name.dropFirst().dropLast(recordingSuffix.count)))
    }

    /// The name a recording is kept under once its record is saved.
    private static func adoptedFilename(for id: UUID) -> String {
        "\(id.uuidString).\(recordingExtension)"
    }

    /// A new file for a recording in progress: hidden, in the audio directory (so adopting it is
    /// a rename) and protected from `removeOrphanedAudioFiles` until it is saved or discarded.
    /// One left behind by a killed app is recovered or swept at the next launch (see
    /// `removeOrphanedAudioFiles`).
    func makeRecordingURL() -> URL {
        let name = Self.recordingFilename(for: UUID())
        filesInUse.insert(name)
        return audioDirectory.appending(path: name, directoryHint: .notDirectory)
    }

    /// Removes a recording made with `makeRecordingURL()` that is not wanted.
    func discardRecording(at url: URL) {
        try? FileManager.default.removeItem(at: url)
        filesInUse.remove(url.lastPathComponent)
    }

    /// Adopts a finished recording made with `makeRecordingURL()` and saves it right away as a
    /// record that is not transcribed yet (no notes), with the `recorded` source. Transcribe it
    /// afterwards with `transcribe(_:transcribe:)`.
    ///
    /// - Parameter duration: The length in seconds, or nil if it could not be read (stored as 0
    ///   until a transcription reads it again).
    /// The record is saved before the file is renamed. If the app is killed in between, the file
    /// still has its recording name, and the next launch's sweep finishes the rename. The other
    /// way round it would look like a leftover, and the sweep would delete it.
    ///
    /// - Throws: If the record cannot be saved or the file cannot be renamed. The recording is
    ///   then left under its own name and still protected from the sweep, which tries to recover
    ///   it at the next launch; it is never deleted here.
    func saveRecording(at recordingURL: URL, title: String, duration: Double?, createdAt: Date = .now) throws -> TranscriptionRecord {
        let id = Self.recordingID(inName: recordingURL.lastPathComponent) ?? UUID()
        let filename = Self.adoptedFilename(for: id)
        let audioURL = audioDirectory.appending(path: filename, directoryHint: .notDirectory)
        let record = TranscriptionRecord(
            id: id,
            title: title,
            createdAt: createdAt,
            duration: duration ?? 0,
            source: .recorded,
            audioFilename: filename,
            noteCount: 0,
            modelIdentifier: "",
            eventsData: try TranscriptionEvents(notes: [], pedals: []).encoded(),
            isTranscribed: false
        )
        modelContext.insert(record)
        try save()
        do {
            try FileManager.default.moveItem(at: recordingURL, to: audioURL)
        } catch {
            // If this fails too, the sweep finds the record and tries the rename again.
            modelContext.delete(record)
            try? save()
            throw LibraryError.recordingNotMoved(error)
        }
        filesInUse.remove(recordingURL.lastPathComponent)
        return record
    }

    /// Transcribes a saved record's audio and stores the notes in the record, marking it
    /// transcribed. Used for recordings saved with `saveRecording`, which are transcribed after
    /// they are saved (and again whenever the user retries).
    ///
    /// If transcribing or saving fails, or the calling task is cancelled, the record and its
    /// audio stay exactly as they were.
    func transcribe(_ record: TranscriptionRecord, transcribe: Transcribe) async throws {
        let audioURL = audioURL(for: record)
        try Task.checkCancellation()
        let transcription = try await transcribe(audioURL)
        // Cancelled after the engine finished, or the record was deleted meanwhile.
        try Task.checkCancellation()
        guard !record.isDeleted, record.modelContext != nil else { throw CancellationError() }

        let eventsData = try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals,
                                                 noteEnd: transcription.noteEnd).encoded()
        let duration = try? await Self.duration(of: audioURL)
        try Task.checkCancellation()
        guard !record.isDeleted, record.modelContext != nil else { throw CancellationError() }
        record.eventsData = eventsData
        record.noteCount = transcription.notes.count
        record.modelIdentifier = modelIdentifier
        if let duration {
            record.duration = duration
        }
        record.isTranscribed = true
        // On failure `save()` rolls back, so the record is not transcribed again.
        try save()
    }

    /// "Recording 1 Dec, 20:15" ("Recording Dec 1, 8:15 PM" in the US): day, abbreviated month
    /// and time in the user's format, without the year, so it fits on one line in the library.
    /// Day and time are formatted separately because the combined format reads "1 Dec at 20:15".
    static func recordingTitle(for date: Date, locale: Locale = .autoupdatingCurrent, timeZone: TimeZone = .autoupdatingCurrent) -> String {
        var calendar = Calendar(identifier: locale.calendar.identifier)
        calendar.timeZone = timeZone
        let base = Date.FormatStyle(locale: locale, calendar: calendar, timeZone: timeZone)
        let day = date.formatted(base.day().month(.abbreviated))
        let time = date.formatted(base.hour().minute())
        return String(localized: "Recording \(day), \(time)", comment: "Default title of a recording: day and month, then time")
    }

    // MARK: - Import

    /// Copies `sourceURL` into the library, transcribes the copy and saves a record for it.
    ///
    /// If copying, transcribing or saving fails, or the calling task is cancelled, the copy is
    /// removed and no record is saved.
    func importAudio(
        from sourceURL: URL,
        title: String? = nil,
        source: TranscriptionSource = .imported,
        transcribe: Transcribe
    ) async throws -> TranscriptionRecord {
        let id = UUID()
        let fileExtension = sourceURL.pathExtension.lowercased()
        let filename = fileExtension.isEmpty ? id.uuidString : "\(id.uuidString).\(fileExtension)"
        let audioURL = audioDirectory.appending(path: filename, directoryHint: .notDirectory)
        filesInUse.insert(filename)
        defer { filesInUse.remove(filename) }

        do {
            try await Self.copyAtomically(from: sourceURL, to: audioURL)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw LibraryError.audioCopyFailed(error)
        }

        return try await transcribeAndSave(
            id: id, audioURL: audioURL, title: title ?? Self.defaultTitle(for: sourceURL), source: source, transcribe: transcribe
        )
    }

    /// Transcribes `audioURL` (already in the audio directory) and saves a record for it. On any
    /// failure or cancellation the file is removed and nothing is saved.
    private func transcribeAndSave(
        id: UUID,
        audioURL: URL,
        title: String,
        source: TranscriptionSource,
        transcribe: Transcribe
    ) async throws -> TranscriptionRecord {
        do {
            try Task.checkCancellation()
            let transcription = try await transcribe(audioURL)
            // Cancelled after the engine finished: don't save the result.
            try Task.checkCancellation()

            let duration = (try? await Self.duration(of: audioURL)) ?? 0
            let record = TranscriptionRecord(
                id: id,
                title: title,
                createdAt: .now,
                duration: duration,
                source: source,
                audioFilename: audioURL.lastPathComponent,
                noteCount: transcription.notes.count,
                modelIdentifier: modelIdentifier,
                eventsData: try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals,
                                                    noteEnd: transcription.noteEnd).encoded()
            )
            try Task.checkCancellation()
            modelContext.insert(record)
            try save()
            return record
        } catch {
            try? FileManager.default.removeItem(at: audioURL)
            throw error
        }
    }

    static func defaultTitle(for url: URL) -> String {
        let name = url.deletingPathExtension().lastPathComponent.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? String(localized: "Untitled") : name
    }

    /// Copies `source` to `destination` so that `destination` only ever appears complete: the data
    /// is copied to a hidden staging name in the same directory and then renamed. Coordinated so
    /// that files not yet downloaded (e.g. from iCloud Drive) are fetched first.
    ///
    /// Cancelling the calling task cancels the coordination (which interrupts waiting for a
    /// download) and throws `CancellationError`; nothing is left at `destination`.
    @concurrent
    nonisolated static func copyAtomically(from source: URL, to destination: URL) async throws {
        try Task.checkCancellation()
        let coordinator = CoordinatorBox()
        try await withTaskCancellationHandler {
            try coordinatedCopy(from: source, to: destination, coordinator: coordinator.coordinator)
        } onCancel: {
            coordinator.coordinator.cancel()
        }
    }

    /// `NSFileCoordinator.cancel()` may be called from any thread.
    private final class CoordinatorBox: @unchecked Sendable {
        let coordinator = NSFileCoordinator()
    }

    private nonisolated static func coordinatedCopy(from source: URL, to destination: URL, coordinator: NSFileCoordinator) throws {
        let isAccessing = source.startAccessingSecurityScopedResource()
        defer {
            if isAccessing {
                source.stopAccessingSecurityScopedResource()
            }
        }

        let fileManager = FileManager.default
        let staging = destination.deletingLastPathComponent()
            .appending(path: ".\(UUID().uuidString).partial", directoryHint: .notDirectory)
        var coordinationError: NSError?
        var copyError: Error?
        coordinator.coordinate(readingItemAt: source, options: [], error: &coordinationError) { readableURL in
            do {
                try fileManager.copyItem(at: readableURL, to: staging)
                try fileManager.moveItem(at: staging, to: destination)
            } catch {
                try? fileManager.removeItem(at: staging)
                copyError = error
            }
        }
        if Task.isCancelled {
            // Cancelled while waiting, or while copying (which cannot be interrupted): either way
            // the result is not wanted.
            try? fileManager.removeItem(at: destination)
            throw CancellationError()
        }
        if let error = coordinationError ?? copyError {
            throw error
        }
    }

    /// Duration from the file header, off the main actor. Throws if the file cannot be read: an
    /// unknown duration is not a short one.
    @concurrent
    nonisolated static func duration(of url: URL) async throws -> Double {
        try probeDuration(of: url)
    }

    private nonisolated static func probeDuration(of url: URL) throws -> Double {
        let file = try AVAudioFile(forReading: url)
        guard file.fileFormat.sampleRate > 0 else { throw LibraryError.audioUnreadable }
        return Double(file.length) / file.fileFormat.sampleRate
    }

    // MARK: - Reading

    /// The record's events, decoded from `eventsData` (the record's own when nil).
    func events(for record: TranscriptionRecord, eventsData: Data? = nil) async throws -> TranscriptionEvents {
        do {
            return try await TranscriptionEvents.decodeInBackground(eventsData ?? record.eventsData)
        } catch {
            throw LibraryError.eventsUnreadable(error)
        }
    }

    /// The record as a playable transcription, backed by the library's audio file; decoded from
    /// `eventsData` (bytes read from the record) when given, so a caller keying saved data by
    /// the bytes has the ones decoded.
    func transcription(for record: TranscriptionRecord, eventsData: Data? = nil) async throws -> Transcription {
        let audioURL = audioURL(for: record)
        let events = try await events(for: record, eventsData: eventsData)
        return Transcription(audioFileUrl: audioURL, notes: events.notes, pedals: events.pedals, noteEnd: events.noteEnd)
    }

    // MARK: - Editing

    /// Sets the title (trimmed). Blank titles are ignored.
    func rename(_ record: TranscriptionRecord, to newTitle: String) throws {
        let title = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, title != record.title else { return }
        record.title = title
        try save()
    }

    /// Sets the title and the composer together (an empty composer clears it). Saves only when
    /// something changed; an empty title leaves the title as it is.
    func rename(_ record: TranscriptionRecord, to newTitle: String, composer newComposer: String) throws {
        let title = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmed = newComposer.trimmingCharacters(in: .whitespacesAndNewlines)
        let composer = trimmed.isEmpty ? nil : trimmed
        var changed = false
        if !title.isEmpty, title != record.title {
            record.title = title
            changed = true
        }
        if composer != record.composer {
            record.composer = composer
            changed = true
        }
        if changed { try save() }
    }

    /// Stores the piece's sheet music options (nil for the default). Writes only when they change.
    func saveScoreOptions(_ options: ScoreOptions, for record: TranscriptionRecord) throws {
        guard !record.isDeleted, record.modelContext != nil else { return }
        let data = options.isDefault ? nil : try options.encoded()
        guard data != record.scoreOptions else { return }
        record.scoreOptions = data
        try save()
    }

    /// Stores the sheet music corrections with the record (none when they are empty). Corrections a
    /// newer version of the app stored are never replaced.
    func saveScoreCorrections(_ corrections: ScoreCorrections, for record: TranscriptionRecord) throws {
        guard !record.isDeleted, record.modelContext != nil else { return }
        if let stored = record.scoreCorrections, ScoreCorrections.isFromNewerVersion(stored) { return }
        let data = corrections == ScoreCorrections() ? nil : try corrections.encoded()
        guard data != record.scoreCorrections else { return }
        record.scoreCorrections = data
        try save()
    }

    /// Stores the score's bars (`StoredScoreBars`) with the record, replacing any. Not for a
    /// deleted record. Writes only when the bytes change.
    func saveScoreBars(_ data: Data, for record: TranscriptionRecord) throws {
        guard !record.isDeleted, record.modelContext != nil, record.scoreBars != data else { return }
        record.scoreBars = data
        try save()
    }

    /// Reads the record's saved beat tracker output off the main actor (it is megabytes): in a
    /// context of its own on the library's container, so the main context is not touched. A
    /// record deleted meanwhile reads as nothing; a read racing a save may see the older bytes,
    /// which their key and checksum then refuse or accept as they are.
    func scorerBeatsLoader(for record: TranscriptionRecord) -> @Sendable () async -> Data? {
        let container = modelContext.container
        let id = record.persistentModelID
        return {
            await ScorerBeatsReader(modelContainer: container).scorerBeats(of: id)
        }
    }

    /// Stores the scorer's beat tracker output (`StoredScorerBeats`) with the record, replacing any.
    /// Not for a deleted record.
    func saveScorerBeats(_ data: Data, for record: TranscriptionRecord) throws {
        guard !record.isDeleted, record.modelContext != nil else { return }
        record.scorerBeats = data
        try save()
    }

    /// Deletes the record and its audio file (and with the record what was saved of its score).
    func delete(_ record: TranscriptionRecord) throws {
        let audioURL = audioURL(for: record)
        // A recording that was not renamed yet (see `saveRecording`) would be recovered at the next
        // launch if it still had its recording name after its record is gone, so a failure to
        // rename it fails the deletion.
        let recordingURL = audioDirectory.appending(path: Self.recordingFilename(for: record.id), directoryHint: .notDirectory)
        if FileManager.default.fileExists(atPath: recordingURL.path(percentEncoded: false)) {
            try FileManager.default.moveItem(at: recordingURL, to: audioURL)
        }
        modelContext.delete(record)
        try save()
        // If this fails the file is an orphan, which `removeOrphanedAudioFiles` cleans up later.
        try? FileManager.default.removeItem(at: audioURL)
    }

    /// Cleans up the audio directory at launch. A file that a record refers to, or that belongs
    /// to a recording or import still in progress, is never touched. Of the rest:
    /// - a recording whose record was saved, but which the app was killed before renaming, gets the
    ///   name its record refers to;
    /// - any other recording left under its in-progress name (the app was killed while recording,
    ///   or saving it failed) is recovered as a record that is not transcribed, if it is a readable
    ///   recording of at least `minimumRecordingDuration`;
    /// - a recording that cannot be read is tried again at later launches, and removed once it is
    ///   older than `unreadableRecordingLifetime`;
    /// - everything else is removed: leftovers of interrupted imports (the user still has the
    ///   source) and recordings that are too short.
    ///
    /// Returns the removed file names.
    @discardableResult
    func removeOrphanedAudioFiles() throws -> [String] {
        var descriptor = FetchDescriptor<TranscriptionRecord>()
        descriptor.propertiesToFetch = [\.audioFilename]
        let referenced = Set(try modelContext.fetch(descriptor).map(\.audioFilename))
        let fileManager = FileManager.default
        var removed: [String] = []
        for name in try fileManager.contentsOfDirectory(atPath: audioDirectory.path(percentEncoded: false))
        where !referenced.contains(name) && !filesInUse.contains(name) {
            let url = audioDirectory.appending(path: name, directoryHint: .notDirectory)
            if let id = Self.recordingID(inName: name), referenced.contains(Self.adoptedFilename(for: id)) {
                // If this fails, it is left for the next launch.
                try? fileManager.moveItem(at: url, to: audioDirectory.appending(path: Self.adoptedFilename(for: id), directoryHint: .notDirectory))
                continue
            }
            if name.hasSuffix(Self.recordingSuffix) {
                switch recoverRecording(at: url) {
                case .recovered, .kept: continue
                case .unusable: break
                }
            }
            if (try? fileManager.removeItem(at: url)) != nil {
                removed.append(name)
            }
        }
        return removed.sorted()
    }

    private enum Recovery {
        case recovered
        /// Could not be read or saved now; left for the next launch.
        case kept
        case unusable
    }

    private func recoverRecording(at url: URL) -> Recovery {
        let dates = try? url.resourceValues(forKeys: [.creationDateKey, .contentModificationDateKey])
        guard let duration = try? Self.probeDuration(of: url) else {
            // Usually the app was killed while recording, which leaves a file that can never be
            // read. But that is not certain, and it may be the only copy.
            let age = Date.now.timeIntervalSince(dates?.contentModificationDate ?? .now)
            return age > Self.unreadableRecordingLifetime ? .unusable : .kept
        }
        guard duration >= Self.minimumRecordingDuration else { return .unusable }
        let createdAt = dates?.creationDate ?? .now
        do {
            _ = try saveRecording(at: url, title: Self.recordingTitle(for: createdAt), duration: duration, createdAt: createdAt)
            return .recovered
        } catch {
            return .kept
        }
    }

    private func save() throws {
        do {
            try modelContext.save()
        } catch {
            // Undo the unsaved change so the in-memory state matches the store.
            modelContext.rollback()
            throw LibraryError.saveFailed(error)
        }
    }
}

/// Reads `TranscriptionRecord.scorerBeats` in its own context (off the main actor).
@ModelActor
actor ScorerBeatsReader {
    func scorerBeats(of id: PersistentIdentifier) -> Data? {
        var descriptor = FetchDescriptor<TranscriptionRecord>(predicate: #Predicate { $0.persistentModelID == id })
        descriptor.fetchLimit = 1
        return (try? modelContext.fetch(descriptor))?.first?.scorerBeats
    }
}
