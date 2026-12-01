//
//  TranscriptionLibrary.swift
//  PianoTranscriber
//

import AVFoundation
import Foundation
import SwiftData

enum LibraryError: LocalizedError {
    case audioCopyFailed(Error)
    case saveFailed(Error)
    case eventsUnreadable(Error)

    var errorDescription: String? {
        switch self {
        case .audioCopyFailed(let error):
            "The audio file could not be copied into the app: \(error.localizedDescription)"
        case .saveFailed(let error):
            "The library could not be saved: \(error.localizedDescription)"
        case .eventsUnreadable(let error):
            "The saved notes could not be read: \(error.localizedDescription)"
        }
    }
}

/// Saved transcriptions: the SwiftData records plus their audio files.
///
/// Every audio file belongs to exactly one record and is stored under a UUID-based name in
/// `audioDirectory`; records keep only that file name. Imports copy the source first and
/// transcribe the copy, so security-scoped access is only needed while copying.
@MainActor
final class TranscriptionLibrary {
    /// Transcribes the audio at the given URL (the library's own copy). Throws
    /// `CancellationError` when the calling task is cancelled.
    typealias Transcribe = @MainActor (URL) async throws -> Transcription

    let modelContext: ModelContext
    let audioDirectory: URL
    let modelIdentifier: String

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

        do {
            try await Self.copyAtomically(from: sourceURL, to: audioURL)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw LibraryError.audioCopyFailed(error)
        }

        do {
            try Task.checkCancellation()
            let transcription = try await transcribe(audioURL)
            // Cancelled after the engine finished: don't save the result.
            try Task.checkCancellation()

            let duration = await Self.duration(of: audioURL)
            let record = TranscriptionRecord(
                id: id,
                title: title ?? Self.defaultTitle(for: sourceURL),
                createdAt: .now,
                duration: duration,
                source: source,
                audioFilename: filename,
                noteCount: transcription.notes.count,
                modelIdentifier: modelIdentifier,
                eventsData: try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals).encoded()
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

    /// Duration from the file header, or 0 if it cannot be read.
    @concurrent
    nonisolated static func duration(of url: URL) async -> Double {
        guard let file = try? AVAudioFile(forReading: url), file.fileFormat.sampleRate > 0 else { return 0 }
        return Double(file.length) / file.fileFormat.sampleRate
    }

    // MARK: - Reading

    func events(for record: TranscriptionRecord) async throws -> TranscriptionEvents {
        do {
            return try await TranscriptionEvents.decodeInBackground(record.eventsData)
        } catch {
            throw LibraryError.eventsUnreadable(error)
        }
    }

    /// The record as a playable transcription, backed by the library's audio file.
    func transcription(for record: TranscriptionRecord) async throws -> Transcription {
        let audioURL = audioURL(for: record)
        let events = try await events(for: record)
        return Transcription(audioFileUrl: audioURL, notes: events.notes, pedals: events.pedals)
    }

    // MARK: - Editing

    /// Sets the title (trimmed). Blank titles are ignored.
    func rename(_ record: TranscriptionRecord, to newTitle: String) throws {
        let title = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, title != record.title else { return }
        record.title = title
        try save()
    }

    /// Deletes the record and its audio file.
    func delete(_ record: TranscriptionRecord) throws {
        let audioURL = audioURL(for: record)
        modelContext.delete(record)
        try save()
        // If this fails the file is an orphan, which `removeOrphanedAudioFiles` cleans up later.
        try? FileManager.default.removeItem(at: audioURL)
    }

    /// Removes files in the audio directory that no record refers to: leftovers of imports that
    /// were interrupted (e.g. the app was killed mid-transcription). Call it when no import is
    /// running, i.e. at launch. Returns the removed file names.
    @discardableResult
    func removeOrphanedAudioFiles() throws -> [String] {
        var descriptor = FetchDescriptor<TranscriptionRecord>()
        descriptor.propertiesToFetch = [\.audioFilename]
        let referenced = Set(try modelContext.fetch(descriptor).map(\.audioFilename))
        let fileManager = FileManager.default
        var removed: [String] = []
        for name in try fileManager.contentsOfDirectory(atPath: audioDirectory.path(percentEncoded: false)) where !referenced.contains(name) {
            if (try? fileManager.removeItem(at: audioDirectory.appending(path: name, directoryHint: .notDirectory))) != nil {
                removed.append(name)
            }
        }
        return removed.sorted()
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
