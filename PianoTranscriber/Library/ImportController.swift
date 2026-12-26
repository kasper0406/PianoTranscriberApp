//
//  ImportController.swift
//  PianoTranscriber
//

import Foundation
import Observation

/// Runs transcriptions one at a time (files from the picker or "Open in…" from other apps, and
/// saved recordings) and publishes the state the transcribing screen and navigation follow.
@MainActor
@Observable
final class ImportController {
    /// An import is queued or running. The screen stays on meanwhile: locking it would put the app in
    /// the background, where a transcription has to wait.
    private(set) var isImporting = false {
        didSet { if isImporting != oldValue { keepScreenAwake(isImporting) } }
    }
    /// How far the transcription that is running has come.
    private(set) var progress: InferenceProgress = .notRunning
    /// The record saved (or transcribed) by the most recent successful run; the library
    /// navigates to it.
    private(set) var importedRecord: TranscriptionRecord?
    /// Identifies the request being processed: set as each one starts (before a file is
    /// copied, or as a recording is handed off), so the transcribing screen starts each over.
    private(set) var run = 0
    /// The run that produced `importedRecord`.
    private(set) var importedRun = 0
    /// What failed since the user last acknowledged a failure, in order.
    private var failures: [Failure] = []

    private struct Failure {
        /// The imported file's name or the recording's title.
        let name: String
        let message: String
    }

    /// The failures to show the user, once nothing is importing any more: the queue goes on after
    /// a failure, so there can be several. Nil when there are none.
    var failureMessage: String? {
        guard !isImporting, !failures.isEmpty else { return nil }
        return failures.map { "\($0.name): \($0.message)" }.joined(separator: "\n\n")
    }

    /// Whether the transcribing screen should be shown: while importing, and until the failures
    /// have been acknowledged (the failure alert is presented from that screen).
    var isShowingProgress: Bool { isImporting || !failures.isEmpty }

    @ObservationIgnored private let library: TranscriptionLibrary
    @ObservationIgnored private let engine = TranscriptionEngine()
    /// Replaces `engine` in tests.
    @ObservationIgnored private let replacement: TranscriptionLibrary.Transcribe?
    @ObservationIgnored private let keepScreenAwake: @MainActor (Bool) -> Void
    @ObservationIgnored private var queue: [Request] = []
    @ObservationIgnored private var task: Task<Void, Never>?

    private enum Request {
        /// Copy into the library and transcribe; `removeSource` removes `url` afterwards (a copy
        /// the system placed in Documents/Inbox for us).
        case file(URL, removeSource: Bool)
        /// Transcribe a saved record that is not transcribed yet (a recording), in place.
        case record(TranscriptionRecord)
        /// A file that could not be had, reported in its turn like one that cannot be copied.
        case unreadable(name: String, error: any Error)
    }

    /// - Parameter transcribe: replaces the model in tests.
    init(library: TranscriptionLibrary, transcribe: TranscriptionLibrary.Transcribe? = nil,
         keepScreenAwake: @escaping @MainActor (Bool) -> Void = { ScreenAwake.shared.keep($0, for: .transcribing) }) {
        self.library = library
        self.keepScreenAwake = keepScreenAwake
        replacement = transcribe
    }

    func importFile(at url: URL, removeSourceAfterImport: Bool = false) {
        enqueue(.file(url, removeSource: removeSourceAfterImport))
    }

    /// Reports a file another app offered (a drop) but did not deliver.
    func reportUnreadableFile(named name: String, error: any Error) {
        enqueue(.unreadable(name: name, error: error))
    }

    /// Transcribes a saved record that is not transcribed yet (a recording) and updates it in
    /// place. If that fails or is cancelled, the record and its audio stay in the library.
    func transcribe(_ record: TranscriptionRecord) {
        enqueue(.record(record))
    }

    /// The user has seen `failureMessage`. Starts what was requested meanwhile.
    func acknowledgeFailures() {
        guard !isImporting else { return }
        failures.removeAll()
        processIfPossible()
    }

    private func enqueue(_ request: Request) {
        queue.append(request)
        processIfPossible()
    }

    /// Requests made while failures are being shown wait until those are acknowledged, so the
    /// message on screen always covers everything that `acknowledgeFailures()` clears.
    private func processIfPossible() {
        guard !queue.isEmpty, isImporting || failures.isEmpty else { return }
        isImporting = true
        if task == nil {
            startProcessing()
        }
    }

    /// Cancels the running import and drops the queued ones. The progress screen goes away
    /// immediately, unless earlier failures are still to be shown; the abandoned run cleans up
    /// after itself in the background.
    func cancel() {
        let dropped = queue
        queue.removeAll()
        dropped.forEach(cleanUp)
        task?.cancel()
        isImporting = false
    }

    /// Removes copies the system left in this app's Documents/Inbox when the app was killed
    /// during an earlier import. Call it at launch, before the importer accepts work; does
    /// nothing if an import is queued or running.
    ///
    /// Files modified within the last two minutes are kept: on a cold launch from "Open in…" the
    /// system has just placed the file to import there, before the app can receive its URL.
    func removeStaleInboxFiles() {
        guard !isImporting, task == nil, queue.isEmpty,
              let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        Self.removeStaleFiles(in: documents.appending(path: "Inbox", directoryHint: .isDirectory), olderThan: 120)
    }

    /// Removes the items in `directory` last modified more than `age` seconds before `now`.
    /// Returns the number removed.
    @discardableResult
    static func removeStaleFiles(in directory: URL, olderThan age: TimeInterval, now: Date = .now) -> Int {
        let fileManager = FileManager.default
        guard let items = try? fileManager.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey]) else { return 0 }
        var removed = 0
        for item in items {
            let modified = (try? item.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
            if now.timeIntervalSince(modified) > age, (try? fileManager.removeItem(at: item)) != nil {
                removed += 1
            }
        }
        return removed
    }

    private func startProcessing() {
        task = Task { [weak self] in
            await self?.processQueue()
        }
    }

    private func processQueue() async {
        while !Task.isCancelled, !queue.isEmpty {
            let request = queue.removeFirst()
            defer { cleanUp(request) }
            run += 1
            // Read before the work: a record may be deleted while it is transcribed.
            let name: String
            switch request {
            case .file(let url, _):
                name = url.lastPathComponent
            case .record(let record):
                // Deleted while it waited in the queue.
                guard record.isAvailable else { continue }
                name = record.title
            case .unreadable(let fileName, _):
                name = fileName
            }
            do {
                let result: TranscriptionRecord
                switch request {
                case .file(let url, _):
                    result = try await library.importAudio(from: url, transcribe: transcribeAudio)
                case .record(let record):
                    try await library.transcribe(record, transcribe: transcribeAudio)
                    result = record
                case .unreadable(_, let error):
                    throw LibraryError.audioCopyFailed(error)
                }
                importedRun = run
                importedRecord = result
            } catch is CancellationError {
                // Cancelled by the user: an import's copy has been removed by the library, a
                // recording stays in it, not transcribed.
            } catch {
                // An error caused by the cancellation itself (e.g. an interrupted copy) is not a failure.
                guard !Task.isCancelled else { break }
                var message = error.localizedDescription
                if case .record = request {
                    message = String(localized: "\(message) The recording is kept in your library; tap it there to try again.")
                }
                failures.append(Failure(name: name, message: message))
            }
        }
        task = nil
        if queue.isEmpty {
            isImporting = false
        } else {
            // Requests that arrived while a cancelled run was winding down.
            processIfPossible()
        }
    }

    /// Transcribes the library's copy and publishes the progress.
    private func transcribeAudio(at url: URL) async throws -> Transcription {
        if let replacement { return try await replacement(url) }
        progress = .loadingAudio
        defer { progress = .notRunning }
        return try await engine.transcribe(url) { [weak self] in self?.progress = $0 }
    }

    /// Removes an Inbox copy, or the copy of a dropped file with its folder, once it has been
    /// imported or left out. Records are never touched.
    private func cleanUp(_ request: Request) {
        if case .file(let url, removeSource: true) = request {
            try? FileManager.default.removeItem(at: DroppedAudio.folder(ofCopy: url) ?? url)
        }
    }

    /// Whether `url` is a copy the system made in this app's Documents/Inbox when another app
    /// handed us a file ("Open in Piano Transcriber"); such copies are ours to remove.
    static func isInboxCopy(_ url: URL) -> Bool {
        guard url.isFileURL,
              let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let inbox = documents.appending(path: "Inbox", directoryHint: .isDirectory).resolvingSymlinksInPath().standardizedFileURL
        let file = url.resolvingSymlinksInPath().standardizedFileURL
        return file.pathComponents.starts(with: inbox.pathComponents) && file.pathComponents.count > inbox.pathComponents.count
    }
}
