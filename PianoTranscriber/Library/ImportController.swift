//
//  ImportController.swift
//  PianoTranscriber
//

import Foundation
import Observation

/// Runs imports one at a time (file picker, "Open in…" from other apps) and publishes the state
/// the transcribing screen and navigation follow.
///
/// A future "Record" action feeds its finished recording into the same queue.
@MainActor
@Observable
final class ImportController {
    let transcriber = TranscriptionController()

    /// An import is queued or running.
    private(set) var isImporting = false
    /// The record saved by the most recent successful import; the library navigates to it.
    private(set) var importedRecord: TranscriptionRecord?
    /// The first failure of the current run, shown to the user (set to nil to dismiss).
    var failureMessage: String?

    /// Whether the transcribing screen should be shown: while importing, and until a failure
    /// has been acknowledged (the failure alert is presented from that screen).
    var isShowingProgress: Bool { isImporting || failureMessage != nil }

    @ObservationIgnored private let library: TranscriptionLibrary
    @ObservationIgnored private var queue: [Request] = []
    @ObservationIgnored private var task: Task<Void, Never>?

    private struct Request {
        let url: URL
        /// Remove `url` afterwards (a copy the system placed in Documents/Inbox for us).
        let removeSourceAfterImport: Bool
    }

    init(library: TranscriptionLibrary) {
        self.library = library
    }

    func importFile(at url: URL, removeSourceAfterImport: Bool = false) {
        queue.append(Request(url: url, removeSourceAfterImport: removeSourceAfterImport))
        isImporting = true
        if task == nil {
            startProcessing()
        }
    }

    /// Cancels the running import and drops the queued ones. The progress screen goes away
    /// immediately; the abandoned run cleans up after itself in the background.
    func cancel() {
        let dropped = queue
        queue.removeAll()
        dropped.forEach(Self.cleanUp)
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
            defer { Self.cleanUp(request) }
            do {
                importedRecord = try await library.importAudio(from: request.url) { [transcriber] audioURL in
                    try await transcriber.transcribe(audioURL)
                }
            } catch is CancellationError {
                // Cancelled by the user; the library has already cleaned up.
            } catch {
                // An error caused by the cancellation itself (e.g. an interrupted copy) is not a failure.
                if failureMessage == nil, !Task.isCancelled {
                    failureMessage = error.localizedDescription
                }
            }
        }
        task = nil
        if queue.isEmpty {
            isImporting = false
        } else {
            // Requests that arrived while a cancelled run was winding down.
            startProcessing()
        }
    }

    private static func cleanUp(_ request: Request) {
        if request.removeSourceAfterImport {
            try? FileManager.default.removeItem(at: request.url)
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
