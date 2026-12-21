//
//  RecordingController.swift
//  PianoTranscriber
//

import Foundation
import Observation
import UIKit

/// Records a snippet from the microphone into the library's audio folder, saves it in the library
/// as soon as it is finished, and hands the saved record to the import queue for transcription.
///
/// idle → (requestingPermission →) recording → finishing → idle, with the record handed off.
/// A refused permission, a too-short recording, a recording that stopped early because of an
/// error, or a failure to start or save park in their own state until the message is dismissed.
/// Cancel discards the file. Anything that ends a recording other than Cancel (Stop, the length
/// limit, an interruption, losing the input, an encoder error, leaving the app) keeps what was
/// recorded: it is saved before it is transcribed, so a failed or cancelled transcription (or the
/// app being closed meanwhile) still leaves it in the library.
@MainActor
@Observable
final class RecordingController {
    enum State: Equatable {
        case idle
        case requestingPermission
        /// Microphone access was refused; the library explains and offers the Settings app.
        case permissionDenied
        case recording
        /// Stopped; checking and saving the file before handing it to the import queue.
        case finishing
        /// Shorter than `minimumDuration`; the file has been discarded.
        case tooShort
        /// The recorder stopped with an error; what was recorded is saved, not transcribed.
        case stoppedEarly
        /// Recording could not start, or the finished recording could not be saved.
        case failed(String)
    }

    /// Shorter recordings are rejected rather than transcribed.
    static let minimumDuration = TranscriptionLibrary.minimumRecordingDuration
    /// The transcriber's limit, less a second so a recording that stops a few milliseconds late
    /// still fits.
    static let maximumDuration = AudioLoader.maximumDuration - 1
    /// Cancelling a recording at least this long asks first.
    static let confirmDiscardAfter: TimeInterval = 5

    private(set) var state: State = .idle
    /// Seconds recorded, refreshed while recording.
    private(set) var elapsed: TimeInterval = 0
    /// Input level, 0...1, refreshed while recording.
    private(set) var level: Double = 0
    /// The last recording ran to `maximumDuration` and stopped by itself. It is kept and
    /// transcribed like any other; the transcribing screen says why it stopped. Cleared by the
    /// next recording or `acknowledgeLimit()`.
    private(set) var stoppedAtLimit = false

    /// The recording screen is up: recording, finishing, or showing why it ended without a result.
    var isShowingRecorder: Bool {
        switch state {
        case .recording, .finishing, .tooShort, .stoppedEarly, .failed: true
        case .idle, .requestingPermission, .permissionDenied: false
        }
    }

    /// Whether Cancel should ask before throwing the recording away.
    var cancelNeedsConfirmation: Bool {
        state == .recording && recorder.currentTime >= Self.confirmDiscardAfter
    }

    @ObservationIgnored private let recorder: any AudioRecording
    @ObservationIgnored private let library: TranscriptionLibrary
    @ObservationIgnored private let releasePlayback: @MainActor () -> Void
    @ObservationIgnored private let handOff: @MainActor (TranscriptionRecord) -> Void
    @ObservationIgnored private let setIdleTimerDisabled: @MainActor (Bool) -> Void
    @ObservationIgnored private let fileDuration: @MainActor (URL) async throws -> TimeInterval
    @ObservationIgnored private let now: @MainActor () -> Date

    @ObservationIgnored private var fileURL: URL?
    @ObservationIgnored private var startDate = Date.now
    @ObservationIgnored private var meterTask: Task<Void, Never>?
    /// Run once the recording in progress has been handed off (see `afterRecording`).
    @ObservationIgnored private var pendingActions: [@MainActor () -> Void] = []

    /// - Parameters:
    ///   - releasePlayback: Stops the player's audio and releases its engine and session.
    ///   - handOff: Takes over the saved, not yet transcribed record of a finished recording.
    ///   - fileDuration: Reads the finished file's length; throws if it cannot be read.
    init(
        recorder: any AudioRecording,
        library: TranscriptionLibrary,
        releasePlayback: @escaping @MainActor () -> Void,
        handOff: @escaping @MainActor (TranscriptionRecord) -> Void,
        setIdleTimerDisabled: @escaping @MainActor (Bool) -> Void = { UIApplication.shared.isIdleTimerDisabled = $0 },
        fileDuration: @escaping @MainActor (URL) async throws -> TimeInterval = { try await TranscriptionLibrary.duration(of: $0) },
        now: @escaping @MainActor () -> Date = { .now }
    ) {
        self.recorder = recorder
        self.library = library
        self.releasePlayback = releasePlayback
        self.handOff = handOff
        self.setIdleTimerDisabled = setIdleTimerDisabled
        self.fileDuration = fileDuration
        self.now = now
        recorder.onEvent = { [weak self] event in
            // The recorder has stopped by itself; keep what it wrote. Claimed right away, so a
            // Stop arriving now cannot finish the recording first and lose the reason.
            guard let self, let url = self.claimRecording() else { return }
            Task { await self.finish(url, after: event) }
        }
    }

    /// Asks for microphone access if needed, then starts recording.
    func start() async {
        guard state == .idle else { return }
        switch recorder.permission {
        case .granted:
            break
        case .denied:
            state = .permissionDenied
            return
        case .undetermined:
            state = .requestingPermission
            let granted = await recorder.requestPermission()
            guard state == .requestingPermission else { return }
            guard granted else {
                state = .permissionDenied
                return
            }
        }

        releasePlayback()
        let url = library.makeRecordingURL()
        do {
            try recorder.start(writingTo: url, maximumDuration: Self.maximumDuration)
        } catch {
            library.discardRecording(at: url)
            state = .failed(error.localizedDescription)
            return
        }
        fileURL = url
        startDate = now()
        elapsed = 0
        level = 0
        stoppedAtLimit = false
        state = .recording
        setIdleTimerDisabled(true)
        startMetering()
    }

    /// Stops and keeps the recording: saves and hands it off, or rejects it if it is too short.
    func stop() async {
        guard state == .recording else { return }
        recorder.stop()
        guard let url = claimRecording() else { return }
        await finish(url, after: nil)
    }

    /// Stops and deletes the recording.
    func discard() {
        guard state == .recording, let fileURL else { return }
        recorder.stop()
        endRecording()
        library.discardRecording(at: fileURL)
        self.fileURL = nil
        state = .idle
        runPendingActions()
    }

    /// The transcribing screen has gone: the note about the length limit is no longer wanted.
    func acknowledgeLimit() {
        stoppedAtLimit = false
    }

    /// Acknowledges a refused permission, a too-short recording, an early stop or a failure.
    func dismissMessage() {
        switch state {
        case .permissionDenied, .tooShort, .stoppedEarly, .failed:
            state = .idle
            runPendingActions()
        case .idle, .requestingPermission, .recording, .finishing:
            break
        }
    }

    /// Runs `action` once no recording is in progress: right away, or (stopping a recording in
    /// progress first, which keeps it) after the recording has been saved and handed off. If it
    /// ended (or was refused) with a message, after that is dismissed: the action may lead to an
    /// alert of its own on the same screen. Used for a file arriving from another app, so it is
    /// queued behind the recording rather than ahead of it. Actions run in the order they were added.
    func afterRecording(_ action: @escaping @MainActor () -> Void) {
        switch state {
        case .recording:
            pendingActions.append(action)
            Task { await stop() }
        case .requestingPermission, .permissionDenied, .finishing, .tooShort, .stoppedEarly, .failed:
            pendingActions.append(action)
        case .idle:
            action()
        }
    }

    /// "Recording 1 Dec, 20:15", in the user's date and time format.
    static func defaultTitle(for date: Date, locale: Locale = .autoupdatingCurrent, timeZone: TimeZone = .autoupdatingCurrent) -> String {
        TranscriptionLibrary.recordingTitle(for: date, locale: locale, timeZone: timeZone)
    }

    /// Maps the meter's dBFS to 0...1 over the top 50 dB.
    static func normalizedLevel(decibels: Float) -> Double {
        let floor: Float = -50
        guard decibels.isFinite else { return 0 }
        return Double(min(max((decibels - floor) / -floor, 0), 1))
    }

    /// Moves on from recording to finishing, and returns the file to finish. Stop and a recorder
    /// event can both arrive; the first one gets the file, the other nil.
    private func claimRecording() -> URL? {
        guard state == .recording, let url = fileURL else { return nil }
        state = .finishing
        endRecording()
        fileURL = nil
        return url
    }

    /// The recorder has stopped (by request, or by itself with `event`): check the file, save it
    /// in the library and hand the record off for transcription.
    ///
    /// A recording is discarded only when it is known to be too short. One whose length cannot
    /// be read is kept (the transcription will tell). One the recorder stopped with an error is
    /// saved but not transcribed, and the user is told it stopped early.
    private func finish(_ url: URL, after event: RecorderEvent?) async {
        let duration = try? await fileDuration(url)
        if let duration, duration < Self.minimumDuration {
            library.discardRecording(at: url)
            state = .tooShort
            return
        }

        let record: TranscriptionRecord
        do {
            record = try library.saveRecording(at: url, title: Self.defaultTitle(for: startDate), duration: duration, createdAt: startDate)
        } catch {
            state = .failed(String(localized: "\(error.localizedDescription) The recording is kept, and the app will try to add it again the next time it starts."))
            return
        }

        if event == .failed {
            state = .stoppedEarly
            return
        }
        // Same turn as the hand-off, so the transcribing screen follows without a gap.
        stoppedAtLimit = event == .reachedLimit
        state = .idle
        handOff(record)
        runPendingActions()
    }

    private func runPendingActions() {
        let actions = pendingActions
        pendingActions.removeAll()
        actions.forEach { $0() }
    }

    private func endRecording() {
        meterTask?.cancel()
        meterTask = nil
        level = 0
        setIdleTimerDisabled(false)
    }

    private func startMetering() {
        meterTask?.cancel()
        meterTask = Task { [weak self] in
            while !Task.isCancelled {
                self?.updateMeter()
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
    }

    private func updateMeter() {
        guard state == .recording else { return }
        elapsed = recorder.currentTime
        level = Self.normalizedLevel(decibels: recorder.averagePower())
    }
}
