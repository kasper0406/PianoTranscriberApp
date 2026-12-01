//
//  AudioRecorder.swift
//  PianoTranscriber
//

import AVFoundation
import Foundation

enum MicrophonePermission: Equatable, Sendable {
    case undetermined
    case granted
    case denied
}

/// Something that ended a recording other than the user's Stop. In every case the audio
/// recorded so far is kept.
enum RecorderEvent: Equatable, Sendable {
    /// `start`'s maximum duration was reached.
    case reachedLimit
    /// Another app or the system took the audio session (e.g. a phone call).
    case interrupted
    /// The input device went away (e.g. a headset microphone was unplugged).
    case inputLost
    /// The encoder stopped with an error; the file holds what was written before it.
    case failed
}

enum RecorderError: LocalizedError {
    case sessionUnavailable(Error)
    case recorderUnavailable(Error)
    case couldNotStart

    var errorDescription: String? {
        switch self {
        case .sessionUnavailable(let error):
            String(localized: "The microphone could not be set up: \(error.localizedDescription)")
        case .recorderUnavailable(let error):
            String(localized: "The recording could not be started: \(error.localizedDescription)")
        case .couldNotStart:
            String(localized: "The recording could not be started. Another app may be using the microphone.")
        }
    }
}

/// Microphone capture to a file: the seam between `RecordingController` and AVFoundation, so the
/// controller can be tested with a fake.
@MainActor
protocol AudioRecording: AnyObject {
    var permission: MicrophonePermission { get }
    /// Shows the system prompt if needed; true when access was granted.
    func requestPermission() async -> Bool

    /// Configures the audio session for recording and starts writing to `url`, stopping by
    /// itself after `maximumDuration` seconds (reported through `onEvent`).
    func start(writingTo url: URL, maximumDuration: TimeInterval) throws
    /// Stops recording and restores the playback configuration of the audio session. The file
    /// is complete when this returns. Does nothing if not recording.
    func stop()

    /// Seconds recorded so far (0 when not recording).
    var currentTime: TimeInterval { get }
    /// Average input power of the most recent audio, in dBFS (−160 = silence, 0 = full scale).
    func averagePower() -> Float

    /// Called on the main actor when recording ended by itself. The recorder has already stopped.
    var onEvent: (@MainActor (RecorderEvent) -> Void)? { get set }
}

/// `AudioRecording` with `AVAudioRecorder`: mono AAC in an `.m4a` file.
///
/// Audio session: `.record` category in `.measurement` mode while recording. `.record` because
/// nothing plays meanwhile (and other apps' audio is silenced, so it does not end up in the
/// recording); `.measurement` because it turns off the system's voice processing (automatic gain
/// control, noise suppression, speech equalisation), which would pump the level of a piano and
/// treat sustained notes as noise to be removed. The model normalises the level itself. Stopping
/// switches back to the `.playback` category the player uses and deactivates the session.
@MainActor
final class SystemAudioRecorder: NSObject, AudioRecording {
    /// 48 kHz is the native rate of iPhone microphones, so nothing is resampled before encoding.
    static let settings: [String: Any] = [
        AVFormatIDKey: kAudioFormatMPEG4AAC,
        AVSampleRateKey: 48_000.0,
        AVNumberOfChannelsKey: 1,
        AVEncoderBitRateKey: 128_000,
        AVEncoderAudioQualityKey: AVAudioQuality.max.rawValue,
    ]

    var onEvent: (@MainActor (RecorderEvent) -> Void)?

    private let session = AVAudioSession.sharedInstance()
    private var recorder: AVAudioRecorder?
    private var observers: [NSObjectProtocol] = []

    var permission: MicrophonePermission {
        switch AVAudioApplication.shared.recordPermission {
        case .granted: .granted
        case .denied: .denied
        default: .undetermined
        }
    }

    func requestPermission() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }

    func start(writingTo url: URL, maximumDuration: TimeInterval) throws {
        stop()
        do {
            try session.setCategory(.record, mode: .measurement)
            try session.setActive(true)
        } catch {
            restorePlaybackSession()
            throw RecorderError.sessionUnavailable(error)
        }

        let recorder: AVAudioRecorder
        do {
            recorder = try AVAudioRecorder(url: url, settings: Self.settings)
        } catch {
            restorePlaybackSession()
            throw RecorderError.recorderUnavailable(error)
        }
        recorder.isMeteringEnabled = true
        recorder.delegate = self
        guard recorder.record(forDuration: maximumDuration) else {
            recorder.delegate = nil
            recorder.stop()
            restorePlaybackSession()
            throw RecorderError.couldNotStart
        }
        self.recorder = recorder
        observeSession()
    }

    func stop() {
        guard let recorder else { return }
        // Our own stop must not be reported as an event.
        recorder.delegate = nil
        recorder.stop()
        self.recorder = nil
        removeObservers()
        restorePlaybackSession()
    }

    var currentTime: TimeInterval {
        recorder?.currentTime ?? 0
    }

    func averagePower() -> Float {
        guard let recorder else { return -160 }
        recorder.updateMeters()
        return recorder.averagePower(forChannel: 0)
    }

    /// Back to what `AudioManager` uses, inactive so other apps' audio can resume. The player
    /// activates it again when it needs it.
    private func restorePlaybackSession() {
        try? session.setCategory(.playback, mode: .default)
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// Stops (keeping the file) and reports why.
    private func end(with event: RecorderEvent) {
        guard recorder != nil else { return }
        stop()
        onEvent?(event)
    }

    private func observeSession() {
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVAudioSession.interruptionNotification, object: session, queue: .main) { [weak self] notification in
            let typeValue = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            MainActor.assumeIsolated {
                if typeValue == AVAudioSession.InterruptionType.began.rawValue {
                    self?.end(with: .interrupted)
                }
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.routeChangeNotification, object: session, queue: .main) { [weak self] notification in
            let reasonValue = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            let previousRoute = notification.userInfo?[AVAudioSessionRouteChangePreviousRouteKey] as? AVAudioSessionRouteDescription
            let previousInputs = previousRoute?.inputs.map(\.uid) ?? []
            MainActor.assumeIsolated {
                guard let self else { return }
                let currentInputs = self.session.currentRoute.inputs.map(\.uid)
                if Self.inputWasLost(reasonValue: reasonValue, previousInputs: previousInputs, currentInputs: currentInputs) {
                    self.end(with: .inputLost)
                }
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification, object: session, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.end(with: .failed)
            }
        })
    }

    /// Whether a route change took away the microphone being recorded from: a device became
    /// unavailable and one of the previous route's inputs (by port UID) is gone from the current
    /// route. Unplugging output-only headphones also reports `oldDeviceUnavailable`, but leaves
    /// the input in place, so the recording goes on.
    nonisolated static func inputWasLost(reasonValue: UInt?, previousInputs: [String], currentInputs: [String]) -> Bool {
        guard reasonValue == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue else { return false }
        return !Set(previousInputs).isSubset(of: currentInputs)
    }

    private func removeObservers() {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        observers.removeAll()
    }
}

extension SystemAudioRecorder: AVAudioRecorderDelegate {
    nonisolated func audioRecorderDidFinishRecording(_ recorder: AVAudioRecorder, successfully flag: Bool) {
        // Only reached when the recorder stopped by itself: at the duration limit, or (flag false)
        // because encoding failed.
        let recorderID = ObjectIdentifier(recorder)
        Task { @MainActor [weak self] in
            guard let self, let current = self.recorder, ObjectIdentifier(current) == recorderID else { return }
            self.end(with: flag ? .reachedLimit : .failed)
        }
    }

    nonisolated func audioRecorderEncodeErrorDidOccur(_ recorder: AVAudioRecorder, error: Error?) {
        let recorderID = ObjectIdentifier(recorder)
        Task { @MainActor [weak self] in
            guard let self, let current = self.recorder, ObjectIdentifier(current) == recorderID else { return }
            self.end(with: .failed)
        }
    }
}
