//
//  AudioRecorder.swift
//  PianoTranscriber
//

import AVFoundation
import Foundation
import os
import UIKit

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
    /// Average input power of the most recent audio, in dBFS (−160 = silence, 0 = full scale); of
    /// the louder channel when recording stereo.
    func averagePower() -> Float

    /// Called on the main actor when recording ended by itself. The recorder has already stopped.
    var onEvent: (@MainActor (RecorderEvent) -> Void)? { get set }
}

/// The file a recording is written as: stereo only when the session really delivers two channels
/// from the built-in microphones (see `SystemAudioRecorder.format(for:)`), otherwise mono.
enum RecordingFormat: Equatable, Sendable {
    case mono
    case stereo

    var channelCount: Int {
        switch self {
        case .mono: 1
        case .stereo: 2
        }
    }

    /// AAC in an `.m4a`. 48 kHz is the native rate of iPhone and iPad microphones, so nothing is
    /// resampled before encoding. 128 kbit/s per channel either way, so stereo does not lower the
    /// quality of each channel (the model now hears left and right separately).
    var settings: [String: Any] {
        [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 48_000.0,
            AVNumberOfChannelsKey: channelCount,
            AVEncoderBitRateKey: 128_000 * channelCount,
            AVEncoderAudioQualityKey: AVAudioQuality.max.rawValue,
        ]
    }
}

/// What the audio session reports about its input once configured: what the stereo-or-mono
/// decision is made from, and what the start of a recording logs.
struct RecordingInput: Equatable {
    var port: AVAudioSession.Port?
    var portName: String?
    var dataSource: String?
    var polarPattern: AVAudioSession.PolarPattern?
    var orientation: AVAudioSession.StereoOrientation
    var channels: Int
    var sampleRate: Double
    var mode: AVAudioSession.Mode
}

/// The part of a data source that matters for choosing one to record stereo from.
struct DataSourceOption: Equatable {
    var orientation: AVAudioSession.Orientation?
    var polarPatterns: [AVAudioSession.PolarPattern]
}

/// `AudioRecording` with `AVAudioRecorder`: AAC in an `.m4a` file, stereo from the built-in
/// microphones where the device offers it, mono otherwise.
///
/// Audio session: `.record` category while recording, because nothing plays meanwhile (and other
/// apps' audio is silenced, so it does not end up in the recording). The mode is `.measurement`,
/// which minimises the system's signal processing on the input (its dynamics processing, i.e. gain
/// control, would pump the level of a piano; the model normalises the level itself). Apple
/// documents that in `.measurement` mode "the session uses the primary microphone" on devices with
/// several, while stereo is made from all of them, so stereo is first asked for in `.measurement`
/// and, only if the session does not deliver it there, in `.default` (the mode Apple's stereo
/// sample uses; not a voice-processing mode like the chat modes, but without `.measurement`'s
/// reduced input dynamics processing). If neither delivers two channels the session goes back to
/// `.measurement` and records mono, as before stereo was added.
///
/// Stereo also needs an input orientation, so left and right come from the right directions. It
/// is taken from the interface orientation when recording starts and kept for the whole
/// recording, as Apple recommends ("don't change the orientation during recording"): if the
/// device is turned mid-recording, left and right stay fixed to the device as it was held at the
/// start, rather than the stereo image jumping partway through the file.
///
/// Stopping switches back to the `.playback` category the player uses and deactivates the session.
@MainActor
final class SystemAudioRecorder: NSObject, AudioRecording {
    /// Modes stereo is asked for in, in order of preference (least processing first).
    static let stereoModes: [AVAudioSession.Mode] = [.measurement, .default]

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "Recording")

    var onEvent: (@MainActor (RecorderEvent) -> Void)?

    private let session = AVAudioSession.sharedInstance()
    private var recorder: AVAudioRecorder?
    /// Channels of the file being written, for the meter.
    private var channelCount = 1
    private var observers: [NSObjectProtocol] = []

    /// How the app's interface is oriented, which is how the device is being held (the app has
    /// one scene).
    private static func interfaceOrientation() -> UIInterfaceOrientation {
        UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first?.effectiveGeometry.interfaceOrientation ?? .unknown
    }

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
        // Read before the session is touched: how the device is held when recording starts.
        let orientation = Self.stereoOrientation(for: Self.interfaceOrientation())
        do {
            try session.setCategory(.record, mode: .measurement)
            try session.setActive(true)
        } catch {
            restorePlaybackSession()
            throw RecorderError.sessionUnavailable(error)
        }

        let (format, input, requested) = configureInput(orientation: orientation)
        let recorder: AVAudioRecorder
        do {
            recorder = try AVAudioRecorder(url: url, settings: format.settings)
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
        channelCount = format.channelCount
        observeSession()
        // One line per recording, so a device log shows whether stereo was real.
        Self.logger.notice("Recording started: requested \(requested, privacy: .public); recording \(format == .stereo ? "stereo" : "mono", privacy: .public) from \(Self.describe(input), privacy: .public)")
    }

    // MARK: - Stereo or mono

    /// Records stereo only when the session delivers it: the input is the built-in microphone, its
    /// selected data source has the stereo polar pattern, and there are at least two input
    /// channels. Anything else is mono, so an external or Bluetooth microphone, a device without
    /// a stereo data source, or a session that still delivers one channel records as before
    /// (rather than a file with the one channel copied to both sides).
    nonisolated static func format(for input: RecordingInput) -> RecordingFormat {
        input.port == .builtInMic && input.polarPattern == .stereo && input.channels >= 2 ? .stereo : .mono
    }

    /// The data source to record stereo from: one that supports the stereo polar pattern, the
    /// back one if possible (the screen usually faces the player, so the back faces the piano),
    /// then the front one, then any. Nil if none supports stereo.
    nonisolated static func stereoDataSourceIndex(in sources: [DataSourceOption]) -> Int? {
        let stereo = sources.indices.filter { sources[$0].polarPatterns.contains(.stereo) }
        return stereo.first { sources[$0].orientation == .back }
            ?? stereo.first { sources[$0].orientation == .front }
            ?? stereo.first
    }

    /// The stereo input orientation for an interface orientation. Both name the side the
    /// connector (home button) is on, so they correspond case by case; unknown is taken as
    /// portrait, the way the app opens on iPhone.
    nonisolated static func stereoOrientation(for orientation: UIInterfaceOrientation) -> AVAudioSession.StereoOrientation {
        switch orientation {
        case .portraitUpsideDown: .portraitUpsideDown
        case .landscapeLeft: .landscapeLeft
        case .landscapeRight: .landscapeRight
        default: .portrait
        }
    }

    /// Asks for stereo from the built-in microphones (in each of `stereoModes` until the session
    /// delivers it) and reports what the session then delivers. The input itself is left as the
    /// system routed it, so a connected external microphone is still used (in mono), and a
    /// microphone plugged in mid-recording takes over as before.
    private func configureInput(orientation: AVAudioSession.StereoOrientation) -> (format: RecordingFormat, input: RecordingInput, requested: String) {
        guard session.currentRoute.inputs.first?.portType == .builtInMic else {
            let input = currentInput()
            return (Self.format(for: input), input, "mono (the input is not the built-in microphone)")
        }
        var attempts: [String] = []
        for mode in Self.stereoModes {
            do {
                if session.mode != mode {
                    try session.setMode(mode)
                }
                // Listed again in each mode: a mode can change which data sources are offered.
                let sources = session.inputDataSources ?? []
                guard let index = Self.stereoDataSourceIndex(in: sources.map { DataSourceOption(orientation: $0.orientation, polarPatterns: $0.supportedPolarPatterns ?? []) }) else {
                    attempts.append("\(mode.rawValue): no stereo data source")
                    continue
                }
                // Apple's order: polar pattern on the data source, then select it, then orient it.
                let source = sources[index]
                try source.setPreferredPolarPattern(.stereo)
                try session.setInputDataSource(source)
                try session.setPreferredInputOrientation(orientation)
                let input = currentInput()
                if Self.format(for: input) == .stereo {
                    attempts.append("\(mode.rawValue): \(source.dataSourceName) \(Self.name(of: orientation))")
                    return (.stereo, input, "stereo (\(attempts.joined(separator: "; ")))")
                }
                attempts.append("\(mode.rawValue): \(source.dataSourceName) gave \(input.channels) channel(s), pattern \(input.polarPattern?.rawValue ?? "none")")
            } catch {
                attempts.append("\(mode.rawValue): \(error.localizedDescription)")
            }
        }

        // No stereo: undo the preferences and go back to `.measurement`, so mono is recorded the
        // way it was before.
        for source in session.inputDataSources ?? [] where source.preferredPolarPattern != nil {
            try? source.setPreferredPolarPattern(nil)
        }
        try? session.setInputDataSource(nil)
        if session.mode != .measurement {
            try? session.setMode(.measurement)
        }
        let input = currentInput()
        return (Self.format(for: input), input, "stereo, not delivered (\(attempts.joined(separator: "; ")))")
    }

    private func currentInput() -> RecordingInput {
        let port = session.currentRoute.inputs.first
        let source = port?.selectedDataSource
        return RecordingInput(
            port: port?.portType,
            portName: port?.portName,
            dataSource: source?.dataSourceName,
            polarPattern: source?.selectedPolarPattern,
            orientation: session.inputOrientation,
            channels: session.inputNumberOfChannels,
            sampleRate: session.sampleRate,
            mode: session.mode
        )
    }

    nonisolated static func describe(_ input: RecordingInput) -> String {
        "port \(input.port?.rawValue ?? "none") (\(input.portName ?? "?")), data source \(input.dataSource ?? "none"), "
            + "polar pattern \(input.polarPattern?.rawValue ?? "none"), orientation \(name(of: input.orientation)), "
            + "\(input.channels) input channel(s), \(Int(input.sampleRate)) Hz, mode \(input.mode.rawValue)"
    }

    nonisolated static func name(of orientation: AVAudioSession.StereoOrientation) -> String {
        switch orientation {
        case .none: "none"
        case .portrait: "portrait"
        case .portraitUpsideDown: "portraitUpsideDown"
        case .landscapeLeft: "landscapeLeft"
        case .landscapeRight: "landscapeRight"
        @unknown default: "\(orientation.rawValue)"
        }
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
        // The louder channel, so a piano heard mostly on one side still moves the meter.
        return (0..<channelCount).map { recorder.averagePower(forChannel: $0) }.max() ?? -160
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
        recorderEnded(ObjectIdentifier(recorder), with: flag ? .reachedLimit : .failed)
    }

    nonisolated func audioRecorderEncodeErrorDidOccur(_ recorder: AVAudioRecorder, error: Error?) {
        recorderEnded(ObjectIdentifier(recorder), with: .failed)
    }

    /// Handled at once when called on the main thread, so a Stop cannot come in between and hide
    /// why the recorder ended. (Called on another thread, it still could: the recording is then
    /// saved and transcribed as if stopped by the user.)
    private nonisolated func recorderEnded(_ recorderID: ObjectIdentifier, with event: RecorderEvent) {
        let end: @MainActor @Sendable () -> Void = { [weak self] in
            guard let self, let current = self.recorder, ObjectIdentifier(current) == recorderID else { return }
            self.end(with: event)
        }
        if Thread.isMainThread {
            MainActor.assumeIsolated(end)
        } else {
            Task { @MainActor in end() }
        }
    }
}
