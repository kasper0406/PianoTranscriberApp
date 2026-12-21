//
//  RecordingTests.swift
//  PianoTranscriberTests
//

import AVFoundation
import SwiftData
import UIKit
import XCTest
@testable import PianoTranscriber

/// Stands in for the microphone: writes a placeholder file on start and lets tests end the
/// recording the way the system would.
@MainActor
private final class FakeRecorder: AudioRecording {
    var permission: MicrophonePermission = .granted
    var grantsPermission = true
    var onRequest: (@MainActor () -> Void)?
    var startError: Error?
    var onEvent: (@MainActor (RecorderEvent) -> Void)?
    var currentTime: TimeInterval = 0
    var power: Float = -160

    private(set) var requestCount = 0
    private(set) var startedURL: URL?
    private(set) var startedMaximumDuration: TimeInterval?
    private(set) var isRecording = false
    var log: @MainActor (String) -> Void = { _ in }

    func requestPermission() async -> Bool {
        requestCount += 1
        onRequest?()
        await Task.yield()
        return grantsPermission
    }

    func start(writingTo url: URL, maximumDuration: TimeInterval) throws {
        log("start")
        if let startError {
            // Like AVAudioRecorder, a failed start may leave an empty file behind.
            FileManager.default.createFile(atPath: url.path, contents: Data())
            throw startError
        }
        try Data([0, 1, 2, 3]).write(to: url)
        startedURL = url
        startedMaximumDuration = maximumDuration
        isRecording = true
    }

    func stop() {
        guard isRecording else { return }
        log("stop")
        isRecording = false
    }

    func averagePower() -> Float { power }

    /// The recorder stopping by itself (limit, interruption, lost input).
    func end(with event: RecorderEvent) {
        isRecording = false
        onEvent?(event)
    }
}

@MainActor
final class RecordingControllerTests: XCTestCase {
    private var tempDir: URL!
    private var audioDir: URL!
    private var container: ModelContainer!
    private var library: TranscriptionLibrary!
    private var recorder: FakeRecorder!
    private var controller: RecordingController!

    private var events: [String] = []
    private var handOffs: [TranscriptionRecord] = []
    private var idleTimerDisabled = false
    /// What `fileDuration` reports for the finished file; nil means it cannot be read.
    private var recordedDuration: TimeInterval? = 12
    private let startDate = Date(timeIntervalSince1970: 1_796_156_100) // 1 Dec 2026, 20:15 UTC

    private struct Unreadable: Error {}

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("RecordingControllerTests-\(UUID().uuidString)", isDirectory: true)
        audioDir = tempDir.appendingPathComponent("Audio", isDirectory: true)
        container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        library = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: audioDir)
        recorder = FakeRecorder()
        recorder.log = { [unowned self] in events.append($0) }
        controller = makeController()
    }

    override func tearDown() async throws {
        controller = nil
        recorder = nil
        library = nil
        container = nil
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    private func makeController(fileDuration: (@MainActor (URL) async throws -> TimeInterval)? = nil) -> RecordingController {
        RecordingController(
            recorder: recorder,
            library: library,
            releasePlayback: { [unowned self] in events.append("releasePlayback") },
            handOff: { [unowned self] record in
                events.append("handOff")
                handOffs.append(record)
            },
            setIdleTimerDisabled: { [unowned self] in idleTimerDisabled = $0 },
            fileDuration: fileDuration ?? { [unowned self] _ in
                guard let recordedDuration else { throw Unreadable() }
                return recordedDuration
            },
            now: { [startDate] in startDate }
        )
    }

    private func audioDirectoryContents() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: audioDir.path).sorted()
    }

    /// Records as seen by a fresh context, i.e. what was actually saved.
    private func savedRecords() throws -> [TranscriptionRecord] {
        try ModelContext(container).fetch(FetchDescriptor<TranscriptionRecord>())
    }

    private func waitUntil(_ condition: () -> Bool, file: StaticString = #filePath, line: UInt = #line) async {
        for _ in 0..<200 where !condition() {
            await Task.yield()
        }
        XCTAssertTrue(condition(), "Timed out", file: file, line: line)
    }

    // MARK: - Recording and stopping

    func testRecordingStartsAfterReleasingPlaybackAndStopSavesAndHandsOffTheRecord() async throws {
        await controller.start()

        XCTAssertEqual(controller.state, .recording)
        XCTAssertTrue(controller.isShowingRecorder)
        XCTAssertEqual(events, ["releasePlayback", "start"], "Playback is released before the session is taken")
        XCTAssertTrue(idleTimerDisabled)
        XCTAssertEqual(recorder.startedMaximumDuration, AudioLoader.maximumDuration - 1)
        let url = try XCTUnwrap(recorder.startedURL)
        XCTAssertEqual(url.deletingLastPathComponent().standardizedFileURL, audioDir.standardizedFileURL)
        XCTAssertTrue(url.lastPathComponent.hasPrefix("."), "A partial recording has a hidden name")
        XCTAssertEqual(url.pathExtension, "m4a")

        await controller.stop()

        XCTAssertEqual(events, ["releasePlayback", "start", "stop", "handOff"])
        XCTAssertEqual(controller.state, .idle)
        XCTAssertFalse(controller.isShowingRecorder)
        XCTAssertFalse(idleTimerDisabled, "The idle timer is restored")
        let record = try XCTUnwrap(handOffs.first)
        XCTAssertEqual(handOffs.count, 1)
        XCTAssertEqual(record.title, RecordingController.defaultTitle(for: startDate))
        XCTAssertEqual(record.source, .recorded)
        XCTAssertEqual(record.createdAt, startDate)
        XCTAssertEqual(record.duration, 12)
        XCTAssertFalse(record.isTranscribed)
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path), "Adopted under the record's name")
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    func testTheRecordingIsSavedBeforeItIsHandedOffForTranscription() async throws {
        var savedAtHandOff: [(id: UUID, isTranscribed: Bool, file: String)] = []
        controller = RecordingController(
            recorder: recorder,
            library: library,
            releasePlayback: {},
            handOff: { [unowned self] record in
                savedAtHandOff = ((try? savedRecords()) ?? []).map { ($0.id, $0.isTranscribed, $0.audioFilename) }
                handOffs.append(record)
            },
            setIdleTimerDisabled: { _ in },
            fileDuration: { _ in 30 },
            now: { [startDate] in startDate }
        )
        await controller.start()
        await controller.stop()

        let record = try XCTUnwrap(handOffs.first)
        XCTAssertEqual(savedAtHandOff.map(\.id), [record.id], "Already in the store when transcription starts")
        XCTAssertEqual(savedAtHandOff.first?.isTranscribed, false)
        XCTAssertTrue(FileManager.default.fileExists(atPath: audioDir.appendingPathComponent(try XCTUnwrap(savedAtHandOff.first?.file)).path))
    }

    func testFinishingWhileTheFileIsChecked() async throws {
        let pending = Box<CheckedContinuation<TimeInterval, Never>?>(nil)
        controller = makeController(fileDuration: { _ in
            await withCheckedContinuation { pending.value = $0 }
        })
        await controller.start()
        let stopping = Task { await controller.stop() }
        await waitUntil { pending.value != nil }

        XCTAssertEqual(controller.state, .finishing)
        XCTAssertTrue(controller.isShowingRecorder)
        XCTAssertFalse(idleTimerDisabled)
        XCTAssertTrue(handOffs.isEmpty)

        pending.value?.resume(returning: 30)
        await stopping.value
        XCTAssertEqual(controller.state, .idle)
        XCTAssertEqual(handOffs.count, 1)
    }

    func testMeterFollowsTheRecorder() async throws {
        await controller.start()
        recorder.currentTime = 7.5
        recorder.power = -25
        await waitUntil { controller.elapsed == 7.5 }
        XCTAssertEqual(controller.level, 0.5, accuracy: 0.001)
        await controller.stop()
        XCTAssertEqual(controller.level, 0)
    }

    // MARK: - Permission

    func testUndeterminedPermissionIsRequestedThenRecords() async throws {
        recorder.permission = .undetermined
        var stateDuringRequest: RecordingController.State?
        recorder.onRequest = { [unowned self] in stateDuringRequest = controller.state }

        await controller.start()

        XCTAssertEqual(recorder.requestCount, 1)
        XCTAssertEqual(stateDuringRequest, .requestingPermission)
        XCTAssertEqual(controller.state, .recording)
    }

    func testRefusedPermissionRecordsNothing() async throws {
        recorder.permission = .undetermined
        recorder.grantsPermission = false

        await controller.start()

        XCTAssertEqual(controller.state, .permissionDenied)
        XCTAssertFalse(controller.isShowingRecorder, "The library explains; no recording screen")
        XCTAssertNil(recorder.startedURL)
        XCTAssertEqual(events, [])
        XCTAssertEqual(try audioDirectoryContents(), [])

        controller.dismissMessage()
        XCTAssertEqual(controller.state, .idle)
    }

    func testPreviouslyDeniedPermissionIsNotRequestedAgain() async throws {
        recorder.permission = .denied
        await controller.start()
        XCTAssertEqual(recorder.requestCount, 0)
        XCTAssertEqual(controller.state, .permissionDenied)
    }

    // MARK: - Cancel and rejection

    func testCancelDiscardsTheFile() async throws {
        await controller.start()
        recorder.currentTime = 2
        XCTAssertFalse(controller.cancelNeedsConfirmation, "A few seconds are discarded without asking")
        recorder.currentTime = 40
        XCTAssertTrue(controller.cancelNeedsConfirmation)

        controller.discard()

        XCTAssertEqual(controller.state, .idle)
        XCTAssertEqual(events.last, "stop")
        XCTAssertFalse(idleTimerDisabled)
        XCTAssertTrue(handOffs.isEmpty)
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    func testTooShortRecordingIsRejectedAndRemoved() async throws {
        recordedDuration = 0.4
        await controller.start()
        await controller.stop()

        XCTAssertEqual(controller.state, .tooShort)
        XCTAssertTrue(controller.isShowingRecorder, "The recording screen explains")
        XCTAssertTrue(handOffs.isEmpty)
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try savedRecords().count, 0)

        controller.dismissMessage()
        XCTAssertEqual(controller.state, .idle)
    }

    func testRecordingWhoseDurationCannotBeReadIsKeptNotRejected() async throws {
        recordedDuration = nil
        await controller.start()
        await controller.stop()

        XCTAssertEqual(controller.state, .idle, "Unknown is not too short")
        let record = try XCTUnwrap(handOffs.first)
        XCTAssertEqual(record.duration, 0, "Unknown until a transcription reads it")
        XCTAssertFalse(record.isTranscribed)
        XCTAssertEqual(try savedRecords().map(\.id), [record.id])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    func testFailureToStartLeavesNothing() async throws {
        recorder.startError = RecorderError.couldNotStart
        await controller.start()

        guard case .failed(let message) = controller.state else {
            return XCTFail("Expected a failure, got \(controller.state)")
        }
        XCTAssertFalse(message.isEmpty)
        XCTAssertFalse(idleTimerDisabled)
        XCTAssertEqual(try audioDirectoryContents(), [])
        controller.dismissMessage()
        XCTAssertEqual(controller.state, .idle)
    }

    // MARK: - Ending by itself

    func testReachingTheLimitStopsAndKeepsTheRecording() async throws {
        await controller.start()
        recorder.end(with: .reachedLimit)
        await waitUntil { handOffs.count == 1 }

        XCTAssertEqual(controller.state, .idle)
        let record = try XCTUnwrap(handOffs.first)
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
        XCTAssertFalse(idleTimerDisabled)
        // Transcribed like any other, with a note on the transcribing screen saying why it stopped.
        XCTAssertTrue(controller.stoppedAtLimit)
        controller.acknowledgeLimit()
        XCTAssertFalse(controller.stoppedAtLimit, "Gone with the transcribing screen")
    }

    func testTheLimitIsTwentyMinutesLessASecond() async throws {
        XCTAssertEqual(AudioLoader.maximumDuration, 20 * 60)
        XCTAssertEqual(RecordingController.maximumDuration, 20 * 60 - 1)
        await controller.start()
        XCTAssertEqual(recorder.startedMaximumDuration, 20 * 60 - 1)
    }

    func testOnlyTheLimitLeavesTheLimitNote() async throws {
        await controller.start()
        recorder.end(with: .reachedLimit)
        await waitUntil { handOffs.count == 1 }
        XCTAssertTrue(controller.stoppedAtLimit)
        // The next recording starts without it, and Stop does not set it.
        await controller.start()
        XCTAssertFalse(controller.stoppedAtLimit)
        await controller.stop()
        XCTAssertEqual(handOffs.count, 2)
        XCTAssertFalse(controller.stoppedAtLimit)
    }

    func testInterruptionAndLostInputStopAndKeepTheRecording() async throws {
        for event in [RecorderEvent.interrupted, .inputLost] {
            handOffs = []
            await controller.start()
            recorder.end(with: event)
            await waitUntil { handOffs.count == 1 }
            XCTAssertEqual(controller.state, .idle, "\(event)")
            XCTAssertFalse(controller.stoppedAtLimit, "\(event)")
            XCTAssertTrue(FileManager.default.fileExists(atPath: library.audioURL(for: try XCTUnwrap(handOffs.first)).path))
        }
        XCTAssertEqual(try savedRecords().count, 2)
    }

    func testEncoderFailureSaysTheRecordingStoppedEarlyAndKeepsIt() async throws {
        await controller.start()
        recorder.end(with: .failed)
        await waitUntil { controller.state == .stoppedEarly }

        XCTAssertTrue(controller.isShowingRecorder, "The recording screen tells the user")
        XCTAssertFalse(idleTimerDisabled)
        XCTAssertTrue(handOffs.isEmpty, "Not transcribed silently")
        let saved = try XCTUnwrap(try savedRecords().first)
        XCTAssertFalse(saved.isTranscribed)
        XCTAssertEqual(saved.source, .recorded)
        XCTAssertEqual(try audioDirectoryContents(), [saved.audioFilename])

        controller.dismissMessage()
        XCTAssertEqual(controller.state, .idle)
        XCTAssertEqual(try savedRecords().count, 1, "Still in the library")
    }

    func testStopRacingARecorderEventHandsOffOnce() async throws {
        await controller.start()
        recorder.end(with: .interrupted)
        await controller.stop()
        await waitUntil { controller.state == .idle }
        XCTAssertEqual(handOffs.count, 1)
        XCTAssertEqual(try savedRecords().count, 1)
    }

    /// Stop pressed just after the recorder ended by itself: the recorder's reason counts.
    func testStopRightAfterAFailureOrTheLimitKeepsTheReason() async throws {
        await controller.start()
        recorder.end(with: .failed)
        await controller.stop()
        await waitUntil { controller.state != .finishing }
        XCTAssertEqual(controller.state, .stoppedEarly)
        XCTAssertTrue(handOffs.isEmpty, "Not transcribed silently")
        XCTAssertEqual(try savedRecords().count, 1)
        controller.dismissMessage()

        await controller.start()
        recorder.end(with: .reachedLimit)
        await controller.stop()
        await waitUntil { controller.state != .finishing }
        XCTAssertEqual(controller.state, .idle)
        XCTAssertTrue(controller.stoppedAtLimit)
        XCTAssertEqual(handOffs.count, 1)
        XCTAssertEqual(try savedRecords().count, 2)
    }

    // MARK: - Files arriving from other apps

    func testAFileArrivingWhileRecordingIsQueuedAfterTheRecording() async throws {
        await controller.start()
        controller.afterRecording { [unowned self] in events.append("import A") }
        XCTAssertFalse(events.contains("import A"), "Waits for the recording")
        await waitUntil { events.contains("import A") }
        XCTAssertEqual(events, ["releasePlayback", "start", "stop", "handOff", "import A"])
    }

    func testAFileArrivingWhileTheRecordingIsFinishingIsQueuedAfterIt() async throws {
        let pending = Box<CheckedContinuation<TimeInterval, Never>?>(nil)
        controller = makeController(fileDuration: { _ in
            await withCheckedContinuation { pending.value = $0 }
        })
        await controller.start()
        let stopping = Task { await controller.stop() }
        await waitUntil { pending.value != nil }
        XCTAssertEqual(controller.state, .finishing)

        controller.afterRecording { [unowned self] in events.append("import A") }
        controller.afterRecording { [unowned self] in events.append("import B") }
        XCTAssertEqual(events, ["releasePlayback", "start", "stop"], "Nothing is queued ahead of the recording")

        pending.value?.resume(returning: 30)
        await stopping.value
        XCTAssertEqual(events, ["releasePlayback", "start", "stop", "handOff", "import A", "import B"])

        controller.afterRecording { [unowned self] in events.append("import C") }
        XCTAssertEqual(events.last, "import C", "Runs right away when nothing is recording")
    }

    /// Its import could fail with an alert of its own, on the same screen.
    func testAFileArrivingWhileARecordingFailsWaitsUntilTheMessageIsDismissed() async throws {
        await controller.start()
        recorder.end(with: .failed)
        controller.afterRecording { [unowned self] in events.append("import A") }
        await waitUntil { controller.state == .stoppedEarly }
        controller.afterRecording { [unowned self] in events.append("import B") }
        XCTAssertEqual(events.last, "start")

        controller.dismissMessage()
        XCTAssertEqual(Array(events.suffix(2)), ["import A", "import B"])
    }

    func testAFileArrivingWhilePermissionIsAskedWaitsForTheAnswer() async throws {
        recorder.permission = .undetermined
        recorder.onRequest = { [unowned self] in
            controller.afterRecording { [unowned self] in events.append("import A") }
        }
        recorder.grantsPermission = false
        await controller.start()
        XCTAssertEqual(controller.state, .permissionDenied)
        XCTAssertEqual(events, [])
        controller.dismissMessage()
        XCTAssertEqual(events, ["import A"])

        recorder.grantsPermission = true
        await controller.start()
        XCTAssertEqual(controller.state, .recording)
        XCTAssertEqual(events.last, "start")
        await controller.stop()
        XCTAssertEqual(Array(events.suffix(2)), ["handOff", "import A"])
    }

    func testAFileArrivingBeforeACancelIsNotLost() async throws {
        await controller.start()
        controller.afterRecording { [unowned self] in events.append("import A") }
        controller.discard()
        XCTAssertEqual(events.last, "import A")
        XCTAssertTrue(handOffs.isEmpty)
    }

    // MARK: - Formatting

    func testDefaultTitleIsShortAndLocalised() {
        let utc = TimeZone(identifier: "UTC")!
        let british = RecordingController.defaultTitle(for: startDate, locale: Locale(identifier: "en_GB"), timeZone: utc)
        XCTAssertEqual(british, "Recording 1 Dec, 20:15")

        let american = RecordingController.defaultTitle(for: startDate, locale: Locale(identifier: "en_US"), timeZone: utc)
        XCTAssertTrue(american.hasPrefix("Recording Dec 1, 8:15"), american)
        XCTAssertTrue(american.hasSuffix("PM"), american)

        for title in [british, american] {
            XCTAssertFalse(title.contains("2026"), "No year: \(title)")
            XCTAssertFalse(title.contains(" at "), "No “at”: \(title)")
        }

        let copenhagen = RecordingController.defaultTitle(for: startDate, locale: Locale(identifier: "en_GB"), timeZone: TimeZone(identifier: "Europe/Copenhagen")!)
        XCTAssertEqual(copenhagen, "Recording 1 Dec, 21:15", "Local time")
    }

    func testLevelNormalisation() {
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: -160), 0)
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: -50), 0)
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: -25), 0.5, accuracy: 0.0001)
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: 0), 1)
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: 3), 1)
        XCTAssertEqual(RecordingController.normalizedLevel(decibels: .nan), 0)
    }

    func testElapsedTimeFormatting() {
        XCTAssertEqual(RecordingView.formattedElapsed(0), "0:00")
        XCTAssertEqual(RecordingView.formattedElapsed(65.9), "1:05")
        XCTAssertEqual(RecordingView.formattedElapsed(3599), "59:59")
    }

    // MARK: - Route changes

    func testOnlyLosingTheInputPortEndsTheRecording() {
        let unavailable = AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
        // Output-only headphones unplugged: the built-in microphone is still the input.
        XCTAssertFalse(SystemAudioRecorder.inputWasLost(reasonValue: unavailable, previousInputs: ["Built-In Microphone"], currentInputs: ["Built-In Microphone"]))
        // A headset microphone unplugged: the input changed.
        XCTAssertTrue(SystemAudioRecorder.inputWasLost(reasonValue: unavailable, previousInputs: ["Headset Microphone"], currentInputs: ["Built-In Microphone"]))
        XCTAssertTrue(SystemAudioRecorder.inputWasLost(reasonValue: unavailable, previousInputs: ["USB Interface"], currentInputs: []))
        // Other reasons never end it (a new input simply takes over).
        XCTAssertFalse(SystemAudioRecorder.inputWasLost(reasonValue: AVAudioSession.RouteChangeReason.newDeviceAvailable.rawValue, previousInputs: ["Built-In Microphone"], currentInputs: ["Headset Microphone"]))
        XCTAssertFalse(SystemAudioRecorder.inputWasLost(reasonValue: nil, previousInputs: ["Built-In Microphone"], currentInputs: []))
        // Previous route unknown: nothing known to be lost.
        XCTAssertFalse(SystemAudioRecorder.inputWasLost(reasonValue: unavailable, previousInputs: [], currentInputs: ["Built-In Microphone"]))
    }

    // MARK: - Stereo or mono

    /// What an iPhone reports with a stereo data source selected and oriented.
    private let builtInStereo = RecordingInput(
        port: .builtInMic, portName: "iPhone Microphone", dataSource: "Back", polarPattern: .stereo,
        orientation: .landscapeRight, channels: 2, sampleRate: 48_000, mode: .default
    )

    func testStereoIsRecordedOnlyWhenTheBuiltInMicrophoneDeliversIt() {
        XCTAssertEqual(SystemAudioRecorder.format(for: builtInStereo), .stereo)
        var measurement = builtInStereo
        measurement.mode = .measurement
        XCTAssertEqual(SystemAudioRecorder.format(for: measurement), .stereo, "Whatever the mode, if the session delivers it")

        // No stereo data source: the device's mono pattern is what is selected.
        var noStereoSource = builtInStereo
        noStereoSource.dataSource = "Bottom"
        noStereoSource.polarPattern = .omnidirectional
        noStereoSource.channels = 1
        XCTAssertEqual(SystemAudioRecorder.format(for: noStereoSource), .mono)
        noStereoSource.polarPattern = nil
        XCTAssertEqual(SystemAudioRecorder.format(for: noStereoSource), .mono)

        // Stereo asked for, but the session still delivers one channel: not a duplicated file.
        var oneChannel = builtInStereo
        oneChannel.channels = 1
        XCTAssertEqual(SystemAudioRecorder.format(for: oneChannel), .mono)

        // Two channels without the stereo pattern are not the stereo image either.
        var twoChannelsNoPattern = builtInStereo
        twoChannelsNoPattern.polarPattern = .cardioid
        XCTAssertEqual(SystemAudioRecorder.format(for: twoChannelsNoPattern), .mono)

        // External and Bluetooth microphones record mono as before, even with two channels.
        for port in [AVAudioSession.Port.headsetMic, .usbAudio, .bluetoothHFP, .lineIn] {
            let external = RecordingInput(
                port: port, portName: "External", dataSource: nil, polarPattern: nil,
                orientation: .none, channels: 2, sampleRate: 48_000, mode: .measurement
            )
            XCTAssertEqual(SystemAudioRecorder.format(for: external), .mono, port.rawValue)
        }
        // No input at all (nothing to report).
        let none = RecordingInput(port: nil, portName: nil, dataSource: nil, polarPattern: nil, orientation: .none, channels: 0, sampleRate: 0, mode: .measurement)
        XCTAssertEqual(SystemAudioRecorder.format(for: none), .mono)
    }

    func testRecordingSettingsKeepThePerChannelQuality() {
        let mono = RecordingFormat.mono.settings
        XCTAssertEqual(mono[AVNumberOfChannelsKey] as? Int, 1)
        XCTAssertEqual(mono[AVEncoderBitRateKey] as? Int, 128_000)
        XCTAssertEqual(mono[AVSampleRateKey] as? Double, 48_000)
        XCTAssertEqual(mono[AVFormatIDKey] as? AudioFormatID, kAudioFormatMPEG4AAC)

        let stereo = RecordingFormat.stereo.settings
        XCTAssertEqual(stereo[AVNumberOfChannelsKey] as? Int, 2)
        XCTAssertEqual(stereo[AVEncoderBitRateKey] as? Int, 256_000)
        XCTAssertEqual(stereo[AVSampleRateKey] as? Double, 48_000)
        XCTAssertEqual(stereo[AVFormatIDKey] as? AudioFormatID, kAudioFormatMPEG4AAC)
    }

    func testStereoDataSourcePrefersTheBackThenTheFront() {
        let bottom = DataSourceOption(orientation: .bottom, polarPatterns: [.omnidirectional])
        let front = DataSourceOption(orientation: .front, polarPatterns: [.omnidirectional, .cardioid, .stereo])
        let back = DataSourceOption(orientation: .back, polarPatterns: [.omnidirectional, .cardioid, .subcardioid, .stereo])
        let backMono = DataSourceOption(orientation: .back, polarPatterns: [.cardioid])
        let unknownStereo = DataSourceOption(orientation: nil, polarPatterns: [.stereo])

        XCTAssertEqual(SystemAudioRecorder.stereoDataSourceIndex(in: [bottom, front, back]), 2)
        XCTAssertEqual(SystemAudioRecorder.stereoDataSourceIndex(in: [bottom, backMono, front]), 2)
        XCTAssertEqual(SystemAudioRecorder.stereoDataSourceIndex(in: [bottom, unknownStereo]), 1)
        // Devices without stereo, and routes without data sources (simulator, external mics).
        XCTAssertNil(SystemAudioRecorder.stereoDataSourceIndex(in: [bottom, backMono]))
        XCTAssertNil(SystemAudioRecorder.stereoDataSourceIndex(in: []))
    }

    func testStereoOrientationFollowsTheInterfaceOrientation() {
        // Both name the side the connector (home button) is on.
        XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: .portrait), .portrait)
        XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: .portraitUpsideDown), .portraitUpsideDown)
        XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: .landscapeLeft), .landscapeLeft)
        XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: .landscapeRight), .landscapeRight)
        XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: .unknown), .portrait)
        // Same raw values as Apple's stereo sample maps them.
        for orientation in [UIInterfaceOrientation.portrait, .portraitUpsideDown, .landscapeLeft, .landscapeRight] {
            XCTAssertEqual(SystemAudioRecorder.stereoOrientation(for: orientation).rawValue, orientation.rawValue)
        }
    }

    func testTheStartLogLineNamesWhatWasObtained() {
        let line = SystemAudioRecorder.describe(builtInStereo)
        for part in ["MicrophoneBuiltIn", "iPhone Microphone", "Back", "Stereo", "landscapeRight", "2 input channel", "48000 Hz", "AVAudioSessionModeDefault"] {
            XCTAssertTrue(line.contains(part), "\(part) in \(line)")
        }
    }
}

@MainActor
private final class Box<Value> {
    var value: Value
    init(_ value: Value) { self.value = value }
}

/// The library side of the hand-off: saving a recording before transcribing it, transcribing it
/// in place, and the orphan sweep.
@MainActor
final class RecordingLibraryTests: XCTestCase {
    private var tempDir: URL!
    private var audioDir: URL!
    private var container: ModelContainer!
    private var library: TranscriptionLibrary!

    override func setUp() async throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("RecordingLibraryTests-\(UUID().uuidString)", isDirectory: true)
        audioDir = tempDir.appendingPathComponent("Audio", isDirectory: true)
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

    private func audioDirectoryContents() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: audioDir.path).sorted()
    }

    private func savedRecords(in container: ModelContainer? = nil) throws -> [TranscriptionRecord] {
        try ModelContext(container ?? self.container).fetch(FetchDescriptor<TranscriptionRecord>())
    }

    /// A finished recording: `seconds` of AAC in an `.m4a` (silence, or a 440 Hz tone, on every
    /// channel), written with the recorder's settings for `format`. `at` writes it somewhere other
    /// than a fresh recording URL.
    private func makeRecording(seconds: Double, tone: Bool = true, format recordingFormat: RecordingFormat = .mono, at url: URL? = nil) throws -> URL {
        let url = url ?? library.makeRecordingURL()
        let file = try AVAudioFile(forWriting: url, settings: recordingFormat.settings)
        let format = file.processingFormat
        let frames = AVAudioFrameCount(seconds * format.sampleRate)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        for channel in 0..<Int(format.channelCount) {
            let samples = try XCTUnwrap(buffer.floatChannelData?[channel])
            for i in 0..<Int(frames) {
                samples[i] = tone ? 0.3 * sin(2 * .pi * 440 * Float(i) / Float(format.sampleRate)) : 0
            }
        }
        try file.write(from: buffer)
        return url
    }

    private func saveRecording(seconds: Double = 2) throws -> TranscriptionRecord {
        try library.saveRecording(at: try makeRecording(seconds: seconds), title: "Take", duration: seconds)
    }

    private let notes = [TranscribedNote(onset: 0.1, offset: 1.5, key: 69, velocity: 80)]

    // MARK: - Saving first

    func testSavingARecordingAdoptsTheFileAndSavesItUntranscribed() async throws {
        let recording = try makeRecording(seconds: 2)
        let record = try library.saveRecording(at: recording, title: "Recording 1 Dec, 20:15", duration: 2)

        XCTAssertEqual(record.source, .recorded)
        XCTAssertEqual(record.title, "Recording 1 Dec, 20:15")
        XCTAssertEqual(record.audioFilename, "\(record.id.uuidString).m4a")
        XCTAssertFalse(record.isTranscribed)
        XCTAssertEqual(record.noteCount, 0)
        XCTAssertEqual(record.duration, 2)
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename], "Renamed, not copied")
        XCTAssertFalse(FileManager.default.fileExists(atPath: recording.path))

        let saved = try XCTUnwrap(try savedRecords().first)
        XCTAssertFalse(saved.isTranscribed)
        XCTAssertEqual(saved.audioFilename, record.audioFilename)
        XCTAssertEqual(try library.removeOrphanedAudioFiles(), [], "The adopted file belongs to its record")
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    /// A stereo recording goes through the library like a mono one: its duration is read from the
    /// file, it is adopted with both channels, and the player stages it.
    func testAStereoRecordingIsSavedWithItsDurationAndPlays() async throws {
        let recording = try makeRecording(seconds: 2, format: .stereo)
        let duration = try await TranscriptionLibrary.duration(of: recording)
        XCTAssertEqual(duration, 2, accuracy: 0.05)
        let record = try library.saveRecording(at: recording, title: "Take", duration: duration)

        let saved = try AVAudioFile(forReading: library.audioURL(for: record))
        XCTAssertEqual(saved.fileFormat.channelCount, 2)
        XCTAssertEqual(saved.fileFormat.sampleRate, 48_000)
        XCTAssertEqual(try XCTUnwrap(try savedRecords().first).duration, 2, accuracy: 0.05)

        let player = AudioManager()
        try player.stage(Transcription(audioFileUrl: library.audioURL(for: record), notes: []))
        XCTAssertEqual(player.originalAudioDuration, 2, accuracy: 0.05)
    }

    func testTranscribingASavedRecordingUpdatesItInPlace() async throws {
        let record = try saveRecording()
        let transcribed = Box<URL?>(nil)
        let notes = notes

        try await library.transcribe(record) { url in
            transcribed.value = url
            return Transcription(audioFileUrl: url, notes: notes)
        }

        XCTAssertEqual(transcribed.value?.standardizedFileURL, library.audioURL(for: record).standardizedFileURL)
        let saved = try XCTUnwrap(try savedRecords().first)
        XCTAssertEqual(try savedRecords().count, 1, "Updated, not added")
        XCTAssertEqual(saved.id, record.id)
        XCTAssertTrue(saved.isTranscribed)
        XCTAssertEqual(saved.noteCount, 1)
        XCTAssertEqual(saved.modelIdentifier, TranscriptionEngine.modelIdentifier)
        XCTAssertEqual(saved.duration, 2, accuracy: 0.05)
        XCTAssertEqual(try TranscriptionEvents.decode(saved.eventsData).notes, notes)
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    func testFailedTranscriptionKeepsTheRecordingAndARetryTranscribesItInPlace() async throws {
        let record = try saveRecording()
        do {
            try await library.transcribe(record) { _ in throw TranscriptionError.decodingFailed }
            XCTFail("Expected the transcription to fail")
        } catch TranscriptionError.decodingFailed {
            // expected
        }
        XCTAssertFalse(record.isTranscribed)
        XCTAssertEqual(try savedRecords().map(\.isTranscribed), [false])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])

        let notes = notes
        try await library.transcribe(record) { url in Transcription(audioFileUrl: url, notes: notes) }
        let saved = try savedRecords()
        XCTAssertEqual(saved.map(\.id), [record.id])
        XCTAssertEqual(saved.map(\.isTranscribed), [true])
        XCTAssertEqual(saved.map(\.audioFilename), [record.audioFilename])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    func testCancelledTranscriptionKeepsTheRecording() async throws {
        let record = try saveRecording()
        let started = Box(false)
        let library = try XCTUnwrap(library)
        let task = Task {
            try await library.transcribe(record) { url in
                started.value = true
                try await Task.sleep(for: .seconds(60))
                return Transcription(audioFileUrl: url, notes: [])
            }
        }
        while !started.value {
            await Task.yield()
        }
        task.cancel()
        do {
            try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(try savedRecords().map(\.isTranscribed), [false])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    func testCancellationAfterTheEngineFinishedKeepsTheRecordingUntranscribed() async throws {
        let record = try saveRecording()
        let notes = notes
        do {
            try await library.transcribe(record) { url in
                withUnsafeCurrentTask { $0?.cancel() }
                return Transcription(audioFileUrl: url, notes: notes)
            }
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            // expected
        }
        XCTAssertEqual(try savedRecords().map(\.isTranscribed), [false])
        XCTAssertEqual(try savedRecords().map(\.noteCount), [0])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
    }

    /// The app is killed while a saved recording is being transcribed: at the next launch the
    /// record and its audio are still there, not transcribed, and the sweep leaves them alone.
    func testAppKilledDuringTranscriptionKeepsTheRecording() async throws {
        let storeURL = tempDir.appendingPathComponent("Library.store")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        var firstRun: ModelContainer? = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: storeURL))
        var library: TranscriptionLibrary? = try TranscriptionLibrary(modelContext: ModelContext(try XCTUnwrap(firstRun)), audioDirectory: audioDir)
        let recording = try makeRecording(seconds: 2, at: try XCTUnwrap(library).makeRecordingURL())
        let record = try XCTUnwrap(library).saveRecording(at: recording, title: "Take", duration: 2)
        let filename = record.audioFilename

        let started = Box(false)
        let transcribing = Task { [library] in
            try await library?.transcribe(record) { url in
                started.value = true
                try await Task.sleep(for: .seconds(60))
                return Transcription(audioFileUrl: url, notes: [])
            }
        }
        while !started.value {
            await Task.yield()
        }

        // Relaunch: a new container on the same store, a new library with nothing in progress.
        let relaunched = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: storeURL))
        let relaunchedLibrary = try TranscriptionLibrary(modelContext: relaunched.mainContext, audioDirectory: audioDir)
        XCTAssertEqual(try relaunchedLibrary.removeOrphanedAudioFiles(), [])
        XCTAssertEqual(try audioDirectoryContents(), [filename])
        let saved = try savedRecords(in: relaunched)
        XCTAssertEqual(saved.map(\.audioFilename), [filename])
        XCTAssertEqual(saved.map(\.isTranscribed), [false])

        transcribing.cancel()
        _ = try? await transcribing.value
        library = nil
        firstRun = nil
    }

    /// The app can be killed at any point while a recording is saved. Until its record is in the
    /// store, the file must keep the name the sweep recovers recordings by.
    func testTheRecordingKeepsItsNameUntilItsRecordIsSaved() throws {
        let recording = try makeRecording(seconds: 2)
        let existedDuringSave = Box<[Bool]>([])
        let observer = NotificationCenter.default.addObserver(forName: ModelContext.willSave, object: library.modelContext, queue: nil) { _ in
            MainActor.assumeIsolated {
                existedDuringSave.value.append(FileManager.default.fileExists(atPath: recording.path))
            }
        }
        defer { NotificationCenter.default.removeObserver(observer) }

        _ = try library.saveRecording(at: recording, title: "Take", duration: 2)

        XCTAssertEqual(existedDuringSave.value, [true])
        XCTAssertFalse(FileManager.default.fileExists(atPath: recording.path))
    }

    /// Killed after the record was saved, before the file was renamed: the next launch finishes it.
    func testSweepFinishesRenamingARecordingWhoseRecordWasSaved() throws {
        let record = try saveRecording()
        let audioURL = library.audioURL(for: record)
        try FileManager.default.moveItem(at: audioURL, to: audioDir.appendingPathComponent(".\(record.id.uuidString).recording.m4a"))

        let relaunched = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: audioDir)
        XCTAssertEqual(try relaunched.removeOrphanedAudioFiles(), [])

        XCTAssertEqual(try savedRecords().map(\.id), [record.id], "Not recovered as a second record")
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
        XCTAssertEqual(try AVAudioFile(forReading: audioURL).length, 96_000)
    }

    /// Deleted before the rename could be finished: it stays deleted.
    func testDeletingARecordingThatWasNotRenamedYetRemovesItsFile() throws {
        let record = try saveRecording()
        try FileManager.default.moveItem(at: library.audioURL(for: record), to: audioDir.appendingPathComponent(".\(record.id.uuidString).recording.m4a"))
        try library.delete(record)
        XCTAssertEqual(try audioDirectoryContents(), [])
        XCTAssertEqual(try library.removeOrphanedAudioFiles(), [])
        XCTAssertEqual(try savedRecords().count, 0)
    }

    /// If that file cannot be renamed, nothing is deleted: without its record it would come back.
    func testDeletingFailsWhileARecordingCannotBeRenamed() throws {
        let record = try saveRecording()
        let recording = audioDir.appendingPathComponent(".\(record.id.uuidString).recording.m4a")
        try FileManager.default.moveItem(at: library.audioURL(for: record), to: recording)
        try Data([1]).write(to: library.audioURL(for: record))
        XCTAssertThrowsError(try library.delete(record))
        XCTAssertEqual(try savedRecords().map(\.id), [record.id])
        XCTAssertTrue(FileManager.default.fileExists(atPath: recording.path))
    }

    /// The file cannot be renamed: no record is left without audio, and the next launch recovers
    /// the recording.
    func testARecordingThatCannotBeRenamedIsKeptAndRecoveredLater() throws {
        let recording = try makeRecording(seconds: 2)
        let id = recording.lastPathComponent.dropFirst().prefix(36)
        let blocker = audioDir.appendingPathComponent("\(id).m4a")
        try Data([1]).write(to: blocker)

        XCTAssertThrowsError(try library.saveRecording(at: recording, title: "Take", duration: 2)) { error in
            guard case LibraryError.recordingNotMoved = error else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(try savedRecords().count, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: recording.path))

        try FileManager.default.removeItem(at: blocker)
        let relaunched = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: audioDir)
        XCTAssertEqual(try relaunched.removeOrphanedAudioFiles(), [])
        let recovered = try XCTUnwrap(try savedRecords().first)
        XCTAssertEqual(try audioDirectoryContents(), [recovered.audioFilename])
    }

    // MARK: - Orphan sweep

    func testSweepKeepsReferencedFilesRecoversAbandonedRecordingsAndRemovesTheRest() async throws {
        let untranscribed = try saveRecording()
        let inProgress = try makeRecording(seconds: 1.2)
        // Left behind by an app killed while recording (never reserved by this library):
        let readable = try makeRecording(seconds: 1.5, at: audioDir.appendingPathComponent(".\(UUID().uuidString).recording.m4a"))
        let tooShort = try makeRecording(seconds: 0.5, at: audioDir.appendingPathComponent(".\(UUID().uuidString).recording.m4a"))
        let unreadable = audioDir.appendingPathComponent(".\(UUID().uuidString).recording.m4a")
        try Data([1, 2, 3]).write(to: unreadable)
        try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(-8 * 24 * 60 * 60)], ofItemAtPath: unreadable.path)
        // ...and by an import interrupted mid-transcription (the user still has the source).
        let importLeftover = audioDir.appendingPathComponent("\(UUID().uuidString).wav")
        try Data([4, 5, 6]).write(to: importLeftover)

        let removed = try library.removeOrphanedAudioFiles()

        XCTAssertEqual(removed, [importLeftover, tooShort, unreadable].map(\.lastPathComponent).sorted())
        let records = try savedRecords()
        XCTAssertEqual(records.count, 2)
        let recovered = try XCTUnwrap(records.first { $0.id != untranscribed.id })
        XCTAssertEqual(recovered.source, .recorded)
        XCTAssertFalse(recovered.isTranscribed)
        XCTAssertEqual(recovered.duration, 1.5, accuracy: 0.05)
        XCTAssertTrue(recovered.title.hasPrefix("Recording "), recovered.title)
        XCTAssertFalse(FileManager.default.fileExists(atPath: readable.path), "Adopted under the record's name")
        XCTAssertEqual(
            try audioDirectoryContents(),
            [untranscribed.audioFilename, recovered.audioFilename, inProgress.lastPathComponent].sorted()
        )

        // The next launch: nothing is recording, so the in-progress file is abandoned too, and
        // being readable it is recovered as well.
        let relaunched = try TranscriptionLibrary(modelContext: ModelContext(container), audioDirectory: audioDir)
        XCTAssertEqual(try relaunched.removeOrphanedAudioFiles(), [])
        XCTAssertEqual(try savedRecords().count, 3)
        XCTAssertFalse(FileManager.default.fileExists(atPath: inProgress.path))
    }

    /// Not being readable now does not prove a recording worthless.
    func testAnUnreadableRecordingIsKeptAndRecoveredOnceItCanBeRead() throws {
        let recording = audioDir.appendingPathComponent(".\(UUID().uuidString).recording.m4a")
        try Data([1, 2, 3]).write(to: recording)
        XCTAssertEqual(try library.removeOrphanedAudioFiles(), [])
        XCTAssertEqual(try audioDirectoryContents(), [recording.lastPathComponent])
        XCTAssertEqual(try savedRecords().count, 0)

        try FileManager.default.removeItem(at: recording)
        _ = try makeRecording(seconds: 2, at: recording)
        XCTAssertEqual(try library.removeOrphanedAudioFiles(), [])
        XCTAssertEqual(try audioDirectoryContents(), try savedRecords().map(\.audioFilename))
        XCTAssertEqual(try savedRecords().count, 1)
    }

    func testDiscardedRecordingIsRemoved() throws {
        let url = try makeRecording(seconds: 1)
        library.discardRecording(at: url)
        XCTAssertEqual(try audioDirectoryContents(), [])
    }

    // MARK: - Through the import queue

    func testImportQueueTranscribesASavedRecordingWithTheModel() async throws {
        let importer = ImportController(library: library)
        let record = try library.saveRecording(at: try makeRecording(seconds: 3, tone: false), title: "Silence", duration: 3)

        importer.transcribe(record)
        XCTAssertTrue(importer.isShowingProgress)
        let deadline = Date.now.addingTimeInterval(120)
        while importer.isImporting, Date.now < deadline {
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertNil(importer.failureMessage)
        XCTAssertTrue(importer.importedRecord === record, "The library opens the transcribed record")
        XCTAssertEqual(importer.run, 1, "One request, one run")
        XCTAssertEqual(importer.importedRun, 1, "The result belongs to that run")
        XCTAssertTrue(record.isTranscribed)
        XCTAssertEqual(record.title, "Silence")
        XCTAssertEqual(record.duration, 3, accuracy: 0.05)
        XCTAssertEqual(record.noteCount, 0, "Silence transcribes to no notes")
        XCTAssertEqual(try savedRecords().count, 1)
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename])
        let transcription = try await library.transcription(for: record)
        XCTAssertTrue(transcription.notes.isEmpty)
    }

    /// Cancelled while it is being transcribed, a recording stays in the library, and the queue
    /// goes on with what is asked for next. Those that were waiting are dropped from it.
    func testCancellingTheQueueKeepsTheRecording() async throws {
        let started = expectation(description: "transcribing")
        let cancelled = expectation(description: "cancelled")
        let notes = notes
        var isFirst = true
        let importer = ImportController(library: library) { url in
            if isFirst {
                isFirst = false
                started.fulfill()
                do {
                    try await Task.sleep(for: .seconds(60))
                } catch {
                    cancelled.fulfill()
                    throw error
                }
            }
            return Transcription(audioFileUrl: url, notes: notes)
        }
        let record = try saveRecording()
        let waiting = try saveRecording()

        importer.transcribe(record)
        importer.transcribe(waiting)
        await fulfillment(of: [started], timeout: 10)
        importer.cancel()
        XCTAssertFalse(importer.isImporting, "The progress screen goes away at once")
        await fulfillment(of: [cancelled], timeout: 10)

        XCTAssertNil(importer.importedRecord)
        XCTAssertNil(importer.failureMessage)
        XCTAssertEqual(try savedRecords().map(\.isTranscribed), [false, false])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename, waiting.audioFilename].sorted())
        XCTAssertEqual(try library.removeOrphanedAudioFiles(), [])

        importer.transcribe(record)
        let deadline = Date.now.addingTimeInterval(10)
        while importer.isImporting, Date.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertTrue(importer.importedRecord === record)
        XCTAssertEqual(try savedRecords().filter(\.isTranscribed).map(\.id), [record.id], "The one still waiting was dropped from the queue")
    }

    /// The screen stays on from the request until the queue is done, whether the transcription
    /// succeeds, fails or is cancelled.
    func testTheScreenStaysOnWhileTranscribing() async throws {
        enum Ending: CaseIterable { case succeeds, fails, cancelled }
        struct Failed: Error {}
        let notes = notes
        for ending in Ending.allCases {
            var isIdleTimerDisabled = false
            let screen = ScreenAwake { isIdleTimerDisabled = $0 }
            let started = expectation(description: "transcribing")
            let importer = ImportController(library: library, transcribe: { url in
                started.fulfill()
                switch ending {
                case .succeeds: return Transcription(audioFileUrl: url, notes: notes)
                case .fails: throw Failed()
                case .cancelled:
                    try await Task.sleep(for: .seconds(60))
                    throw Failed()
                }
            }, keepScreenAwake: { screen.keep($0, for: .transcribing) })
            // As when a recording ends and is handed over.
            screen.keep(true, for: .recording)
            screen.keep(false, for: .recording)
            importer.transcribe(try saveRecording())
            XCTAssertTrue(isIdleTimerDisabled, "\(ending)")
            await fulfillment(of: [started], timeout: 10)
            if ending == .cancelled {
                XCTAssertTrue(isIdleTimerDisabled)
                importer.cancel()
            }
            for _ in 0..<500 where importer.isImporting { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertFalse(isIdleTimerDisabled, "\(ending)")
        }
    }

    func testTheScreenStaysOnUntilNothingNeedsIt() {
        var isIdleTimerDisabled = false
        let screen = ScreenAwake { isIdleTimerDisabled = $0 }
        screen.keep(true, for: .transcribing)
        screen.keep(true, for: .transcribing)
        screen.keep(true, for: .recording)
        // A player that appears without playing, and one that goes away.
        screen.keep(false, for: .playing)
        screen.keep(false, for: .recording)
        XCTAssertTrue(isIdleTimerDisabled, "still transcribing")
        screen.keep(false, for: .transcribing)
        XCTAssertFalse(isIdleTimerDisabled)
    }

    func testFailedTranscriptionThroughTheQueueKeepsTheRecordingAndSaysSo() async throws {
        let importer = ImportController(library: library)
        // A recording the model cannot read.
        let url = library.makeRecordingURL()
        try Data([1, 2, 3, 4]).write(to: url)
        let record = try library.saveRecording(at: url, title: "Broken", duration: nil)
        let secondURL = library.makeRecordingURL()
        try Data([5, 6, 7, 8]).write(to: secondURL)
        let second = try library.saveRecording(at: secondURL, title: "Also Broken", duration: nil)

        importer.transcribe(record)
        importer.transcribe(second)
        XCTAssertEqual(importer.run, 0, "A run starts when the queue reaches it")
        let deadline = Date.now.addingTimeInterval(60)
        while importer.isImporting, Date.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }

        let message = try XCTUnwrap(importer.failureMessage)
        XCTAssertEqual(message.components(separatedBy: "kept in your library").count - 1, 2, message)
        let parts = message.components(separatedBy: "\n\n")
        XCTAssertEqual(parts.count, 2, message)
        XCTAssertTrue(parts.first?.hasPrefix("Broken: ") ?? false, message)
        XCTAssertTrue(parts.last?.hasPrefix("Also Broken: ") ?? false, message)
        XCTAssertTrue(importer.isShowingProgress, "Until acknowledged")
        XCTAssertNil(importer.importedRecord)
        XCTAssertEqual(importer.run, 2, "Each queued request is its own run")
        XCTAssertEqual(importer.importedRun, 0, "No run produced a result")

        // Another request while the failures are shown waits, so they cannot be missed.
        importer.transcribe(record)
        XCTAssertFalse(importer.isImporting)
        XCTAssertEqual(importer.failureMessage, message)
        importer.acknowledgeFailures()
        XCTAssertTrue(importer.isImporting, "Now it starts")
        while importer.isImporting, Date.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(importer.run, 3)
        XCTAssertTrue(try XCTUnwrap(importer.failureMessage).hasPrefix("Broken: "))
        importer.acknowledgeFailures()
        XCTAssertNil(importer.failureMessage)
        XCTAssertFalse(importer.isShowingProgress)
        XCTAssertEqual(try savedRecords().map(\.isTranscribed), [false, false])
        XCTAssertEqual(try audioDirectoryContents(), [record.audioFilename, second.audioFilename].sorted())
    }
}

/// Stores created before `isTranscribed` existed must open unchanged.
@MainActor
final class LibraryMigrationTests: XCTestCase {
    /// `TranscriptionRecord` as on `main` before recording was added.
    enum MainSchema {
        @Model
        final class TranscriptionRecord {
            @Attribute(.unique) var id: UUID
            var title: String
            var createdAt: Date
            var duration: Double
            var sourceRawValue: String
            var audioFilename: String
            var noteCount: Int
            var modelIdentifier: String
            @Attribute(.externalStorage) var eventsData: Data

            init(id: UUID, title: String, createdAt: Date, duration: Double, sourceRawValue: String,
                 audioFilename: String, noteCount: Int, modelIdentifier: String, eventsData: Data) {
                self.id = id
                self.title = title
                self.createdAt = createdAt
                self.duration = duration
                self.sourceRawValue = sourceRawValue
                self.audioFilename = audioFilename
                self.noteCount = noteCount
                self.modelIdentifier = modelIdentifier
                self.eventsData = eventsData
            }
        }
    }

    func testAStoreFromBeforeRecordingOpensWithEveryRecordTranscribed() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("LibraryMigrationTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let storeURL = folder.appendingPathComponent("default.store")
        let id = UUID()
        let events = try TranscriptionEvents(notes: [TranscribedNote(onset: 0, offset: 1, key: 60, velocity: 90)], pedals: []).encoded()

        do {
            let schema = Schema([MainSchema.TranscriptionRecord.self])
            let old = try ModelContainer(for: schema, configurations: ModelConfiguration(schema: schema, url: storeURL))
            let context = ModelContext(old)
            context.insert(MainSchema.TranscriptionRecord(
                id: id, title: "Nocturne", createdAt: .now, duration: 20, sourceRawValue: "imported",
                audioFilename: "\(id.uuidString).wav", noteCount: 1, modelIdentifier: "phase22-55k", eventsData: events
            ))
            try context.save()
        }

        let current = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: storeURL))
        let records = try ModelContext(current).fetch(FetchDescriptor<TranscriptionRecord>())
        XCTAssertEqual(records.map(\.id), [id])
        XCTAssertEqual(records.first?.title, "Nocturne")
        XCTAssertEqual(records.first?.isTranscribed, true)
        XCTAssertEqual(records.first?.eventsData, events)
    }
}
