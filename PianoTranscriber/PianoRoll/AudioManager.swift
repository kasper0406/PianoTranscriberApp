//
//  AudioManager.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 29/05/2024.
//

import Foundation
import AVFoundation

enum AudioSelector: Equatable {
    case mix
    case original
    case midi
}

enum AudioManagerError: LocalizedError {
    case pianoSamplesMissing
    case originalAudioUnreadable(Error)
    case midiLoadFailed(Error)
    case nothingStaged
    case midiExportFailed(Error)

    var errorDescription: String? {
        switch self {
        case .pianoSamplesMissing: "The piano sound samples are missing from the app bundle."
        case .originalAudioUnreadable(let error): "The original audio could not be opened: \(error.localizedDescription)"
        case .midiLoadFailed(let error): "The transcribed notes could not be prepared for playback: \(error.localizedDescription)"
        case .nothingStaged: "There is no transcription to export."
        case .midiExportFailed(let error): "The MIDI file could not be written: \(error.localizedDescription)"
        }
    }
}

/// Removes a block-based notification observer when released.
private final class NotificationObservation {
    private let token: NSObjectProtocol

    init(_ token: NSObjectProtocol) {
        self.token = token
    }

    deinit {
        NotificationCenter.default.removeObserver(token)
    }
}

/// The owner of the playback state (play/pause and position), i.e. the player's `RollPlayback`.
/// The audio manager routes system-initiated pauses and resumes through it so the visual
/// and audio playback state cannot diverge.
@MainActor
protocol PlaybackTransport: AnyObject {
    /// Pauses at the current position (also ends a scrub or coast and drops its pending resume).
    func pausePlayback()
    /// Resumes both audio sources from the transport's current position.
    func resumePlayback()
    /// Playback is held by a scrub or a coast and would start again on its own when it ends,
    /// although the audio is paused right now.
    var hasPendingResume: Bool { get }
    /// The output route changed (e.g. speaker to Bluetooth): its latency may have too.
    func outputRouteChanged()
}

/// Plays the original audio and the transcribed MIDI in sync.
///
/// The app owns a single instance (see `PianoTranscriberApp`): the engine, the loaded piano
/// samples and the audio session are process-wide resources, and only one player screen is
/// visible at a time. Each player stages its transcription (atomically replacing the previous
/// one) and stops playback when it goes away.
///
/// Time base: the transcription is rendered to a Standard MIDI File with an explicit tempo
/// (`timeBase`, 120 bpm) and loaded into `AVAudioSequencer`, whose track positions are in beats.
/// All public times on this type are in seconds; the sequencer converts via its tempo track.
@MainActor
final class AudioManager: PlaybackEngine {
    let sampleRate = 44100.0
    let timeBase = MidiTimeBase()

    // Audio library instances
    let engine: AVAudioEngine
    /// Plays the sequenced transcription.
    let sampler: AVAudioUnitSampler
    /// Replaced on every `stage`, so a transcription never shares tracks with the previous one.
    ///
    /// Never nil outside `replaceSequencer`: only one sequencer may exist on the engine at a
    /// time. One created while another is alive does not drive the sampler (its notes play on a
    /// built-in synthesiser, or it fails to start), so the old one is released first.
    private(set) var sequencer: AVAudioSequencer!
    let player: AVAudioPlayerNode
    let audioSession: AVAudioSession

    private(set) var originalAudioFile: AVAudioFile?
    private(set) var originalAudioDuration: Double = 0.0

    private(set) var audioSelector = AudioSelector.midi

    /// The Standard MIDI File currently loaded into the sequencer (also what gets exported).
    private(set) var midiData: Data?
    private var pedals: [SustainPedalEvent] = []

    /// Whether `play()` started playback that has not been paused since.
    private(set) var isPlaying = false
    /// Set when an audio session interruption paused active playback; cleared when it ends.
    private var resumeAfterInterruption = false
    weak var transport: PlaybackTransport?

    private var observations: [NotificationObservation] = []
    /// The engine is running and the audio session active (see `setup` / `releaseResources`).
    private var isSetUp = false

    init() {
        // Set up formats and export settings
        let format = AVAudioFormat(
            commonFormat: AVAudioCommonFormat.pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 2,
            interleaved: false)!

        engine = AVAudioEngine()
        sampler = AVAudioUnitSampler()
        player = AVAudioPlayerNode()

        // Setup the engine
        engine.attach(sampler)
        engine.connect(sampler, to: engine.mainMixerNode, format: format)

        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)

        engine.connect(engine.mainMixerNode, to: engine.outputNode, format: format)

        audioSession = AVAudioSession.sharedInstance()
        observeAudioSession()

        selectAudio(self.audioSelector)
    }

    func selectAudio(_ audioSelector: AudioSelector) {
        self.audioSelector = audioSelector
        switch audioSelector {
        case .midi:
            player.volume = 0.0
            sampler.volume = 1.0
        case .original:
            player.volume = 1.0
            sampler.volume = 0.0
        case .mix:
            player.volume = 0.6
            sampler.volume = 0.6
        }
    }

    /// Activates the playback audio session and starts the engine. The `.playback` category is
    /// not mixable, so this interrupts other apps' audio: `play()` calls it when the user starts
    /// playback, never staging or opening the player.
    func setup() throws {
        try audioSession.setCategory(.playback, mode: .default)
        try audioSession.setActive(true)
        try engine.start()
        try loadInstrument()
        isSetUp = true
    }

    /// Runs `setup()` unless it has succeeded since the last `releaseResources()`.
    func setupIfNeeded() throws {
        guard !isSetUp else { return }
        try setup()
    }

    /// Loads the piano samples into the sampler. Must run after every `engine.start()` that
    /// follows a stop: stopping the engine resets the sampler to its built-in sine tone.
    private func loadInstrument() throws {
        guard let pianoSamplesUrl = Bundle.main.url(forResource: "PianoSamples", withExtension: "sf2") else {
            throw AudioManagerError.pianoSamplesMissing
        }
        try sampler.loadInstrument(at: pianoSamplesUrl)
    }

    private func observeAudioSession() {
        let center = NotificationCenter.default
        observations.append(NotificationObservation(center.addObserver(
            forName: AVAudioSession.interruptionNotification, object: audioSession, queue: .main
        ) { [weak self] notification in
            let typeValue = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let optionsValue = notification.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt
            MainActor.assumeIsolated {
                self?.handleAudioSessionInterruption(typeValue: typeValue, optionsValue: optionsValue)
            }
        }))
        observations.append(NotificationObservation(center.addObserver(
            forName: AVAudioSession.routeChangeNotification, object: audioSession, queue: .main
        ) { [weak self] notification in
            let reasonValue = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            MainActor.assumeIsolated {
                self?.handleAudioRouteChange(reasonValue: reasonValue)
            }
        }))
        // A route with another sample rate or channel count stops the engine.
        observations.append(NotificationObservation(center.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.handleEngineConfigurationChange()
            }
        }))
    }

    /// The engine was stopped by a hardware configuration change (e.g. a route with another sample
    /// rate). Playback is paused through the transport so the transport and the sound agree, and
    /// the engine is started again; the user (or a pending resume) starts playback from the held
    /// position, which schedules both sources afresh.
    func handleEngineConfigurationChange() {
        guard isSetUp, !engine.isRunning else { return }
        if isPlaying {
            pauseForSystem()
        }
        try? engine.start()
        try? loadInstrument()
        transport?.outputRouteChanged()
    }

    func handleAudioSessionInterruption(typeValue: UInt?, optionsValue: UInt?) {
        guard let typeValue, let type = AVAudioSession.InterruptionType(rawValue: typeValue) else {
            return
        }

        switch type {
        case .began:
            // Only playback that was active when the interruption began may be resumed afterwards.
            // A scrub or coast that holds playback counts as active: it has paused the audio
            // already but would restart it on its own, so it is ended here and the interruption's
            // outcome decides whether playback resumes.
            if isPlaying || transport?.hasPendingResume == true {
                resumeAfterInterruption = true
                pauseForSystem()
            }

        case .ended:
            let options = AVAudioSession.InterruptionOptions(rawValue: optionsValue ?? 0)
            let shouldResume = resumeAfterInterruption && options.contains(.shouldResume)
            resumeAfterInterruption = false
            guard shouldResume else { return }
            do {
                try audioSession.setActive(true)
                if !engine.isRunning {
                    try engine.start()
                    try loadInstrument()
                }
            } catch {
                return
            }
            if let transport {
                transport.resumePlayback()
            } else {
                try? play()
            }
        @unknown default:
            break
        }
    }

    func handleAudioRouteChange(reasonValue: UInt?) {
        guard let reasonValue, let reason = AVAudioSession.RouteChangeReason(rawValue: reasonValue) else {
            return
        }
        if reason == .oldDeviceUnavailable {
            // The old device (e.g., headphones) became unavailable: nothing may start again on
            // the speaker by itself, e.g. a resume pending after an interruption (also one that
            // began during a scrub).
            resumeAfterInterruption = false
            pauseForSystem()
        }
        // The new route may have a different output latency (speaker vs. Bluetooth).
        transport?.outputRouteChanged()
    }

    /// Pauses through the transport (if any) so its playing state follows the audio.
    /// Also used when another task takes over (e.g. an import starts while a player is open).
    func pauseForSystem() {
        if let transport {
            transport.pausePlayback()
        } else {
            pause()
        }
    }

    /// Loads the original audio and the transcribed notes/pedal for playback from time 0.
    /// Neither activates the audio session nor starts the engine (`play()` does).
    ///
    /// Atomic: everything is prepared first and published only on success. On failure the
    /// previous transcription is unstaged too, so nothing of it can be played or exported.
    func stage(_ transcription: Transcription) throws {
        pause()
        resumeAfterInterruption = false

        let audioFile: AVAudioFile
        let newSequencer = replaceSequencer()
        // Set up the sequencer from the same MIDI data that is exported
        let data = StandardMidiFile.data(notes: transcription.notes, pedals: transcription.pedals, timeBase: timeBase)
        do {
            do {
                audioFile = try AVAudioFile(forReading: transcription.audioFileUrl)
            } catch {
                throw AudioManagerError.originalAudioUnreadable(error)
            }
            do {
                try newSequencer.load(from: data, options: [])
                // Without an explicit destination the sequencer may play the tracks on its own
                // built-in synthesiser rather than on the piano sampler.
                for track in newSequencer.tracks {
                    track.destinationAudioUnit = sampler
                }
            } catch {
                throw AudioManagerError.midiLoadFailed(error)
            }
        } catch {
            unstage()
            throw error
        }

        originalAudioFile = audioFile
        originalAudioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
        scheduleOriginalAudio(from: 0)

        midiData = data
        pedals = StandardMidiFile.mergedPedals(transcription.pedals)
        sequencer.currentPositionInSeconds = 0.0
        sequencer.prepareToPlay()
    }

    /// Releases the current sequencer and only then creates the next one (see `sequencer`).
    @discardableResult
    private func replaceSequencer() -> AVAudioSequencer {
        autoreleasepool { sequencer = nil }
        let newSequencer = AVAudioSequencer(audioEngine: engine)
        sequencer = newSequencer
        return newSequencer
    }

    private func unstage() {
        player.stop()
        originalAudioFile = nil
        originalAudioDuration = 0
        replaceSequencer()
        midiData = nil
        pedals = []
    }

    /// Starts both sources from the sequencer's current position, activating the audio session
    /// and starting the engine first if needed (the first play after staging or a release).
    func play() throws {
        if !isSetUp || !engine.isRunning {
            try setup()
        }
        // An explicit play supersedes a pending resume, so a later pause by the user sticks.
        resumeAfterInterruption = false
        // pause() drops the scheduled original audio, so schedule it from the current position again.
        // Nothing has been staged since launch.
        guard let sequencer else { return }
        let position = sequencer.currentPositionInSeconds
        scheduleOriginalAudio(from: position)
        // The sequencer only emits CC64 at pedal boundaries, so restore the state at the start position.
        applyPedalState(at: position)
        try sequencer.start()
        player.play()
        isPlaying = true
    }

    func pause() {
        sequencer?.stop()
        player.stop()
        silenceSampler()
        isPlaying = false
    }

    /// Pauses for good: unlike `pause()`, a pending resume after an interruption is dropped too,
    /// so audio cannot start again once the player that owned it has gone away.
    func stop() {
        pause()
        resumeAfterInterruption = false
    }

    /// Called when the player screen goes away: stops playback, drops the staged transcription
    /// (and with it the open audio file), stops the engine and deactivates the audio session so
    /// other apps' audio can resume. The next `play()` brings them back.
    func releaseResources() {
        stop()
        unstage()
        engine.stop()
        isSetUp = false
        try? audioSession.setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// The sequencer's position in seconds: the clock the piano roll follows while playing
    /// (the sequencer runs in every audio mode; only the sampler's volume changes).
    var playbackPosition: TimeInterval {
        sequencer?.currentPositionInSeconds ?? 0
    }

    /// Output latency of the current route; the roll shows what is being heard, not what is rendered.
    var outputLatency: TimeInterval {
        isSetUp ? audioSession.outputLatency : 0
    }

    func setPlaybackTime(_ time: TimeInterval) {
        guard let sequencer else { return }
        let wasPlaying = sequencer.isPlaying
        sequencer.currentPositionInSeconds = max(0, time)
        // Notes sounding at the old position would otherwise never receive their note-off.
        silenceSampler()
        if wasPlaying {
            applyPedalState(at: time)
        }

        let wasPlayerPlaying = player.isPlaying
        scheduleOriginalAudio(from: time)
        if wasPlayerPlaying {
            player.play()
        }
    }

    /// Replaces whatever original audio is queued on the player with the file from `time` to its end.
    /// Stops the player; the caller restarts it if needed.
    private func scheduleOriginalAudio(from time: TimeInterval) {
        // scheduleSegment(at: nil) appends after anything already queued, so drop the
        // previously scheduled audio first; otherwise seeking while playing has no effect.
        player.stop()
        guard let audioFile = originalAudioFile else { return }

        let requestedFrame = AVAudioFramePosition(audioFile.fileFormat.sampleRate * time)
        let playerStartFrame = min(max(requestedFrame, 0), audioFile.length)
        let remainingFrames = audioFile.length - playerStartFrame
        // scheduleSegment raises an NSException for a zero frame count (empty audio file / past the end)
        if remainingFrames > 0 {
            player.scheduleSegment(audioFile,
                                   startingFrame: playerStartFrame,
                                   frameCount: AVAudioFrameCount(remainingFrames),
                                   at: nil)
        }
    }

    /// Releases the sustain pedal and stops all sounding notes on the sampler.
    private func silenceSampler() {
        // Nothing can be sounding while the engine is stopped, and MIDI sent to the sampler
        // before the engine's first start leaves the sequencer unable to drive it afterwards.
        guard engine.isRunning else { return }
        let channel: UInt8 = 0
        sampler.sendController(StandardMidiFile.sustainController, withValue: 0, onChannel: channel)
        sampler.sendController(123, withValue: 0, onChannel: channel) // All notes off
        for key in pianoLowestMidiKey..<(pianoLowestMidiKey + pianoKeyCount) {
            sampler.stopNote(UInt8(key), onChannel: channel)
        }
    }

    private func applyPedalState(at time: TimeInterval) {
        guard engine.isRunning else { return }
        let isDown = pedals.contains { $0.contains(time) }
        sampler.sendController(StandardMidiFile.sustainController, withValue: isDown ? 127 : 0, onChannel: 0)
    }

    /// Writes the staged MIDI (notes with velocities, sustain pedal as CC64) to a temporary `.mid` file.
    func exportMidiFile(_ fileName: String) throws -> URL {
        guard let midiData else { throw AudioManagerError.nothingStaged }
        let midiFileURL = FileManager.default.temporaryDirectory.appendingPathComponent("\(fileName).mid")
        do {
            try midiData.write(to: midiFileURL, options: .atomic)
        } catch {
            throw AudioManagerError.midiExportFailed(error)
        }
        return midiFileURL
    }
}
