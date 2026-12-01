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

/// Keeps a security-scoped URL accessible for as long as the token is alive.
private final class SecurityScopedAccess {
    let url: URL
    private let isAccessing: Bool

    init(_ url: URL) {
        self.url = url
        isAccessing = url.startAccessingSecurityScopedResource()
    }

    deinit {
        if isAccessing {
            url.stopAccessingSecurityScopedResource()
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

/// Plays the original audio and the transcribed MIDI in sync.
///
/// Time base: the transcription is rendered to a Standard MIDI File with an explicit tempo
/// (`timeBase`, 120 bpm) and loaded into `AVAudioSequencer`, whose track positions are in beats.
/// All public times on this type are in seconds; the sequencer converts via its tempo track.
@MainActor
final class AudioManager {
    let sampleRate = 44100.0
    let timeBase = MidiTimeBase()

    // Audio library instances
    let engine: AVAudioEngine
    let sampler: AVAudioUnitSampler
    let sequencer: AVAudioSequencer
    let player: AVAudioPlayerNode
    let audioSession: AVAudioSession

    private(set) var originalAudioFile: AVAudioFile?
    private var originalAudioAccess: SecurityScopedAccess?
    private(set) var originalAudioDuration: Double = 0.0

    private(set) var audioSelector = AudioSelector.midi

    /// The Standard MIDI File currently loaded into the sequencer (also what gets exported).
    private(set) var midiData: Data?
    private var pedals: [SustainPedalEvent] = []

    private var observations: [NotificationObservation] = []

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

        // Setup the sequencer
        sequencer = AVAudioSequencer(audioEngine: engine)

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

    func setup() throws {
        try engine.start()

        // Load the instrument
        guard let pianoSamplesUrl = Bundle.main.url(forResource: "PianoSamples", withExtension: "sf2") else {
            throw AudioManagerError.pianoSamplesMissing
        }
        try sampler.loadInstrument(at: pianoSamplesUrl)

        try audioSession.setCategory(.playback, mode: .default)
        try audioSession.setActive(true)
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
    }

    private func handleAudioSessionInterruption(typeValue: UInt?, optionsValue: UInt?) {
        guard let typeValue, let type = AVAudioSession.InterruptionType(rawValue: typeValue) else {
            return
        }

        switch type {
        case .began:
            // Interruption began, pause audio
            self.pause()

        case .ended:
            if let optionsValue {
                let options = AVAudioSession.InterruptionOptions(rawValue: optionsValue)
                if options.contains(.shouldResume) {
                    // Interruption ended. Resume playback, if appropriate
                    try? self.play()
                }
            }
        @unknown default:
            break
        }
    }

    private func handleAudioRouteChange(reasonValue: UInt?) {
        guard let reasonValue, let reason = AVAudioSession.RouteChangeReason(rawValue: reasonValue) else {
            return
        }
        if reason == .oldDeviceUnavailable {
            // The old device (e.g., headphones) became unavailable
            self.pause()
        }
    }

    /// Loads the original audio and the transcribed notes/pedal for playback from time 0.
    func stage(_ transcription: Transcription) throws {
        pause()

        // Set up the original audio player
        player.stop()
        originalAudioFile = nil
        originalAudioDuration = 0
        let access = SecurityScopedAccess(transcription.audioFileUrl)
        let audioFile: AVAudioFile
        do {
            audioFile = try AVAudioFile(forReading: transcription.audioFileUrl)
        } catch {
            throw AudioManagerError.originalAudioUnreadable(error)
        }
        originalAudioAccess = access
        originalAudioFile = audioFile
        originalAudioDuration = Double(audioFile.length) / audioFile.fileFormat.sampleRate
        // scheduleSegment raises an NSException for a zero frame count (empty audio file)
        if audioFile.length > 0 {
            player.scheduleSegment(audioFile,
                                   startingFrame: AVAudioFramePosition(0),
                                   frameCount: AVAudioFrameCount(audioFile.length),
                                   at: nil)
        }

        // Set up the sequencer from the same MIDI data that is exported
        let data = StandardMidiFile.data(notes: transcription.notes, pedals: transcription.pedals, timeBase: timeBase)
        do {
            try sequencer.load(from: data, options: [])
        } catch {
            midiData = nil
            throw AudioManagerError.midiLoadFailed(error)
        }
        midiData = data
        pedals = StandardMidiFile.mergedPedals(transcription.pedals)
        sequencer.currentPositionInSeconds = 0.0
        sequencer.prepareToPlay()
    }

    func play() throws {
        // The sequencer only emits CC64 at pedal boundaries, so restore the state at the start position.
        applyPedalState(at: sequencer.currentPositionInSeconds)
        try sequencer.start()
        player.play()
    }

    func pause() {
        sequencer.stop()
        player.stop()
        silenceSampler()
    }

    func setPlaybackTime(_ time: TimeInterval) {
        let wasPlaying = sequencer.isPlaying
        sequencer.currentPositionInSeconds = max(0, time)
        // Notes sounding at the old position would otherwise never receive their note-off.
        silenceSampler()
        if wasPlaying {
            applyPedalState(at: time)
        }

        if let audioFile = self.originalAudioFile {
            // scheduleSegment(at: nil) appends after anything already queued, so drop the
            // previously scheduled audio first; otherwise seeking while playing has no effect.
            let wasPlaying = player.isPlaying
            player.stop()

            let requestedFrame = AVAudioFramePosition(audioFile.fileFormat.sampleRate * time)
            let playerStartFrame = min(max(requestedFrame, 0), audioFile.length)
            let remainingFrames = audioFile.length - playerStartFrame
            if remainingFrames > 0 {
                player.scheduleSegment(audioFile,
                                       startingFrame: playerStartFrame,
                                       frameCount: AVAudioFrameCount(remainingFrames),
                                       at: nil)
            }
            if wasPlaying {
                player.play()
            }
        }
    }

    /// Releases the sustain pedal and stops all sounding notes on the sampler.
    private func silenceSampler() {
        let channel: UInt8 = 0
        sampler.sendController(StandardMidiFile.sustainController, withValue: 0, onChannel: channel)
        sampler.sendController(123, withValue: 0, onChannel: channel) // All notes off
        for key in pianoLowestMidiKey..<(pianoLowestMidiKey + pianoKeyCount) {
            sampler.stopNote(UInt8(key), onChannel: channel)
        }
    }

    private func applyPedalState(at time: TimeInterval) {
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
