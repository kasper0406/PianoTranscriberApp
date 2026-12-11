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
    case pianoUnavailable
    case originalAudioUnreadable(Error)
    case midiLoadFailed(Error)
    case nothingStaged
    case midiExportFailed(Error)

    var errorDescription: String? {
        switch self {
        case .pianoUnavailable: "The piano could not be built."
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
///
/// The graph: the piano (at its engine's 48 kHz, raised to the app's loudness by its voicing's
/// gain) and the original audio (converted to 48 kHz by its player, if it is not at 48 kHz
/// already) go into the main mixer at their own levels; the mixer feeds the output bus
/// (`OutputLimiter.swift`: lookahead peak limiting to -1 dBTP, nothing else), and the bus the
/// output node, which converts to the hardware's rate if that is not 48 kHz: the only resampling
/// after the limiter.
///
/// The transport owns its discontinuities: everything that changes what the sources play
/// (pause, seek, a change of what is heard) happens inside a cut of the output bus, which fades
/// out what it had committed, plays nothing of the sources while they change, and starts afresh;
/// and the two sources start together: the sequencer a little ahead, the original audio at the
/// host time the sequencer reports for the position started from, and the bus's cut ends there.
@MainActor
final class AudioManager: PlaybackEngine {
    /// The rate of the original audio's player, the mixer and the output bus: the piano engine's own.
    let busRate = ModelledPianoUnit.sampleRate
    let timeBase = MidiTimeBase()

    // Audio library instances
    let engine: AVAudioEngine
    /// Plays the sequenced transcription: the modelled piano (`ModelledPiano.swift`), synthesised
    /// live. Its engine is built once, off the main thread, when the first transcription is staged.
    let piano: AVAudioUnitMIDIInstrument
    let pianoUnit: ModelledPianoUnit
    /// Replaced on every `stage`, so a transcription never shares tracks with the previous one.
    ///
    /// Never nil outside `replaceSequencer`: only one sequencer may exist on the engine at a
    /// time. One created while another is alive does not drive the piano (its notes play on a
    /// built-in synthesiser, or it fails to start), so the old one is released first.
    private(set) var sequencer: AVAudioSequencer!
    let player: AVAudioPlayerNode
    /// The output bus: the peak limiter after the mixer, and the transport's cuts.
    let limiter: AVAudioUnitEffect
    let limiterUnit: OutputLimiterUnit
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
    /// Logs the piano's render load every few seconds while playing.
    private var loadMonitor: Task<Void, Never>?
    /// The piano's load since playback started, for the summary on pause.
    private(set) var playLoad = ModelledPianoLoad()
    /// What the output bus did since playback started: its limiting, and the whole graph's load.
    private(set) var playBus = OutputBusStatistics()
    /// The engine is running and the audio session active (see `setup` / `releaseResources`).
    private var isSetUp = false

    init() {
        let busFormat = AVAudioFormat(standardFormatWithSampleRate: busRate, channels: 2)!

        engine = AVAudioEngine()
        (piano, pianoUnit) = ModelledPianoUnit.makeInstrument()
        player = AVAudioPlayerNode()
        (limiter, limiterUnit) = OutputLimiterUnit.makeEffect()

        // Everything at the engine's own rate: the piano is never resampled ahead of the limiter,
        // which would undo its ceiling, and the original audio is converted at most once, by its
        // player (a recording, at 48 kHz, not at all).
        engine.attach(piano)
        engine.connect(piano, to: engine.mainMixerNode, format: busFormat)

        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: busFormat)

        engine.attach(limiter)
        engine.connect(engine.mainMixerNode, to: limiter, format: busFormat)
        engine.connect(limiter, to: engine.outputNode, format: busFormat)

        audioSession = AVAudioSession.sharedInstance()
        observeAudioSession()

        selectAudio(self.audioSelector)
    }

    /// Sets what is heard. While playing, the change is a cut of the output bus: what was heard
    /// fades out, the bus starts afresh (without the gain reduction a loud piano passage needed),
    /// and the new mix fades in. The piano's volume is applied in its unit from the next buffer,
    /// so a loud piano is gone when the cut ends; the original audio's is the mixer's, which ramps
    /// it over about 25 ms (fading the recording in or out, under the bus's ceiling).
    func selectAudio(_ audioSelector: AudioSelector) {
        self.audioSelector = audioSelector
        let (pianoVolume, originalVolume): (Float, Float) = switch audioSelector {
        case .midi: (1.0, 0.0)
        case .original: (0.0, 1.0)
        case .mix: (0.6, 0.6)
        }
        cut(fadeIn: true) {
            pianoUnit.volume = pianoVolume
            player.volume = originalVolume
        }
    }

    /// Whether the original audio is heard: starting it mid-signal needs a fade-in.
    private var originalIsHeard: Bool { audioSelector != .midi }

    /// Runs `change` inside a cut of the output bus (see `OutputLimiterUnit.beginCut()`): from the
    /// next buffer, what the bus had committed fades out over its 3 ms, and nothing the sources
    /// render while they change is played; then the bus plays them again from a fresh start,
    /// faded in if `fadeIn`.
    private func cut(fadeIn: Bool, _ change: () throws -> Void) rethrows {
        limiterUnit.beginCut()
        // A start still waiting for its host time (the sequencer in its lead) keeps waiting.
        defer { limiterUnit.endCut(fadeIn: fadeIn, atHostTime: pendingStart > mach_absolute_time() ? pendingStart : 0) }
        try change()
    }

    /// The host time the last start opens the output bus at (0: none).
    private var pendingStart: UInt64 = 0

    /// Activates the playback audio session and starts the engine. The `.playback` category is
    /// not mixable, so this interrupts other apps' audio: `play()` calls it when the user starts
    /// playback, never staging or opening the player.
    func setup() throws {
        isSetUp = false
        try audioSession.setCategory(.playback, mode: .default)
        try audioSession.setActive(true)
        try engine.start()
        isSetUp = true
        // Whether the output node resamples after the limiter (the hardware is not at 48 kHz).
        let hardwareRate = engine.outputNode.outputFormat(forBus: 0).sampleRate
        let bufferMilliseconds = audioSession.ioBufferDuration * 1000
        let latencyMilliseconds = outputLatency * 1000
        // The running graph's own account of the latency after the piano, for comparison with
        // the roll's compensation (`outputLatency`).
        let presentationMilliseconds = piano.outputPresentationLatency * 1000
        ModelledPianoUnit.logger.notice("""
            Output: hardware \(hardwareRate, format: .fixed(precision: 0)) Hz, bus \(self.busRate, format: .fixed(precision: 0)) Hz, \
            I/O buffer \(bufferMilliseconds, format: .fixed(precision: 1)) ms, \
            latency \(latencyMilliseconds, format: .fixed(precision: 1)) ms with the limiter's lookahead \
            (the graph's presentation latency after the piano: \(presentationMilliseconds, format: .fixed(precision: 1)) ms)
            """)
    }

    /// Runs `setup()` unless it has succeeded since the last `releaseResources()` and the engine
    /// is still running.
    func setupIfNeeded() throws {
        guard !isSetUp || !engine.isRunning else { return }
        try setup()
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
        do {
            try engine.start()
        } catch {
            // Not set up any more: the next Play (or `setupIfNeeded()`) starts it again, or reports why not.
            isSetUp = false
            ModelledPianoUnit.logger.error("The engine did not restart after a configuration change: \(error.localizedDescription, privacy: .public)")
        }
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
                }
            } catch {
                // Playback stays paused, and still resumes when a later interruption ends with
                // permission to; an explicit Play sets up again.
                resumeAfterInterruption = true
                isSetUp = false
                ModelledPianoUnit.logger.error("Audio did not restart after an interruption: \(error.localizedDescription, privacy: .public)")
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
        // Built by the time the user presses Play; `play()` waits for it otherwise.
        pianoUnit.prepareEngine()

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
                // built-in synthesiser rather than on the piano.
                for track in newSequencer.tracks {
                    track.destinationAudioUnit = piano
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
        startedAt = 0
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
        startedAt = 0
    }

    /// Starts both sources from the sequencer's current position, activating the audio session
    /// and starting the engine first if needed (the first play after staging or a release).
    func play() throws {
        if !isSetUp || !engine.isRunning {
            try setup()
        }
        // The piano's engine is built when a transcription is staged (again here only if that
        // failed); if Play comes before it is ready, wait for it (about 0.1 s) rather than start silently.
        pianoUnit.prepareEngine()
        guard pianoUnit.waitForEngine() else { throw AudioManagerError.pianoUnavailable }
        // An explicit play supersedes a pending resume, so a later pause by the user sticks.
        resumeAfterInterruption = false
        // pause() drops the scheduled original audio, so schedule it from the current position again.
        // Nothing has been staged since launch.
        guard let sequencer else { return }
        let position = playbackPosition
        let from = sequencerStart(for: position)
        limiterUnit.beginCut()
        // The sequencer only emits CC64 at pedal boundaries, so restore the state where it starts.
        applyPedalState(at: from)
        try startSources(sequencer, at: position, from: from)
        isPlaying = true
        startLoadMonitor()
    }

    /// Where the sequencer starts for a start at `time`: when the original audio is aligned to the
    /// piano, a little ahead of it (four I/O cycles and 10 ms, 50 ms at a 10 ms buffer), so that
    /// once the sequencer is running there is still time to schedule the recording to start
    /// exactly where the sequencer reaches `time`. What the sequencer plays before is not heard:
    /// the output bus's cut lasts until then. (From the start of the piece there is nothing ahead,
    /// and the two start a cycle or two in, about 25 ms.)
    private func sequencerStart(for time: TimeInterval) -> TimeInterval {
        guard originalAudioFile != nil, !engine.isInManualRenderingMode else { return time }
        return max(0, time - (4 * audioSession.ioBufferDuration + 0.01))
    }

    /// Starts both sources so that `time` is heard from both at once, the sequencer from `from`
    /// (`sequencerStart(for: time)`, whose pedal the caller has restored), and ends the output
    /// bus's cut the caller began.
    ///
    /// The sequencer starts; once it has rendered (a render cycle or two), it knows the host time
    /// at which it reaches `time`, and the original audio is scheduled to start then, from `time`
    /// in the recording, given to the player as the matching frame of its render timeline. The
    /// cut ends at that host time, on its frame, faded in. If that time has already passed (no
    /// lead: the start of the piece), the recording starts a little later from the matching place,
    /// and when it is heard the bus opens there too, so that the first 20-30 ms are not heard; the
    /// piano alone is heard from its first beat. This blocks the caller for that cycle or two (about 20 ms at a 10 ms I/O buffer; at
    /// most 0.4 s, after which the sources start unaligned). Rendering offline, host time means
    /// nothing: both start with the next render, from `time`.
    private func startSources(_ sequencer: AVAudioSequencer, at time: TimeInterval, from: TimeInterval) throws {
        lastStartAlignment = nil
        pendingStart = 0
        startedAt = time
        guard originalAudioFile != nil, !engine.isInManualRenderingMode else {
            scheduleOriginalAudio(from: time)
            limiterUnit.endCut(fadeIn: originalIsHeard)
            try sequencer.start()
            player.play()
            return
        }
        let heard = originalIsHeard
        // The piano alone, with no lead to hide: heard from its first beat, as it renders.
        let openNow = !heard && from == time
        if openNow { limiterUnit.endCut(fadeIn: false) }
        var liveAt: UInt64 = 0
        defer {
            if !openNow { limiterUnit.endCut(fadeIn: true, atHostTime: liveAt) }
            pendingStart = liveAt
        }
        sequencer.currentPositionInSeconds = from
        player.stop()
        // A player that has never rendered has no timeline to start on by sample time: it plays
        // nothing for a cycle or two while the sequencer starts (and the bus is in its cut).
        let unrendered = player.lastRenderTime == nil
        if unrendered { player.play() }
        let firstBeat = sequencer.currentPositionInBeats
        let beat = sequencer.beats(forSeconds: time)
        try sequencer.start()
        guard let target = hostTime(of: beat, startedAt: firstBeat, on: sequencer) else {
            ModelledPianoUnit.logger.error("The sequencer gave no host time for its start: the original audio starts unaligned")
            player.stop()
            scheduleOriginalAudio(from: sequencer.currentPositionInSeconds)
            player.play()
            return
        }
        if unrendered {
            let deadline = Date().addingTimeInterval(0.2)
            while player.lastRenderTime == nil, Date() < deadline { usleep(500) }
            player.stop()
        }
        // No earlier than two I/O cycles and a little from now, so that the player can still start
        // there: later than `target` only without a lead (from the start of the piece) or if this
        // thread was held up for longer than the lead.
        let now = mach_absolute_time()
        let ahead = UInt64((2 * audioSession.ioBufferDuration + 0.005) / Self.secondsPerTick)
        let start = max(target, now + ahead)
        scheduleOriginalAudio(from: time + Double(start - target) * Self.secondsPerTick)
        // As a sample time of the player's node, from its last render: a start given as a host
        // time (or on a player that has not rendered) was measured to begin 330 to 380 frames late,
        // one given as a sample time begins on its frame.
        if let render = player.lastRenderTime, render.isSampleTimeValid, render.isHostTimeValid {
            let frames = (Double(start) - Double(render.hostTime)) * Self.secondsPerTick * render.sampleRate
            player.play(at: AVAudioTime(sampleTime: render.sampleTime + AVAudioFramePosition(frames.rounded()), atRate: render.sampleRate))
        } else {
            player.play(at: AVAudioTime(hostTime: start))
        }
        // Heard from the recording's start; the piano alone from the position, wherever the
        // (silent) recording starts.
        liveAt = heard ? start : target
        lastStartAlignment = (target, start)
    }

    /// The host time at which `sequencer`, just started from `firstBeat`, plays `beat`: once it
    /// has rendered (its position has moved), at most 0.2 s from now; nil if it has not by then.
    private func hostTime(of beat: AVMusicTimeStamp, startedAt firstBeat: AVMusicTimeStamp, on sequencer: AVAudioSequencer) -> UInt64? {
        let deadline = Date().addingTimeInterval(0.2)
        while Date() < deadline {
            if sequencer.currentPositionInBeats != firstBeat {
                var error: NSError?
                let time = sequencer.hostTime(forBeats: beat, error: &error)
                if error == nil, time != 0 { return time }
            }
            usleep(500)
        }
        return nil
    }

    /// The host times at which the sequencer reaches the position started from and at which the
    /// original audio starts, at the last aligned start (for tests; nil when the last start was
    /// not aligned).
    private(set) var lastStartAlignment: (sequencer: UInt64, original: UInt64)?

    /// Seconds per `mach_absolute_time` tick.
    private static let secondsPerTick: Double = {
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        return Double(timebase.numer) / Double(timebase.denom) * 1e-9
    }()

    func pause() {
        cut(fadeIn: false) {
            sequencer?.stop()
            player.stop()
            silencePiano()
        }
        if isPlaying {
            stopLoadMonitor()
        }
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
    /// (the sequencer runs in every audio mode; only the piano's volume changes). While the
    /// sequencer runs through the lead ahead of where playback started (`sequencerStart(for:)`),
    /// which is not heard, the position is where playback started.
    var playbackPosition: TimeInterval {
        max(sequencer?.currentPositionInSeconds ?? 0, startedAt)
    }

    /// Where playback last started or was moved to (the floor of `playbackPosition`).
    private var startedAt: TimeInterval = 0

    /// Output latency of the current route plus the output bus's lookahead (148 frames, 3.08 ms);
    /// the roll shows what is being heard, not what is rendered. (The piano also starts a note up
    /// to 127 frames after its frame, at the engine's next 128-frame block: a variable 0-2.6 ms
    /// that no constant can take off.)
    var outputLatency: TimeInterval {
        isSetUp ? audioSession.outputLatency + limiterUnit.latency : 0
    }

    /// Moves both sources to `time`. While playing, inside a cut of the output bus: both stop,
    /// move and restart together, and nothing of the old position (the piano's strings, the
    /// recording's last buffers) is heard after the new one starts.
    func setPlaybackTime(_ time: TimeInterval) {
        guard let sequencer else { return }
        let wasPlaying = sequencer.isPlaying
        let wasPlayerPlaying = player.isPlaying
        let time = max(0, time)
        startedAt = time
        let from = wasPlaying ? sequencerStart(for: time) : time
        limiterUnit.beginCut()
        sequencer.stop()
        sequencer.currentPositionInSeconds = time
        // Notes sounding at the old position would otherwise never receive their note-off. The
        // new position's pedal (where the sequencer starts) goes in the same request, so no buffer
        // plays between the two.
        pianoUnit.allOff(thenSustain: wasPlaying ? pedalPosition(at: from) : nil)
        if wasPlaying {
            do {
                try startSources(sequencer, at: time, from: from)
            } catch {
                ModelledPianoUnit.logger.error("Playback did not restart after a seek: \(error.localizedDescription, privacy: .public)")
                pauseForSystem()
            }
        } else {
            scheduleOriginalAudio(from: time)
            limiterUnit.endCut(fadeIn: wasPlayerPlaying && originalIsHeard)
            if wasPlayerPlaying {
                // The original audio alone (no sequencer running).
                player.play()
            }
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

    /// Releases the sustain pedal and silences every string of the piano: applied before the
    /// next buffer's MIDI, so also when the engine is stopped now (then when it next renders).
    private func silencePiano() {
        pianoUnit.allOff()
    }

    private func applyPedalState(at time: TimeInterval) {
        pianoUnit.setSustain(pedalPosition(at: time))
    }

    private func pedalPosition(at time: TimeInterval) -> Float {
        pedals.contains { $0.contains(time) } ? 1 : 0
    }

    // MARK: - Render load

    /// Logs the render load about every 2 s while playing (`os.Logger`, category "Emulator"), and
    /// a summary for the whole run when it pauses: the piano's own, and the whole graph's as the
    /// output bus measures it (from the start of its render, which pulls everything, to its end).
    private func startLoadMonitor() {
        loadMonitor?.cancel()
        _ = pianoUnit.takeLoad()
        _ = limiterUnit.takeStatistics()
        playLoad = ModelledPianoLoad()
        playBus = OutputBusStatistics()
        loadMonitor = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                guard !Task.isCancelled, let self else { return }
                let load = self.pianoUnit.takeLoad()
                let bus = self.limiterUnit.takeStatistics()
                self.playLoad.merge(load)
                self.playBus.merge(bus)
                Self.log(load, bus, as: "Render load")
            }
        }
    }

    private func stopLoadMonitor() {
        loadMonitor?.cancel()
        loadMonitor = nil
        playLoad.merge(pianoUnit.takeLoad())
        playBus.merge(limiterUnit.takeStatistics())
        Self.log(playLoad, playBus, as: "Render load, run")
    }

    private static func log(_ load: ModelledPianoLoad, _ bus: OutputBusStatistics, as label: String) {
        ModelledPianoUnit.logger.notice("""
            \(label, privacy: .public): graph average \(bus.averageLoad * 100, format: .fixed(precision: 1)) %, \
            peak \(bus.peakLoad * 100, format: .fixed(precision: 1)) %, \(bus.overruns) overruns in \(bus.buffers) buffers \
            of up to \(bus.bufferFrames) frames (\(bus.audioSeconds, format: .fixed(precision: 1)) s); piano average \
            \(load.averageLoad * 100, format: .fixed(precision: 1)) %, peak \(load.peakLoad * 100, format: .fixed(precision: 1)) %, \
            peak \(load.peakVoices) voices, \(load.overruns) overruns; limiter: at most \
            \(bus.maximumReductionDB, format: .fixed(precision: 2)) dB, on \
            \(bus.limitedShare * 100, format: .fixed(precision: 1)) % of \(bus.frames) frames
            """)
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
