//
//  PlayerView.swift
//  PianoTranscriber
//

import SwiftData
import SwiftUI

/// The detail screen of a saved transcription: the piano roll with its transport controls.
///
/// Ownership: the app-wide `AudioManager` is shared by all players (one engine, one set of piano
/// samples, one audio session); each player owns its `RollPlayback`, which stages the
/// transcription on the shared manager and registers itself as the manager's transport.
/// Opening the screen only stages: the audio session is activated and the engine started by the
/// first Play, so merely looking at a transcription does not interrupt other apps' audio.
/// Leaving the screen stops playback and releases the audio engine and session.
struct PlayerView: View {
    let record: TranscriptionRecord
    let library: TranscriptionLibrary
    let audioManager: AudioManager

    @State private var playback = RollPlayback()
    @State private var transcription: Transcription?
    /// The events bytes `transcription` was decoded from (what saved score data is keyed by).
    @State private var loadedEvents: Data?
    @State private var isOpeningSheet = false
    @State private var loadError: String?
    @State private var playbackError: String?
    @State private var renaming: TranscriptionRecord?
    @State private var showsSheetMusic = false
    @State private var bars = RollBarsSource()
    @AppStorage(RollBarsSource.visibilityKey) private var showsBarLines = true
    @AppStorage(RollDesignID.storageKey) private var storedDesign: RollDesignID = .default
    @Environment(\.dismiss) private var dismiss

    /// False once the record has been deleted (e.g. a swipe-delete racing the push to this
    /// screen); a deleted SwiftData model must not be read.
    private var isRecordAvailable: Bool {
        !record.isDeleted && record.modelContext != nil
    }

    var body: some View {
        if isRecordAvailable {
            content
        } else {
            // Shown only for the moment it takes to pop.
            Color.clear
                .onAppear { dismiss() }
        }
    }

    private var content: some View {
        Group {
            if let transcription {
                PianoRollView(transcription: transcription, title: record.title, audioManager: audioManager, playback: playback,
                              bars: bars)
            } else if let loadError {
                ContentUnavailableView("Can't Open Transcription", systemImage: "exclamationmark.triangle", description: Text(loadError))
            } else {
                ProgressView()
            }
        }
        .navigationTitle(record.title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    Task { await openSheetMusic() }
                } label: {
                    Label("Sheet Music", systemImage: "music.note.list")
                }
                .disabled((transcription?.notes.isEmpty ?? true) || isOpeningSheet)
                ShareLink(item: MidiExport(record: record), preview: SharePreview(record.title)) {
                    Label("Share MIDI", systemImage: "square.and.arrow.up")
                }
                Button {
                    renaming = record
                } label: {
                    Label("Rename", systemImage: "pencil")
                }
            }
        }
        .renameAlert(for: $renaming, library: library)
        .navigationDestination(isPresented: $showsSheetMusic) {
            if let transcription {
                SheetMusicView(transcription: transcription,
                               noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd),
                               title: record.title, storedCorrections: record.scoreCorrections) { corrections in
                    try library.saveScoreCorrections(corrections, for: record)
                }
            }
        }
        .alert(
            "Playback Unavailable",
            isPresented: Binding(get: { playbackError != nil }, set: { if !$0 { playbackError = nil } }),
            actions: { Button("OK") {} },
            message: { Text(playbackError ?? "") }
        )
        .task {
            await load()
        }
        // The bars for the roll, while it shows them: again on coming back (a correction made in
        // the sheet changes them). Leaving the roll (the sheet pushed, the player closed) cancels it.
        .task(id: barsTaskID) {
            await updateBars()
        }
        .onReceive(NotificationCenter.default.publisher(for: ModelContext.didSave)) { _ in
            if !isRecordAvailable {
                playback.pause()
                audioManager.releaseResources()
                dismiss()
            }
        }
        // Keep the screen on while the roll is playing; the system's auto-lock applies again as
        // soon as playback pauses or ends.
        .onChange(of: playback.isPlaying, initial: true) { _, isPlaying in
            UIApplication.shared.isIdleTimerDisabled = isPlaying
        }
        .onAppear {
            restageIfReleased()
        }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            playback.pause()
            audioManager.releaseResources()
        }
    }

    /// Coming back to a player whose audio was released (e.g. after a cover was shown over it).
    /// The roll keeps its position.
    private func restageIfReleased() {
        guard let transcription, audioManager.originalAudioFile == nil else { return }
        let position = playback.position
        do {
            try playback.load(transcription, on: audioManager)
            playback.seek(to: position)
        } catch {
            playbackError = error.localizedDescription
        }
    }

    /// Opens the sheet after handing the scorer the saved beat tracker output (a few ms), so its
    /// first score skips that network. Not while the roll is scoring: the sheet then waits for
    /// the engine anyway, and the tap should not.
    private func openSheetMusic() async {
        guard !isOpeningSheet else { return }
        if let transcription, let loadedEvents, isRecordAvailable, !bars.isScoring {
            isOpeningSheet = true
            await RollBarsSource.prepareSheet(transcription: transcription, eventsData: loadedEvents,
                                              storedBeats: record.scorerBeats)
            isOpeningSheet = false
        }
        guard isRecordAvailable else { return }
        showsSheetMusic = true
    }

    private struct BarsTaskID: Equatable {
        var transcription: UUID?
        var corrections: Data?
        var isShown: Bool
    }

    private var barsTaskID: BarsTaskID {
        let shown = showsBarLines && RollDesignID.resolved(storedDesign).showsBarLines && !(transcription?.notes.isEmpty ?? true)
        return BarsTaskID(transcription: transcription?.id, corrections: isRecordAvailable ? record.scoreCorrections : nil,
                          isShown: shown)
    }

    private func updateBars() async {
        guard barsTaskID.isShown, let transcription, let loadedEvents, isRecordAvailable else { return }
        let request = RollBarsSource.Request(transcription: transcription, title: record.title, eventsData: loadedEvents,
                                             corrections: record.scoreCorrections, storedBars: record.scoreBars)
        let record = record
        let library = library
        await bars.update(request, storage: RollBarsSource.Storage(
            loadBeats: { record.isDeleted || record.modelContext == nil ? nil : record.scorerBeats },
            saveBars: { try? library.saveScoreBars($0, for: record) },
            saveBeats: { try? library.saveScorerBeats($0, for: record) }))
    }

    private func load() async {
        guard transcription == nil, loadError == nil else { return }
        do {
            let events = record.eventsData
            transcription = try await library.transcription(for: record)
            loadedEvents = events
            #if DEBUG
            if DebugLaunchOptions.consumeOpenSheetMusic() {
                await openSheetMusic()
            }
            #endif
        } catch {
            loadError = error.localizedDescription
        }
    }
}
