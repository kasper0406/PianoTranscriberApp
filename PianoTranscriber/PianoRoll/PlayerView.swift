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
    @State private var loadError: String?
    @State private var playbackError: String?
    @State private var renaming: TranscriptionRecord?
    @State private var showsSheetMusic = false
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
                PianoRollView(transcription: transcription, title: record.title, audioManager: audioManager, playback: playback)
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
                    showsSheetMusic = true
                } label: {
                    Label("Sheet Music", systemImage: "music.note.list")
                }
                .disabled(transcription?.notes.isEmpty ?? true)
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
                SheetMusicView(transcription: transcription, title: record.title,
                               storedCorrections: record.scoreCorrections) { corrections in
                    do {
                        try library.saveScoreCorrections(corrections, for: record)
                    } catch {
                        playbackError = error.localizedDescription
                    }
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

    private func load() async {
        guard transcription == nil, loadError == nil else { return }
        do {
            transcription = try await library.transcription(for: record)
            #if DEBUG
            if DebugLaunchOptions.consumeOpenSheetMusic() {
                showsSheetMusic = true
            }
            #endif
        } catch {
            loadError = error.localizedDescription
        }
    }
}
