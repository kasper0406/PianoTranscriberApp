//
//  PlayerView.swift
//  PianoTranscriber
//

import SwiftData
import SwiftUI

/// The detail screen of a saved transcription: the piano roll with its transport controls.
///
/// Ownership: the app-wide `AudioManager` is shared by all players (one engine, one set of piano
/// samples, one audio session); each player owns its `PianoRollScene`, which stages the
/// transcription on the shared manager and registers itself as the manager's transport.
/// Leaving the screen stops playback and releases the audio engine and session.
struct PlayerView: View {
    let record: TranscriptionRecord
    let library: TranscriptionLibrary
    let audioManager: AudioManager

    @StateObject private var scene = PianoRollScene()
    @State private var transcription: Transcription?
    @State private var loadError: String?
    @State private var playbackError: String?
    @State private var renaming: TranscriptionRecord?
    @Environment(\.colorScheme) private var colorScheme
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
                PianoRollView(transcription: transcription, audioManager: audioManager, scene: scene)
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
                scene.pause()
                audioManager.releaseResources()
                dismiss()
            }
        }
        .onChange(of: colorScheme, initial: true) {
            scene.backgroundColor = UIColor.systemBackground.resolvedColor(
                with: UITraitCollection(userInterfaceStyle: colorScheme == .dark ? .dark : .light)
            )
        }
        .onAppear {
            restageIfReleased()
        }
        .onDisappear {
            scene.pause()
            audioManager.releaseResources()
        }
    }

    /// Coming back to a player whose audio was released (e.g. after a cover was shown over it).
    private func restageIfReleased() {
        guard let transcription, audioManager.originalAudioFile == nil else { return }
        do {
            try audioManager.setupIfNeeded()
            try scene.setup(transcription, audioManager)
        } catch {
            playbackError = error.localizedDescription
        }
    }

    private func load() async {
        guard transcription == nil, loadError == nil else { return }
        do {
            try audioManager.setupIfNeeded()
        } catch {
            playbackError = error.localizedDescription
        }
        do {
            transcription = try await library.transcription(for: record)
        } catch {
            loadError = error.localizedDescription
        }
    }
}
