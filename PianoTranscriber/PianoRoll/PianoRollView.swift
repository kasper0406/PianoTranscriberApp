//
//  PianoRollView.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 28/05/2024.
//

import SwiftUI
import SpriteKit

struct PianoRollView: View {
    
    let transcription: Transcription
    let audioManager: AudioManager
    @ObservedObject var scene: PianoRollScene
    
    // TODO: Consider if I can get rid of this
    @State var audioSelect: AudioSelector
    @State private var setupErrorMessage: String?
    /// The transcription currently staged on the scene, so re-appearing does not restage it.
    @State private var stagedTranscriptionID: UUID?
    
    init(transcription: Transcription, audioManager: AudioManager, scene: PianoRollScene) {
        self.transcription = transcription
        self.audioManager = audioManager
        self.scene = scene
        // The audio manager is shared between players, so start from its current selection.
        _audioSelect = State(initialValue: audioManager.audioSelector)
    }

    @State var _wasPlaying = false
    private func userChangingTimeAction(_ isEditing: Bool) {
        if isEditing {
            self._wasPlaying = self.scene.isPlaying
            self.scene.pause()
        }
        if !isEditing {
            if _wasPlaying {
                self.scene.play()
            }
        }
    }
    
    var body: some View {
        VStack {
            GeometryReader { geo in
                SpriteView(scene: scene)
                    .frame(width: geo.size.width, height: geo.size.height)
                    .onChange(of: transcription.id) { setupScene(size: geo.size) }
                    .onAppear {
                        setupScene(size: geo.size)
                    }
            }
            
            // The piano roll runs edge to edge; the controls keep a comfortable margin.
            VStack(spacing: 8) {
            HStack {
                Text("\(formatTime(time: 0))")  // Start time
                    .accessibilityHidden(true)
                Spacer()
                Text("\(formatTime(time: self.scene.playbackTime))")  // Current time
                    .accessibilityLabel("Elapsed")
                    .accessibilityValue(formatTime(time: self.scene.playbackTime))
                Spacer()
                Text("\(formatTime(time: self.scene.duration))")  // End time
                    .accessibilityLabel("Duration")
                    .accessibilityValue(formatTime(time: self.scene.duration))
            }
            .monospacedDigit()
            Slider(
                value: Binding(
                    get: {
                        self.scene.playbackTime
                    },
                    set: {(newValue) in
                        self.scene.setEventsOnlyPlaybackTime(newValue)
                    }
                ),
                in: 0...self.scene.duration,
                onEditingChanged: userChangingTimeAction
            )
            .accessibilityLabel("Playback position")
            
            HStack(spacing: 16) {
                Button(action: {
                    scene.setPlaybackTime(0.0)
                }) {
                    Image(systemName: "backward.end")
                }
                .disabled(scene.playbackTime == 0.0)
                .accessibilityLabel("Back to start")

                Button(action: {
                    if scene.isPlaying {
                        scene.pause()
                    } else {
                        scene.play()
                    }
                }) {
                    if scene.isPlaying {
                        Image(systemName: "pause")
                    } else {
                        Image(systemName: "play")
                    }
                }
                .accessibilityLabel(scene.isPlaying ? "Pause" : "Play")
                
                Picker("Audio", selection: $audioSelect) {
                    Text("Midi").tag(AudioSelector.midi)
                    Text("Original").tag(AudioSelector.original)
                    Text("Mix").tag(AudioSelector.mix)
                }
                .pickerStyle(.segmented)
                .onChange(of: audioSelect) {
                    self.audioManager.selectAudio(audioSelect)
                }
            }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
        }
        .alert(
            "Playback unavailable",
            isPresented: Binding(get: { setupErrorMessage != nil }, set: { if !$0 { setupErrorMessage = nil } }),
            actions: { Button("OK") {} },
            message: { Text(setupErrorMessage ?? "") }
        )
    }
    
    private func formatTime(time: TimeInterval) -> String {
        let minutes = Int(time) / 60
        let seconds = Int(time) % 60
        return String(format: "%02d:%02d", minutes, seconds)
    }
    
    private func setupScene(size: CGSize) {
        guard stagedTranscriptionID != transcription.id else { return }
        stagedTranscriptionID = transcription.id
        scene.size = size
        do {
            try scene.setup(transcription, audioManager)
        } catch {
            setupErrorMessage = error.localizedDescription
        }
    }
}
