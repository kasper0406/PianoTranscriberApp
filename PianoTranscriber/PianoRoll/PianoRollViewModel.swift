//
//  PianoRollViewModel.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 12/06/2024.
//

import Foundation

@MainActor
class PianoRollViewModel: ObservableObject {
    
    @Published var pianoRollView: PianoRollView? = nil
    @Published var scene = PianoRollScene()
    
    func show(_ transcription: Transcription, _ audioManager: AudioManager) {
        pianoRollView = PianoRollView(
            transcription: transcription,
            audioManager: audioManager,
            scene: scene)
    }

    func hide() {
        pianoRollView = nil
    }
    
    func pause() {
        pianoRollView?.pause()
    }
}
