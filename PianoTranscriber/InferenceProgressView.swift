//
//  InferenceProgressView.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 27/05/2024.
//

import SwiftUI

enum InferenceProgress {
    case notRunning
    case loadingAudio
    case inferring(Double)
    case stiching
    case eventizing
}

/// The transcribing screen's line of text for the current stage, cross-faded as it changes, with
/// a plain progress bar under Reduce Motion (where the cat stays still).
struct TranscribingStatus: View {
    let stage: ProcessingStage
    let progress: Double

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 16) {
            ZStack {
                Text(line)
                    .id(stage)
                    .transition(.opacity)
            }
            .font(.title3.weight(.semibold))
            .multilineTextAlignment(.center)
            .animation(.easeInOut(duration: 0.25), value: stage)

            if reduceMotion {
                ProgressView(value: stage == .listening ? 0 : progress)
                    .frame(maxWidth: 260)
            }
        }
        // The cat carries the stage and percentage for VoiceOver.
        .accessibilityHidden(true)
    }

    private var line: LocalizedStringKey {
        switch stage {
        case .listening: "Listening…"
        case .thinking: "Working out the notes…"
        case .writing: "Writing them down…"
        case .done: "Done"
        }
    }
}
