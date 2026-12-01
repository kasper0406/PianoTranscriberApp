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

struct InferenceProgressView: View {
    let progress: InferenceProgress
    var onCancel: (() -> Void)? = nil

    var body: some View {
        VStack {
            Spacer()
            catImage
                .resizable()
                .scaledToFit()
                .frame(maxWidth: 480)
                .padding()
                .accessibilityElement()
                .accessibilityLabel("Transcribing")
                .accessibilityValue(accessibilityProgress)
            if let onCancel {
                Button("Cancel", action: onCancel)
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                    .padding()
            }
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(UIColor.systemBackground))
        .edgesIgnoringSafeArea(.all)
    }

    private var catImage: Image {
        switch progress {
        case .loadingAudio:
            Image("SmileNoEars")
        case .inferring(let percentage):
            Image("CatInfer_\(Self.inferenceFrame(percentage))_\(Self.inferenceFrameCount)")
        case .notRunning, .stiching, .eventizing:
            // .notRunning: copying the file before, or saving after, the model runs.
            Image("SmileWithEars")
        }
    }

    private static let inferenceFrameCount = 13

    private static func inferenceFrame(_ percentage: Double) -> Int {
        min(max(Int(round(percentage * Double(inferenceFrameCount))), 0), inferenceFrameCount)
    }

    private var accessibilityProgress: Text {
        switch progress {
        case .inferring(let percentage):
            Text(min(max(percentage, 0), 1), format: .percent.precision(.fractionLength(0)))
        case .eventizing, .stiching:
            Text("Finishing")
        case .loadingAudio, .notRunning:
            Text("Preparing")
        }
    }
}

/// The transcribing screen presented from the library while an import runs; failures are
/// reported in an alert from here, and acknowledging it closes the screen.
struct TranscribingView: View {
    let importer: ImportController

    var body: some View {
        InferenceProgressView(progress: importer.transcriber.progress) {
            importer.cancel()
        }
        .alert(
            "Transcription Failed",
            isPresented: Binding(
                get: { importer.failureMessage != nil },
                set: { if !$0 { importer.failureMessage = nil } }
            ),
            actions: { Button("OK") {} },
            message: { Text(importer.failureMessage ?? "") }
        )
    }
}
