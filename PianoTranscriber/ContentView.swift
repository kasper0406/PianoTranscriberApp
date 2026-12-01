//
//  ContentView.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import SwiftUI
import UniformTypeIdentifiers

struct MidiExportState: Equatable {
    var isShowing: Bool
    var url: URL?
}

struct ContentView: View {
    @State private var transcriber = TranscriptionController()
    @State private var audioManager = AudioManager()

    @State private var inferenceResult: Transcription?
    @State private var transcriptionTask: Task<Void, Never>?
    @State private var isFilePickerShowing = false;

    @State private var midiExportState = MidiExportState(isShowing: false);
    @State private var errorMessage: String?

    @StateObject private var pianoRollModel = PianoRollViewModel()

    var body: some View {
        let showInferenceProgress = transcriber.isRunning

        ZStack {
            VStack {
                HStack {
                    exportMidiButton()
                    Spacer()
                    loadFileButtonIfFilePresent()
                }

                if let pianoRollView = pianoRollModel.pianoRollView, let inferenceResult {
                    let filename = inferenceResult.audioFileUrl.deletingPathExtension().lastPathComponent
                    Text("\(filename)")
                        .font(.title)
                        .padding()

                    pianoRollView
                } else {
                    VStack {
                        Image("SmileWithEars")
                            .resizable()
                            .scaledToFit()
                            .padding()
                        loadFileButton() {
                            Text("Pick Piano Audio File")
                        }.padding()
                    }
                }
            }
            .padding()

            if showInferenceProgress {
                InferenceProgressView(progress: transcriber.progress) {
                    transcriptionTask?.cancel()
                }
                .transition(.opacity)
            }
        }
        .animation(.easeInOut, value: showInferenceProgress)
        .alert(
            "Something went wrong",
            isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }),
            actions: { Button("OK") {} },
            message: { Text(errorMessage ?? "") }
        )
        .onAppear() {
            do {
                try MidiDecoder.checkAPIVersion()
                try audioManager.setup()
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func exportMidiButton() -> some View {
        return Group {
            if let inferenceResult {
                Button(action: {
                    pianoRollModel.pause()

                    let fileName = inferenceResult.audioFileUrl.deletingPathExtension().lastPathComponent
                    do {
                        let midiFile = try audioManager.exportMidiFile(fileName)
                        midiExportState = MidiExportState(isShowing: true, url: midiFile)
                    } catch {
                        errorMessage = error.localizedDescription
                    }
                }) {
                    Image(systemName: "square.and.arrow.up")
                    Text("Export Midi")
                }.sheet(isPresented: $midiExportState.isShowing, onDismiss: {
                    if let midiFileUrl = midiExportState.url {
                        try? FileManager.default.removeItem(at: midiFileUrl)
                        midiExportState = MidiExportState(isShowing: false)
                    }
                }) {
                    if let midiFileUrl = midiExportState.url {
                        FileExporterViewController(
                            items: [midiFileUrl]
                        )
                    }
                }
                // HACK: Ensure the view depends on midiExportState to make rendering of the sheet work correctly
                // https://stackoverflow.com/questions/77169389/swiftui-bound-state-variable-not-updated-when-showing-sheet
                .onChange(of: midiExportState) { }
            }
        }
    }

    private func loadFileButtonIfFilePresent() -> some View {
        return Group {
            if inferenceResult != nil {
                loadFileButton() {
                    Text("New piano file")
                    Image(systemName: "plus")
                }
            }
        }
    }

    private func loadFileButton(@ViewBuilder label: () -> some View) -> some View {
        return Button(action: {
            pianoRollModel.pause()
            isFilePickerShowing = true
        }, label: label).fileImporter(
            isPresented: $isFilePickerShowing,
            allowedContentTypes: [.audio],
            onCompletion: { pickedFile in
                switch pickedFile {
                case .success(let audioFileUrl):
                    transcribe(audioFileUrl)
                case .failure(let error):
                    errorMessage = error.localizedDescription
                }
            })
    }

    private func transcribe(_ audioFileUrl: URL) {
        transcriptionTask?.cancel()
        transcriptionTask = Task {
            do {
                let transcription = try await transcriber.transcribe(audioFileUrl)
                // Cancelled (or superseded) after the engine finished: don't publish the result.
                try Task.checkCancellation()
                inferenceResult = transcription
                pianoRollModel.show(transcription, audioManager)
            } catch is CancellationError {
                // The user cancelled; keep whatever was shown before.
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }
}
