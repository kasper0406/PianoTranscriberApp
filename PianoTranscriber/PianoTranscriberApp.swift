//
//  PianoTranscriberApp.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import AVFAudio
import SwiftData
import SwiftUI

@main
struct PianoTranscriberApp: App {
    @UIApplicationDelegateAdaptor private var appDelegate: AppDelegate
    /// Everything the app needs to run, or the reason it cannot.
    private let launch: Result<Services, StartupFailure>

    @MainActor
    private struct Services {
        let container: ModelContainer
        let library: TranscriptionLibrary
        let importer: ImportController
        let recorder: RecordingController
        /// Shared by every player screen; see `AudioManager`.
        let audioManager: AudioManager
        let commands: AppCommandCenter
        let startupError: String?
    }

    private struct StartupFailure: Error {
        let message: String
    }

    init() {
        launch = Self.makeServices()
        appDelegate.setCommands(try? launch.get().commands)
        MidiExport.removeTemporaryFiles()
        DroppedAudio.removeTemporaryFiles()
    }

    var body: some Scene {
        WindowGroup {
            switch launch {
            case .success(let services):
                LibraryView(
                    library: services.library,
                    importer: services.importer,
                    recorder: services.recorder,
                    audioManager: services.audioManager,
                    commands: services.commands,
                    startupError: services.startupError
                )
                .modelContainer(services.container)
            case .failure(let failure):
                StartupFailureView(message: failure.message)
            }
        }
        .commands { AppCommands(center: try? launch.get().commands) }
    }

    /// Opens the persistent store together with its audio folder. If either fails, falls back to
    /// an in-memory store together with its own temporary audio folder, so records and their
    /// audio always live and die together. Never crashes.
    @MainActor
    private static func makeServices() -> Result<Services, StartupFailure> {
        let persistentError: Error
        #if DEBUG
        if DebugLaunchOptions.usesEmptyLibrary || DebugLaunchOptions.usesSampleLibrary {
            do {
                let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
                let audioDirectory = FileManager.default.temporaryDirectory
                    .appending(path: "DebugAudio-\(UUID().uuidString)", directoryHint: .isDirectory)
                let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audioDirectory)
                if DebugLaunchOptions.usesSampleLibrary { try DebugLaunchOptions.addSampleTranscription(to: library) }
                return .success(services(container: container, library: library, startupError: nil))
            } catch {
                return .failure(StartupFailure(message: error.localizedDescription))
            }
        }
        #endif
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self)
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: TranscriptionLibrary.defaultAudioDirectory())
            // No import or recording can be running yet, so anything unreferenced is a leftover
            // (an abandoned recording that can still be read is recovered instead). Recordings
            // that are saved but not transcribed are left for the user to transcribe.
            _ = try? library.removeOrphanedAudioFiles()
            return .success(services(container: container, library: library, startupError: nil))
        } catch {
            persistentError = error
        }

        let message = String(localized: "Saved transcriptions could not be opened, and new ones won't be kept after the app closes. (\(persistentError.localizedDescription))")
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
            let audioDirectory = FileManager.default.temporaryDirectory
                .appending(path: "DisposableAudio-\(UUID().uuidString)", directoryHint: .isDirectory)
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audioDirectory)
            return .success(services(container: container, library: library, startupError: message))
        } catch {
            return .failure(StartupFailure(message: message + " " + error.localizedDescription))
        }
    }

    @MainActor
    private static func services(container: ModelContainer, library: TranscriptionLibrary, startupError: String?) -> Services {
        let importer = ImportController(library: library)
        importer.removeStaleInboxFiles()
        let audioManager = AudioManager()
        let recorder = RecordingController(
            recorder: SystemAudioRecorder(),
            library: library,
            // The player is closed while recording (the library is showing), but make sure its
            // engine and session are released before the session is reconfigured.
            releasePlayback: { audioManager.releaseResources() },
            handOff: { record in importer.transcribe(record) }
        )
        return Services(container: container, library: library, importer: importer, recorder: recorder, audioManager: audioManager,
                        commands: AppCommandCenter(importer: importer, recorder: recorder), startupError: startupError)
    }
}

/// Shown when no library can be opened at all; the launch screen fades into it.
private struct StartupFailureView: View {
    let message: String

    @State private var isLaunching = true

    var body: some View {
        ContentUnavailableView(
            "Can't Open the Library",
            systemImage: "exclamationmark.triangle",
            description: Text(message)
        )
        .overlay {
            if isLaunching {
                LaunchCurtain(destination: nil, isReady: true) {
                    isLaunching = false
                }
            }
        }
    }
}

#if DEBUG
extension DebugLaunchOptions {
    /// `-PTEmptyLibrary YES` starts with an empty in-memory library (the saved one is untouched),
    /// to look at the empty state.
    static var usesEmptyLibrary: Bool {
        UserDefaults.standard.bool(forKey: "PTEmptyLibrary")
    }

    /// `-PTSampleLibrary YES` starts with an in-memory library (the saved one is untouched) that
    /// holds one transcription, for the UI tests: 90 s in 4/4 at 120 bpm, a melody in
    /// quarters over half-note octaves, with a quiet tone as its audio. Its id is always the same.
    static var usesSampleLibrary: Bool {
        UserDefaults.standard.bool(forKey: "PTSampleLibrary")
    }

    private static let sampleID = UUID(uuid: (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1))

    @MainActor
    static func addSampleTranscription(to library: TranscriptionLibrary) throws {
        let duration = 90.0
        let filename = "sample.wav"
        let sampleRate = 16_000.0
        guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(duration * sampleRate)),
              let samples = buffer.floatChannelData?[0] else { throw CocoaError(.featureUnsupported) }
        buffer.frameLength = buffer.frameCapacity
        for i in 0..<Int(buffer.frameLength) {
            samples[i] = 0.05 * Float(sin(2 * .pi * 220 * Double(i) / sampleRate))
        }
        let url = library.audioDirectory.appending(path: filename, directoryHint: .notDirectory)
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)

        let melody = [72, 74, 76, 79, 77, 76, 74, 71, 72, 76, 79, 84, 83, 79, 74, 71]
        let bass = [48, 43, 45, 43]
        var notes: [TranscribedNote] = []
        for beat in 0..<Int(duration * 2) {
            let onset = Double(beat) * 0.5
            notes.append(TranscribedNote(onset: onset, offset: onset + 0.45, key: melody[beat % melody.count], velocity: beat % 4 == 0 ? 90 : 70))
            if beat % 2 == 0 {
                let key = bass[beat / 4 % bass.count]
                for octave in [key - 12, key] {
                    notes.append(TranscribedNote(onset: onset, offset: onset + 0.95, key: octave, velocity: 60))
                }
            }
        }
        library.modelContext.insert(TranscriptionRecord(
            id: sampleID, title: "Sample", createdAt: .now, duration: duration, source: .imported, audioFilename: filename,
            noteCount: notes.count, modelIdentifier: library.modelIdentifier,
            eventsData: try TranscriptionEvents(notes: notes, pedals: []).encoded()
        ))
        try library.modelContext.save()
    }
}
#endif
