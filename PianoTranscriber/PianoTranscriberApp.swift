//
//  PianoTranscriberApp.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import SwiftData
import SwiftUI

@main
struct PianoTranscriberApp: App {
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
        let startupError: String?
    }

    private struct StartupFailure: Error {
        let message: String
    }

    init() {
        launch = Self.makeServices()
        MidiExport.removeTemporaryFiles()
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
                    startupError: services.startupError
                )
                .modelContainer(services.container)
            case .failure(let failure):
                ContentUnavailableView(
                    "Can't Open the Library",
                    systemImage: "exclamationmark.triangle",
                    description: Text(failure.message)
                )
            }
        }
    }

    /// Opens the persistent store together with its audio folder. If either fails, falls back to
    /// an in-memory store together with its own temporary audio folder, so records and their
    /// audio always live and die together. Never crashes.
    @MainActor
    private static func makeServices() -> Result<Services, StartupFailure> {
        let persistentError: Error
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
        return Services(container: container, library: library, importer: importer, recorder: recorder, audioManager: audioManager, startupError: startupError)
    }
}
