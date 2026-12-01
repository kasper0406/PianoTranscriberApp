//
//  LibraryView.swift
//  PianoTranscriber
//

import SwiftData
import SwiftUI

/// The root screen: saved transcriptions, newest first, with record, import and navigation to the
/// player.
struct LibraryView: View {
    let library: TranscriptionLibrary
    let importer: ImportController
    let recorder: RecordingController
    let audioManager: AudioManager
    /// Shown once at launch if the library could not be opened.
    var startupError: String?

    @Query(sort: \TranscriptionRecord.createdAt, order: .reverse) private var records: [TranscriptionRecord]

    @State private var path: [TranscriptionRecord] = []
    @State private var searchText = ""
    @State private var isPickingFile = false
    @State private var renaming: TranscriptionRecord?
    @State private var errorMessage: String?
    @State private var isShowingStartupError = false
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack(path: $path) {
            Group {
                if records.isEmpty {
                    emptyState
                } else {
                    list
                }
            }
            .navigationTitle("Transcriptions")
            .safeAreaInset(edge: .bottom) {
                if !records.isEmpty {
                    actionBar
                }
            }
            .navigationDestination(for: TranscriptionRecord.self) { record in
                PlayerView(record: record, library: library, audioManager: audioManager)
            }
        }
        .fileImporter(isPresented: $isPickingFile, allowedContentTypes: [.audio]) { result in
            switch result {
            case .success(let url):
                startImport(url)
            case .failure(let error):
                errorMessage = error.localizedDescription
            }
        }
        .onOpenURL { url in
            guard url.isFileURL else { return }
            startImport(url, removeSourceAfterImport: ImportController.isInboxCopy(url))
        }
        // One cover for both, so a finished recording turns into the transcribing screen in place.
        .fullScreenCover(isPresented: Binding(get: { recorder.isShowingRecorder || importer.isShowingProgress }, set: { _ in })) {
            if recorder.isShowingRecorder {
                RecordingView(controller: recorder)
            } else {
                TranscribingView(importer: importer)
            }
        }
        .onChange(of: importer.importedRecord) { _, record in
            // Pushed while the transcribing screen is still up, so dismissing it reveals the player.
            if let record {
                path = [record]
            }
        }
        .renameAlert(for: $renaming, library: library)
        .alert(
            "Something Went Wrong",
            isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }),
            actions: { Button("OK") {} },
            message: { Text(errorMessage ?? "") }
        )
        .alert(
            "Microphone Access Needed",
            isPresented: Binding(get: { recorder.state == .permissionDenied }, set: { if !$0 { recorder.dismissMessage() } })
        ) {
            Button("Open Settings") {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    openURL(url)
                }
            }
            Button("Not Now", role: .cancel) {}
        } message: {
            Text("To record piano, allow Piano Transcriber to use the microphone in Settings.")
        }
        .alert("Library Unavailable", isPresented: $isShowingStartupError) {
            Button("OK") {}
        } message: {
            Text(startupError ?? "")
        }
        .onAppear {
            isShowingStartupError = startupError != nil
            #if DEBUG
            DebugLaunchOptions.applyLaunchOrientation()
            if DebugLaunchOptions.consumeOpenFirstTranscription(), let first = records.first(where: \.isTranscribed) {
                path = [first]
            }
            if DebugLaunchOptions.consumeStartRecording() {
                startRecording()
            }
            #endif
        }
    }

    /// Primary actions along the bottom edge.
    private var actionBar: some View {
        primaryActions
            .frame(maxWidth: .infinity)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .background(.bar)
    }

    /// Record and Import side by side, stacked when large text does not fit in one row.
    private var primaryActions: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                recordButton
                importButton
            }
            VStack(spacing: 12) {
                recordButton
                importButton
            }
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
    }

    private var recordButton: some View {
        Button(action: startRecording) {
            Label("Record", systemImage: "mic")
                .labelStyle(.titleAndIcon)
        }
        .accessibilityLabel("Record Audio")
        .disabled(recorder.state != .idle)
    }

    private var importButton: some View {
        Button {
            isPickingFile = true
        } label: {
            Label("Import", systemImage: "square.and.arrow.down")
                .labelStyle(.titleAndIcon)
        }
        .accessibilityLabel("Import Audio")
    }

    private var emptyState: some View {
        ContentUnavailableView {
            Label {
                Text("No Transcriptions Yet")
            } icon: {
                Image("SmileWithEars")
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: 220, maxHeight: 220)
                    .accessibilityHidden(true)
            }
        } description: {
            Text("Record or import piano music and the cat will write down the notes.")
        } actions: {
            primaryActions
        }
    }

    private var filteredRecords: [TranscriptionRecord] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return records }
        return records.filter { $0.title.localizedStandardContains(query) }
    }

    private var list: some View {
        List {
            ForEach(filteredRecords) { record in
                TranscriptionRow(
                    record: record,
                    onTranscribe: { transcribe(record) },
                    onRename: { renaming = record },
                    onDelete: { delete(record) }
                )
            }
        }
        .overlay {
            if filteredRecords.isEmpty {
                ContentUnavailableView.search(text: searchText)
            }
        }
        .searchable(text: $searchText, prompt: "Search titles")
    }

    private func startImport(_ url: URL, removeSourceAfterImport: Bool = false) {
        // Whatever is playing pauses while the new file is transcribed.
        audioManager.pauseForSystem()
        // A file arriving from another app ends a recording in progress, which is kept and
        // transcribed first; also while a stopped recording is still being saved.
        recorder.afterRecording {
            importer.importFile(at: url, removeSourceAfterImport: removeSourceAfterImport)
        }
    }

    /// A saved recording that is not transcribed yet (cancelled, failed, or the app was closed).
    private func transcribe(_ record: TranscriptionRecord) {
        audioManager.pauseForSystem()
        importer.transcribe(record)
    }

    private func startRecording() {
        Task { await recorder.start() }
    }

    private func delete(_ record: TranscriptionRecord) {
        path.removeAll { $0 == record }
        do {
            try library.delete(record)
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
