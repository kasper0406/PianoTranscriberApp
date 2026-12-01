//
//  LibraryView.swift
//  PianoTranscriber
//

import SwiftData
import SwiftUI

/// The root screen: saved transcriptions, newest first, with import and navigation to the player.
struct LibraryView: View {
    let library: TranscriptionLibrary
    let importer: ImportController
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
        .fullScreenCover(isPresented: Binding(get: { importer.isShowingProgress }, set: { _ in })) {
            TranscribingView(importer: importer)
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
        .alert("Library Unavailable", isPresented: $isShowingStartupError) {
            Button("OK") {}
        } message: {
            Text(startupError ?? "")
        }
        .onAppear {
            isShowingStartupError = startupError != nil
            #if DEBUG
            DebugLaunchOptions.applyLaunchOrientation()
            if DebugLaunchOptions.consumeOpenFirstTranscription(), let first = records.first {
                path = [first]
            }
            #endif
        }
    }

    /// Primary actions along the bottom edge. A "Record" button will join Import in this row.
    private var actionBar: some View {
        HStack(spacing: 12) {
            importButton
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(.bar)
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
            Text("Import a recording of piano music and the cat will write down the notes.")
        } actions: {
            importButton
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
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
        importer.importFile(at: url, removeSourceAfterImport: removeSourceAfterImport)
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
