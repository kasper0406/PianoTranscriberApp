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
    @State private var processing = ProcessingPresenter()
    /// The launch screen is still being carried into the app (see `LaunchCurtain`).
    @State private var isLaunching = true
    /// Where the empty library's cat sits, in global coordinates.
    @State private var emptyMascotFrame: CGRect?
    /// Whether the library was empty when the processing cover was asked for; the layout keeps
    /// to it until the cover is gone.
    @State private var emptyStateWhileProcessing: Bool?
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationStack(path: $path) {
            Group {
                if showsEmptyState {
                    emptyState
                } else {
                    list
                }
            }
            .navigationTitle("Transcriptions")
            .safeAreaInset(edge: .bottom) {
                if !showsEmptyState {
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
        .overlay {
            if isLaunching {
                LaunchCurtain(
                    destination: showsEmptyState ? emptyMascotFrame : nil,
                    isReady: !showsEmptyState || emptyMascotFrame != nil,
                    // A file opened from another app at launch (or a recording started): the
                    // transcribing screen comes up as soon as it can.
                    isCutShort: isShowingProcessing
                ) {
                    // Cut short, the curtain is still showing, so it fades as the cover fades in.
                    withAnimation(isShowingProcessing ? .easeOut(duration: 0.25) : nil) {
                        isLaunching = false
                    }
                }
                .transition(.opacity)
            }
        }
        // One cover for both, so a finished recording turns into the transcribing screen in place.
        // Not during the launch hand-off, which turns the cover's fade into a slide; processing
        // that starts then cuts the hand-off short.
        .fadingFullScreenCover(isPresented: isCoverWanted) {
            ProcessingView(recorder: recorder, importer: importer, presenter: processing)
        } onDismiss: {
            // Every way the cover goes (or never comes up after all) ends here.
            emptyStateWhileProcessing = nil
            recorder.acknowledgeLimit()
        }
        .onChange(of: isShowingProcessing) { _, isShowing in
            if isShowing {
                processing.reset()
            }
        }
        .onChange(of: isCoverWanted) { _, wanted in
            // Switching between the empty state and the list (which adds a search field) while
            // the cover is up would tear the cover down without its fade.
            if wanted, emptyStateWhileProcessing == nil {
                emptyStateWhileProcessing = records.isEmpty
            }
        }
        .onChange(of: importer.run) { _, run in
            processing.start(run: run)
        }
        .onChange(of: ProgressKey(importer.transcriber.progress)) {
            processing.observe(importer.transcriber.progress)
        }
        .onChange(of: importer.importedRecord) { _, record in
            // Pushed under the transcribing screen, which then fades away to the player while it
            // shows "Done".
            if let record {
                // Without animation, so the player is settled before the screen fades from it.
                var transaction = Transaction()
                transaction.disablesAnimations = true
                withTransaction(transaction) {
                    path = [record]
                }
                processing.showResult(ofRun: importer.importedRun)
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
            if DebugLaunchOptions.consumeOpenFirstTranscription(),
               let first = records.first(where: { $0.isTranscribed && DebugLaunchOptions.matchesOpenTitle($0.title) }) {
                path = [first]
            }
            if DebugLaunchOptions.consumeStartRecording() {
                startRecording()
            }
            if let url = DebugLaunchOptions.consumeImportFile() {
                startImport(url)
            }
            #endif
        }
    }

    private var showsEmptyState: Bool {
        emptyStateWhileProcessing ?? records.isEmpty
    }

    /// The recording or transcribing screen is wanted: recording, transcribing, or a failure to
    /// acknowledge.
    private var isShowingProcessing: Bool {
        recorder.isShowingRecorder || importer.isShowingProgress
    }

    private var isCoverWanted: Bool {
        isShowingProcessing && !isLaunching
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
                MascotView(mood: .idle)
                    .frame(width: LaunchCurtain.mascotSize, height: LaunchCurtain.mascotSize)
                    // The launch screen's cat glides here first.
                    .opacity(isLaunching && !reduceMotion ? 0 : 1)
                    .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
                        emptyMascotFrame = frame
                    }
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

/// The transcriber's progress as a value that changes when the stage or the fraction does.
private struct ProgressKey: Equatable {
    let stage: ProcessingStage?
    let fraction: Double?

    init(_ progress: InferenceProgress) {
        stage = ProcessingStage(progress)
        fraction = progress.inferenceFraction
    }
}

#if DEBUG
/// `-PTImportFile <path>` imports that file when the library appears, as if picked with Import.
extension DebugLaunchOptions {
    @MainActor private static var didImportFile = false

    @MainActor
    static func consumeImportFile() -> URL? {
        guard !didImportFile, let path = UserDefaults.standard.string(forKey: "PTImportFile") else { return nil }
        didImportFile = true
        return URL(filePath: path)
    }
}
#endif
