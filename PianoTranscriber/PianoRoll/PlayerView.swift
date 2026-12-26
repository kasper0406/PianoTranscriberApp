//
//  PlayerView.swift
//  PianoTranscriber
//

import SwiftData
import SwiftUI

/// The detail screen of a saved transcription: the piano roll with its transport controls.
///
/// Ownership: the app-wide `AudioManager` is shared by all players (one engine, one set of piano
/// samples, one audio session); each player owns its `RollPlayback`, which stages the
/// transcription on the shared manager and registers itself as the manager's transport, and
/// gives the manager up again.
/// Opening the screen only stages: the audio session is activated and the engine started by the
/// first Play, so merely looking at a transcription does not interrupt other apps' audio.
/// Leaving the screen stops playback and releases the audio engine and session.
struct PlayerView: View {
    let record: TranscriptionRecord
    let library: TranscriptionLibrary
    let audioManager: AudioManager
    let commands: AppCommandCenter

    @State private var playback = RollPlayback()
    @State private var transcription: Transcription?
    /// The events bytes `transcription` was decoded from (what saved score data is keyed by).
    @State private var loadedEvents: Data?
    @State private var loadError: String?
    @State private var renaming: TranscriptionRecord?
    @State private var showsSheetMusic = false
    @State private var bars = RollBarsSource()
    /// The scoring the sheet and the roll's bars share (see `SheetScoreSession`).
    @State private var scores = SheetScoreSession()
    /// Bumped when the user goes ahead with scoring for the bars in spite of the risk.
    @State private var barsAttempt = 0
    @AppStorage(RollBarsSource.visibilityKey) private var showsBarLines = true
    @AppStorage(RollDesignID.storageKey) private var storedDesign: RollDesignID = .default
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        // Deleted, e.g. by a swipe-delete racing the push to this screen.
        if record.isAvailable {
            content
        } else {
            // Shown only for the moment it takes to pop.
            Color.clear
                .onAppear { dismiss() }
        }
    }

    private var content: some View {
        Group {
            if let transcription {
                PianoRollView(transcription: transcription, title: record.title, audioManager: audioManager, playback: playback,
                              bars: bars)
                    .overlay(alignment: .top) { barsRiskNote }
                    .onAppear {
                        stage(transcription)
                        updateCommands()
                    }
            } else if let loadError {
                ContentUnavailableView("Can't Open Transcription", systemImage: "exclamationmark.triangle", description: Text(loadError))
            } else {
                ProgressView()
            }
        }
        .navigationTitle(record.title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    openSheetMusic()
                } label: {
                    Label("Sheet Music", systemImage: "music.note.list")
                }
                .disabled(transcription?.notes.isEmpty ?? true)
                ShareLink(item: MidiExport(record: record), preview: SharePreview(record.title)) {
                    Label("Share MIDI", systemImage: "square.and.arrow.up")
                }
                Button {
                    renaming = record
                } label: {
                    Label("Rename", systemImage: "pencil")
                }
            }
        }
        .renameAlert(for: $renaming, library: library)
        .navigationDestination(isPresented: $showsSheetMusic) {
            if let transcription {
                let title = record.title
                SheetMusicView(transcription: transcription,
                               noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd),
                               title: title, composer: record.composer ?? "", storedCorrections: record.scoreCorrections,
                               options: ScoreOptions.decode(record.scoreOptions),
                               score: { [scores] corrections, progress in
                                   try await scores.sheet(title: title, corrections: corrections, progress: progress)
                               },
                               render: { [scores] sheet, key in try await scores.rendition(of: sheet, key) },
                               risk: { [scores] corrections in scores.riskOfScoring(title: title, corrections: corrections) },
                               onAcceptRisk: { [scores] in scores.acceptRisk() },
                               saveCorrections: { corrections in try library.saveScoreCorrections(corrections, for: record) },
                               saveOptions: { options in try library.saveScoreOptions(options, for: record) })
            }
        }
        .onChange(of: renaming == nil) { updateCommands() }
        .messageAlert("Playback Unavailable", message: Bindable(playback).playbackError)
        .task {
            await load()
        }
        // The bars for the roll, while it shows them: again on coming back (a correction made in
        // the sheet changes them). Leaving the roll (the sheet pushed, the player closed) cancels it.
        .task(id: barsTaskID) {
            await updateBars()
        }
        .onReceive(NotificationCenter.default.publisher(for: ModelContext.didSave)) { _ in
            if !record.isAvailable {
                playback.release()
                dismiss()
            }
        }
        // Keep the screen on while the roll is playing; the system's auto-lock applies again as
        // soon as playback pauses or ends.
        .onChange(of: playback.isPlaying, initial: true) { _, isPlaying in
            ScreenAwake.shared.keep(isPlaying, for: .playing)
        }
        .onDisappear {
            ScreenAwake.shared.keep(false, for: .playing)
            commands.hidePlayer(playback)
            playback.release()
        }
    }

    /// Stages the transcription each time its roll appears: the first time, and on coming back
    /// from another screen, as leaving released the audio.
    private func stage(_ transcription: Transcription) {
        #if DEBUG
        let isFirst = playback.loadGeneration == 0
        defer { if isFirst { DebugLaunchOptions.applyAfterStaging(playback) } }
        #endif
        playback.stage(transcription, on: audioManager)
    }

    /// The menu commands act on this roll while it is in front, but not on a roll behind the rename
    /// alert, whose text fields need the space bar and the arrow keys.
    private func updateCommands() {
        guard renaming == nil, !showsSheetMusic, let transcription else {
            commands.hidePlayer(playback)
            return
        }
        commands.showPlayer(.init(playback: playback, hasNotes: !transcription.notes.isEmpty, openSheetMusic: openSheetMusic))
    }

    /// Opens the sheet. Its scoring joins the roll's if that is under way (same corrections), or
    /// takes the sheet the roll already scored.
    private func openSheetMusic() {
        guard record.isAvailable else { return }
        showsSheetMusic = true
    }

    private struct BarsTaskID: Equatable {
        var transcription: UUID?
        var corrections: Data?
        var options: Data?
        var isShown: Bool
        var attempt: Int
    }

    private var barsTaskID: BarsTaskID {
        let shown = showsBarLines && storedDesign.showsBarLines && !(transcription?.notes.isEmpty ?? true)
        return BarsTaskID(transcription: transcription?.id, corrections: record.isAvailable ? record.scoreCorrections : nil,
                          options: record.isAvailable ? record.scoreOptions : nil, isShown: shown,
                          attempt: barsAttempt)
    }

    /// Why the roll has no bar lines, where scoring for them is left to the user.
    @ViewBuilder
    private var barsRiskNote: some View {
        if barsTaskID.isShown, let risk = bars.risk {
            BarsRiskNote(risk: risk) {
                scores.acceptRisk()
                barsAttempt += 1
            } onDismiss: {
                bars.dismissRisk()
            }
            .transition(.opacity)
        }
    }

    private func updateBars() async {
        guard barsTaskID.isShown, transcription != nil, let loadedEvents, record.isAvailable else { return }
        let request = RollBarsSource.Request(title: record.title, options: ScoreOptions.decode(record.scoreOptions),
                                             composer: record.composer ?? "", eventsData: loadedEvents,
                                             corrections: record.scoreCorrections, storedBars: record.scoreBars)
        let record = record
        let library = library
        await bars.update(request, session: scores) { try? library.saveScoreBars($0, for: record) }
    }

    private func load() async {
        guard transcription == nil, loadError == nil else { return }
        do {
            let events = record.eventsData
            let loaded = try await library.transcription(for: record, eventsData: events)
            scores.subject = SheetScoreSession.Subject(
                transcription: loaded, noteOffsets: SheetMusicPipeline.noteOffsets(for: loaded.noteEnd), piece: record.id)
            transcription = loaded
            loadedEvents = events
            #if DEBUG
            if DebugLaunchOptions.consumeOpenSheetMusic() {
                openSheetMusic()
            }
            #endif
        } catch {
            loadError = error.localizedDescription
        }
    }
}

/// The note over the roll on a device where scoring may take more memory than there is.
private struct BarsRiskNote: View {
    let risk: ScoringRisk
    let onContinue: () -> Void
    let onDismiss: () -> Void

    var body: some View {
        // Scrolls where large text does not fit (a small phone in landscape), so the buttons can
        // always be reached.
        ViewThatFits(in: .vertical) {
            content
            ScrollView { content }
        }
        .frame(maxWidth: 440)
        .floatingGlass(in: RoundedRectangle(cornerRadius: 20))
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .accessibilityElement(children: .contain)
        // After the roll, whose element covers the whole screen: touch exploration finds the last one.
        .accessibilitySortPriority(-1)
        .onAppear { AccessibilityNotification.Announcement(risk.rollMessage).post() }
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(risk.rollMessage)
                .font(.footnote)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 12)
            HStack(spacing: 20) {
                Button("Show Bar Lines", action: onContinue)
                    .fontWeight(.semibold)
                    .accessibilityIdentifier("bars-risk-continue")
                Button("Not Now", action: onDismiss)
                    .accessibilityIdentifier("bars-risk-dismiss")
            }
            .font(.footnote)
            .buttonStyle(NoteButtonStyle())
        }
        .padding(.horizontal, 16)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Tinted text with a full-size tap target.
    private struct NoteButtonStyle: ButtonStyle {
        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .foregroundStyle(.tint)
                .opacity(configuration.isPressed ? 0.5 : 1)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
        }
    }
}

extension ScoringRisk {
    /// On the roll, about its bar lines.
    var rollMessage: String {
        switch self {
        case .lowMemory:
            String(localized: "Bar lines need the sheet music. Making it takes a lot of memory and may close the app on this device.")
        case .unfinished:
            String(localized: "Bar lines need the sheet music, which didn't finish last time. Making it takes a lot of memory and may close the app on this device.")
        }
    }

    /// On the sheet music screen.
    var sheetMessage: String {
        switch self {
        case .lowMemory:
            String(localized: "Making sheet music takes a lot of memory, and this device may not have enough. Your transcription is saved either way.")
        case .unfinished:
            String(localized: "The sheet music for this piece didn't finish last time. Making it takes a lot of memory, and this device may not have enough. Your transcription is saved either way.")
        }
    }
}
