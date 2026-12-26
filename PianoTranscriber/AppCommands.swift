//
//  AppCommands.swift
//  PianoTranscriber
//
//  The main actions as menu commands with keyboard shortcuts: in the menu bar on a Mac (and on
//  iPadOS 26), and in the list an iPad shows while the Command key is held.
//

import SwiftUI

/// What the menu commands act on. The screens say what is in front; the commands are enabled
/// only where the button for the same action could be pressed. Shared by the app's one window.
@MainActor
@Observable
final class AppCommandCenter {
    /// The player's side of the commands, while its roll is the screen in front.
    struct Player {
        let playback: RollPlayback
        /// Whether there are notes to write as sheet music.
        let hasNotes: Bool
        let openSheetMusic: @MainActor () -> Void
    }

    @ObservationIgnored private let importer: ImportController
    @ObservationIgnored private let recorder: RecordingController
    /// How many sheets, covers, alerts and popovers are up, one over the other. It includes those
    /// the flags below do not know of (a share sheet).
    @ObservationIgnored private let presentationCount: @MainActor () -> Int
    private var isPresenting: Bool { presentationCount() > 0 }

    /// The file picker, shown by the library.
    var isPickingFile = false
    /// The library's search field has the keyboard.
    var isSearching = false
    /// The library itself is the screen in front, not something opened from it.
    var isLibraryInFront = true
    /// There are transcriptions to search.
    var hasTranscriptions = false
    /// The library is showing an alert, or the launch screen.
    var isLibraryBlocked = false
    private(set) var player: Player?

    init(importer: ImportController, recorder: RecordingController,
         presentationCount: @escaping @MainActor () -> Int = { AppCommandCenter.currentPresentationCount }) {
        self.importer = importer
        self.recorder = recorder
        self.presentationCount = presentationCount
    }

    /// The roll of `player` came to the front.
    func showPlayer(_ player: Player) {
        self.player = player
    }

    /// The roll that `playback` belongs to is no longer in front. Another may be already.
    func hidePlayer(_ playback: RollPlayback) {
        if player?.playback === playback { player = nil }
    }

    // MARK: - Library

    /// Nothing covers the app: no recording, transcription, file picker or alert.
    private var isUncovered: Bool {
        !importer.isShowingProgress && recorder.state == .idle && !isPickingFile && !isLibraryBlocked
    }

    var canImport: Bool { isUncovered }
    var canSearch: Bool { isUncovered && isLibraryInFront && hasTranscriptions }
    var isRecording: Bool { recorder.state == .recording }
    /// Recording starts from the library, and stops from the recording screen.
    var canToggleRecording: Bool { isRecording || (isUncovered && isLibraryInFront) }

    /// Whether files that were dropped may be handed to the importer now: at once while it is busy
    /// (they queue up behind its own screen), otherwise only when nothing is in the way of that
    /// screen. Copying a dropped file can take a while, so anything may have come up meanwhile.
    var canTakeDroppedFiles: Bool {
        guard recorder.state == .idle, !isPickingFile, !isLibraryBlocked else { return false }
        return importer.isShowingProgress || !isPresenting
    }

    func importAudio() {
        guard canImport, !isPresenting else { return }
        isPickingFile = true
    }

    func search() {
        guard canSearch, !isPresenting else { return }
        isSearching = true
    }

    func toggleRecording() async {
        if isRecording {
            // Not from behind the question whether to discard the recording, which is over its screen.
            guard presentationCount() <= 1 else { return }
            await recorder.stop()
        } else if canToggleRecording, !isPresenting {
            await recorder.start()
        }
    }

    // MARK: - Player

    /// The player the playback commands act on, unless something covers it.
    var activePlayer: Player? {
        guard isUncovered, let player, player.playback.playbackError == nil else { return nil }
        return player
    }

    /// Seconds an arrow key moves, as VoiceOver's swipe does.
    static let skipInterval: Double = 5

    func togglePlayback() { onPlayer { $0.playback.togglePlayback() } }
    func restart() { onPlayer { $0.playback.restart() } }
    func skipBack() { onPlayer { $0.playback.skip(by: -Self.skipInterval) } }
    func skipForward() { onPlayer { $0.playback.skip(by: Self.skipInterval) } }
    func openSheetMusic() {
        onPlayer { if $0.hasNotes { $0.openSheetMusic() } }
    }

    /// `select` changes the roll's design.
    func selectDesign(_ select: () -> Void) { onPlayer { _ in select() } }

    private func onPlayer(_ action: (Player) -> Void) {
        guard let activePlayer, !isPresenting else { return }
        action(activePlayer)
    }

    private static var currentPresentationCount: Int {
        UIApplication.shared.connectedScenes
            .compactMap { ($0 as? UIWindowScene)?.keyWindow?.rootViewController }
            .map { root in sequence(first: root, next: \.presentedViewController).dropFirst().reduce(0) { count, _ in count + 1 } }
            .max() ?? 0
    }
}

struct AppCommands: Commands {
    /// Nil when the library could not be opened: the app shows only why.
    let center: AppCommandCenter?

    @AppStorage(RollDesignID.storageKey) private var design: RollDesignID = .default

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("Import Audio…") { center?.importAudio() }
                .keyboardShortcut("o")
                .disabled(center?.canImport != true)
            Button(center?.isRecording == true ? "Stop Recording" : "Record Audio") {
                Task { await center?.toggleRecording() }
            }
            .keyboardShortcut("r")
            .disabled(center?.canToggleRecording != true)
        }
        CommandGroup(after: .pasteboard) {
            Button("Search Transcriptions") { center?.search() }
                .keyboardShortcut("f")
                .disabled(center?.canSearch != true)
        }
        CommandMenu("Playback") {
            let player = center?.activePlayer
            Group {
                Button(player?.playback.showsPause == true ? "Pause" : "Play") { center?.togglePlayback() }
                    .keyboardShortcut(.space, modifiers: [])
                Button("Skip Back 5 Seconds") { center?.skipBack() }
                    .keyboardShortcut(.leftArrow, modifiers: [])
                Button("Skip Forward 5 Seconds") { center?.skipForward() }
                    .keyboardShortcut(.rightArrow, modifiers: [])
                Button("Back to Start") { center?.restart() }
                    .keyboardShortcut(.leftArrow)
            }
            .disabled(player == nil)
            Divider()
            Picker("Design", selection: Binding(get: { design }, set: { id in center?.selectDesign { design = id } })) {
                ForEach(Array(RollDesignID.allCases.enumerated()), id: \.element) { index, id in
                    Text(id.title)
                        .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")))
                        .tag(id)
                }
            }
            .pickerStyle(.inline)
            .disabled(player == nil)
            Divider()
            Button("Show Sheet Music") { center?.openSheetMusic() }
                .keyboardShortcut("4")
                .disabled(player?.hasNotes != true)
        }
    }
}

/// Puts the app's ⌘O, ⌘R and ⌘F in the menu before iOS 26. The system has Open... (⌘O) and Find (⌘F)
/// in every app's menu there, and leaves out any group of the commands above in which one has the
/// same keys, so ⌘R goes with ⌘O. This runs after they were left out, so it puts its own in place
/// of the system's.
final class AppDelegate: UIResponder, UIApplicationDelegate {
    /// Nil when the library could not be opened.
    fileprivate static var commands: AppCommandCenter?

    func setCommands(_ commands: AppCommandCenter?) {
        Self.commands = commands
        if #available(iOS 26, *) { return }
        rebuildMenuOnChange()
    }

    /// The menu says what is available and whether it records, as of when it was built.
    private func rebuildMenuOnChange() {
        guard let commands = Self.commands else { return }
        withObservationTracking {
            _ = (commands.canImport, commands.canToggleRecording, commands.canSearch, commands.isRecording)
        } onChange: { [weak self] in
            Task { @MainActor in
                UIMenuSystem.main.setNeedsRebuild()
                self?.rebuildMenuOnChange()
            }
        }
    }

    override func buildMenu(with builder: any UIMenuBuilder) {
        super.buildMenu(with: builder)
        if #available(iOS 26, *) { return }
        guard builder.system == .main else { return }
        builder.replaceChildren(ofMenu: .open) { _ in Self.fileCommands(for: Self.commands) }
        builder.replaceChildren(ofMenu: .find) { _ in Self.searchCommands(for: Self.commands) }
    }

    static func fileCommands(for commands: AppCommandCenter?) -> [UIKeyCommand] {
        [UIKeyCommand(title: String(localized: "Import Audio…"), action: #selector(UIApplication.importAudioFromMenu),
                      input: "o", modifierFlags: .command, attributes: commands?.canImport == true ? [] : .disabled),
         UIKeyCommand(title: commands?.isRecording == true ? String(localized: "Stop Recording") : String(localized: "Record Audio"),
                      action: #selector(UIApplication.toggleRecordingFromMenu), input: "r", modifierFlags: .command,
                      attributes: commands?.canToggleRecording == true ? [] : .disabled)]
    }

    static func searchCommands(for commands: AppCommandCenter?) -> [UIKeyCommand] {
        [UIKeyCommand(title: String(localized: "Search Transcriptions"), action: #selector(UIApplication.searchTranscriptionsFromMenu),
                      input: "f", modifierFlags: .command, attributes: commands?.canSearch == true ? [] : .disabled)]
    }
}

/// The application is at the end of every responder chain, also when nothing has the keyboard.
/// SwiftUI's own app delegate is there too, but not the one above.
private extension UIApplication {
    @objc func importAudioFromMenu() { AppDelegate.commands?.importAudio() }
    @objc func toggleRecordingFromMenu() {
        let commands = AppDelegate.commands
        Task { await commands?.toggleRecording() }
    }
    @objc func searchTranscriptionsFromMenu() { AppDelegate.commands?.search() }
}
