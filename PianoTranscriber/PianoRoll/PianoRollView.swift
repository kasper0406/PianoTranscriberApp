//
//  PianoRollView.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 28/05/2024.
//

import SwiftUI

/// The piano roll in the user's chosen design, full-bleed under floating glass controls.
///
/// The roll owns the whole screen: it runs under the status bar, the (transparent) navigation bar
/// with its floating back / share / rename buttons, and the transport. The transport floats as a
/// glass capsule above the home indicator, or (landscape iPhone, where height is scarce) as a
/// slim capsule in the navigation bar row. The space the chrome covers reaches the design as
/// `RollFrame.occupiedInsets`, so it keeps its keyboard and locator clear of it while notes may
/// pass behind. Rotation only changes the canvas size; the position lives in `playback`.
///
/// Stages `transcription` on the shared audio manager through `playback` (once per transcription).
struct PianoRollView: View {
    let transcription: Transcription
    let title: String
    let audioManager: AudioManager
    let playback: RollPlayback
    /// The printed score's bars for the designs that draw them.
    let bars: RollBarsSource?

    @AppStorage(RollDesignID.storageKey) private var storedDesign: RollDesignID = .default
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @State private var designs = RollDesignStore()
    @State private var audioSelect: AudioSelector
    @State private var setupErrorMessage: String?
    /// The window's bottom safe area (home indicator), measured outside the transport's inset.
    @State private var homeIndicatorInset: CGFloat = 0
    /// The transcription currently staged, so re-appearing does not restage it.
    @State private var stagedTranscriptionID: UUID?

    init(transcription: Transcription, title: String, audioManager: AudioManager, playback: RollPlayback,
         bars: RollBarsSource? = nil) {
        self.transcription = transcription
        self.bars = bars
        self.title = title
        self.audioManager = audioManager
        self.playback = playback
        // The audio manager is shared between players, so start from its current selection.
        _audioSelect = State(initialValue: audioManager.audioSelector)
    }

    var body: some View {
        let design = designs.design(for: RollDesignID.resolved(storedDesign), playback: playback)
        let isLandscapePhone = verticalSizeClass == .compact
        RollCanvasView(playback: playback, design: design, bars: bars)
            .safeAreaInset(edge: .bottom, spacing: 0) {
                if !isLandscapePhone {
                    transport(design: design, slim: false)
                        .padding(.horizontal, 12)
                        .padding(.bottom, Self.transportBottomPadding(homeIndicatorInset: homeIndicatorInset))
                }
            }
            .toolbar {
                // Our principal item draws its own glass; keep iOS 26 from adding a shared one behind it.
                if #available(iOS 26.0, *) {
                    principalItem(design: design, slim: isLandscapePhone)
                        .sharedBackgroundVisibility(.hidden)
                } else {
                    principalItem(design: design, slim: isLandscapePhone)
                }
            }
            .toolbarBackground(.hidden, for: .navigationBar)
        .onGeometryChange(for: CGFloat.self) { $0.safeAreaInsets.bottom } action: { homeIndicatorInset = $0 }
        .onAppear {
            #if DEBUG
            if let design = DebugLaunchOptions.consumeLaunchDesign() {
                storedDesign = design
            }
            #endif
            stage()
        }
        .onChange(of: transcription.id) { stage() }
        .onChange(of: audioSelect) {
            audioManager.selectAudio(audioSelect)
        }
        .alert(
            "Playback unavailable",
            isPresented: Binding(get: { setupErrorMessage != nil }, set: { if !$0 { setupErrorMessage = nil } }),
            actions: { Button("OK") {} },
            message: { Text(setupErrorMessage ?? "") }
        )
        .alert(
            "Playback unavailable",
            isPresented: Binding(get: { playback.playbackError != nil }, set: { if !$0 { playback.playbackError = nil } }),
            actions: { Button("OK") {} },
            message: { Text(playback.playbackError ?? "") }
        )
    }

    /// The title in a small glass capsule, or (landscape iPhone) the slim transport.
    private func principalItem(design: any RollDesign, slim: Bool) -> some ToolbarContent {
        ToolbarItem(placement: .principal) {
            if slim {
                transport(design: design, slim: true)
            } else {
                Text(title)
                    .font(.headline)
                    .lineLimit(1)
                    .padding(.horizontal, 14)
                    .frame(minHeight: 36)
                    .floatingGlass(in: Capsule())
                    .accessibilityAddTraits(.isHeader)
            }
        }
    }

    /// Like a floating tab bar, the capsule sits partly in the home indicator's safe area, a
    /// normal 22 pt above the screen edge, rather than on top of the whole inset. A negative
    /// padding keeps the inset (what the roll treats as covered) equal to the capsule's top.
    static func transportBottomPadding(homeIndicatorInset: CGFloat) -> CGFloat {
        homeIndicatorInset > 22 ? -(homeIndicatorInset - 22) : max(0, 12 - homeIndicatorInset)
    }

    private func transport(design: any RollDesign, slim: Bool) -> some View {
        RollTransportBar(playback: playback, design: design, audioSelection: $audioSelect,
                         designSelection: $storedDesign, isSlim: slim)
    }

    private func stage() {
        guard stagedTranscriptionID != transcription.id else { return }
        stagedTranscriptionID = transcription.id
        do {
            try playback.load(transcription, on: audioManager)
        } catch {
            setupErrorMessage = error.localizedDescription
        }
        #if DEBUG
        DebugLaunchOptions.applyAfterStaging(playback)
        #endif
    }
}

#if DEBUG
/// Launch arguments for looking at the player without touch input (simulator screenshots):
/// `-PTOpenFirstTranscription YES` opens the newest transcription, `-PTRollPosition <seconds>`
/// seeks there, `-PTAutoplay YES` starts playback, `-PTOrientation landscape|portrait` rotates
/// the window, `-PTRotateAfter <seconds>` rotates to landscape after a delay (live re-layout)
/// and `-PTDesign waterfall|editor|ribbon` picks the design (stored, like the user's choice).
enum DebugLaunchOptions {
    private static var defaults: UserDefaults { .standard }

    @MainActor private static var didApplyDesign = false

    /// The design named by `-PTDesign`, once per launch.
    @MainActor
    static func consumeLaunchDesign() -> RollDesignID? {
        guard !didApplyDesign, let name = defaults.string(forKey: "PTDesign"), let design = RollDesignID(rawValue: name) else { return nil }
        didApplyDesign = true
        return design
    }

    @MainActor private static var didOpenFirstTranscription = false

    /// True once per launch when `-PTOpenFirstTranscription YES` was passed.
    @MainActor
    static func consumeOpenFirstTranscription() -> Bool {
        guard !didOpenFirstTranscription, defaults.bool(forKey: "PTOpenFirstTranscription") else { return false }
        didOpenFirstTranscription = true
        return true
    }

    /// With `-PTOpenTranscriptionTitle <text>`, `-PTOpenFirstTranscription` opens the first
    /// transcription whose title contains that text.
    static func matchesOpenTitle(_ title: String) -> Bool {
        guard let wanted = defaults.string(forKey: "PTOpenTranscriptionTitle"), !wanted.isEmpty else { return true }
        return title.localizedCaseInsensitiveContains(wanted)
    }

    @MainActor
    static func applyAfterStaging(_ playback: RollPlayback) {
        if defaults.object(forKey: "PTRollPosition") != nil {
            playback.seek(to: defaults.double(forKey: "PTRollPosition"))
        }
        if defaults.bool(forKey: "PTAutoplay") {
            playback.play()
        }
        let delay = defaults.double(forKey: "PTRotateAfter")
        if delay > 0 {
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(delay))
                rotate(to: .landscapeRight)
            }
        }
    }

    /// `-PTOrientation landscape|portrait`, applied once when the library first appears.
    @MainActor
    static func applyLaunchOrientation() {
        guard !didApplyOrientation, let orientation = defaults.string(forKey: "PTOrientation") else { return }
        didApplyOrientation = true
        rotate(to: orientation == "landscape" ? .landscapeRight : .portrait)
    }

    @MainActor private static var didApplyOrientation = false

    @MainActor
    private static func rotate(to orientations: UIInterfaceOrientationMask) {
        guard let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene else { return }
        scene.requestGeometryUpdate(.iOS(interfaceOrientations: orientations), errorHandler: nil)
    }
}
#endif
