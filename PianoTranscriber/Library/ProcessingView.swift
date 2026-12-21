//
//  ProcessingView.swift
//  PianoTranscriber
//

import SwiftUI

/// The full-screen cover for recording and transcribing. One screen for both, so a stopped
/// recording turns into its transcription in place: the cat stays where it is and changes state
/// while the controls under it cross-fade. Cancel stays in the same place throughout.
struct ProcessingView: View {
    let recorder: RecordingController
    let importer: ImportController
    let presenter: ProcessingPresenter

    @State private var isConfirmingDiscard = false

    private var isRecording: Bool { recorder.isShowingRecorder }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 24) {
                    MascotView(mood: mood)
                        .frame(width: Self.mascotSize, height: Self.mascotSize)
                        .accessibilityAddTraits(.updatesFrequently)

                    // Both are laid out so the cat does not move when one replaces the other.
                    ZStack(alignment: .top) {
                        RecordingView(controller: recorder)
                            .opacity(isRecording ? 1 : 0)
                            .allowsHitTesting(isRecording)
                            .accessibilityHidden(!isRecording)
                        VStack(spacing: 16) {
                            TranscribingStatus(stage: presenter.stage, progress: presenter.progress)
                            if recorder.stoppedAtLimit {
                                LimitReachedNote()
                            }
                        }
                        .opacity(isRecording ? 0 : 1)
                    }
                }
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .scrollBounceBehavior(.basedOnSize)
            .defaultScrollAnchor(.center)
            .animation(.easeInOut(duration: 0.3), value: isRecording)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel", action: cancel)
                }
            }
        }
        .modifier(RecordingBehaviour(controller: recorder))
        .onChange(of: recorder.state) { _, state in
            // The recording ended some other way (the length limit, leaving the app): there is
            // nothing left to discard, and the question would hide the transcription's Cancel.
            if state != .recording {
                isConfirmingDiscard = false
            }
        }
        .confirmationDialog("Discard this recording?", isPresented: $isConfirmingDiscard, titleVisibility: .visible) {
            Button("Discard Recording", role: .destructive) {
                recorder.discard()
            }
            Button("Keep Recording", role: .cancel) {}
        }
        .alert(
            "Transcription Failed",
            isPresented: Binding(
                get: { importer.failureMessage != nil },
                set: { if !$0 { importer.acknowledgeFailures() } }
            ),
            actions: { Button("OK") {} },
            message: { Text(importer.failureMessage ?? "") }
        )
    }

    static let mascotSize: CGFloat = 200

    private var mood: MascotView.Mood {
        switch recorder.state {
        case .recording:
            return .listening(level: recorder.level)
        case .finishing:
            // Saved, then transcribed: carries on into the transcription's listening.
            return .listening(level: nil)
        case .tooShort, .stoppedEarly, .failed:
            // Still while the alert says why it stopped.
            return .idle
        case .idle, .requestingPermission, .permissionDenied:
            break
        }
        if importer.failureMessage != nil, !importer.isImporting {
            return .idle
        }
        return MascotView.Mood(stage: presenter.stage, progress: presenter.progress)
    }

    /// Works at once in every state.
    private func cancel() {
        switch recorder.state {
        case .recording:
            if recorder.cancelNeedsConfirmation {
                isConfirmingDiscard = true
            } else {
                recorder.discard()
            }
        case .finishing:
            // Stopped and being saved: it is kept, as Stop asked, but not transcribed (as if
            // Cancel were pressed on the transcribing screen a moment later).
            recorder.afterRecording { importer.cancel() }
        case .tooShort, .stoppedEarly, .failed:
            recorder.dismissMessage()
        case .idle, .requestingPermission, .permissionDenied:
            importer.cancel()
        }
    }
}

/// Why a recording stopped by itself: it reached the length limit. Shown under the transcription
/// of that recording, which goes ahead with everything up to the limit.
private struct LimitReachedNote: View {
    static var message: String {
        let minutes = Int((AudioLoader.maximumDuration / 60).rounded())
        return String(localized: "Recording stopped at the \(minutes)-minute limit. Everything up to there is saved and being transcribed.")
    }

    var body: some View {
        Label(Self.message, systemImage: "clock.badge.exclamationmark")
            .font(.subheadline)
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .accessibilityIdentifier("recording-limit-reached")
            .onAppear { AccessibilityNotification.Announcement(Self.message).post() }
    }
}

/// A full-screen cover that cross-fades in and out instead of sliding, driven by
/// `isPresented` (a value, not a binding: the content decides when it is done). The cover is
/// presented without animation over a clear background, then its content fades in; on the way
/// out the content fades, then the cover is removed without animation.
private struct FadingCover<CoverContent: View>: ViewModifier {
    let isPresented: Bool
    @ViewBuilder let cover: () -> CoverContent
    /// Called once the cover has gone, or when it is no longer wanted before it came up.
    let onDismiss: () -> Void

    @State private var isCoverPresented = false
    @State private var isCoverVisible = false
    @State private var isWanted = false
    /// Counts fade-outs, so a dismissal belongs to the fade that started it: one that was
    /// reversed (wanted again) and restarted does not end the newer fade early.
    @State private var fadeOut = 0

    static var fadeIn: Animation { .easeOut(duration: 0.25) }
    static var fadeOut: Animation { .easeInOut(duration: fadeOutDuration) }
    static var fadeOutDuration: TimeInterval { 0.3 }

    func body(content: Content) -> some View {
        content
            .fullScreenCover(isPresented: $isCoverPresented, onDismiss: onDismiss) {
                // The clear presentation background also clears the content's own background,
                // so the cover brings an opaque one that fades with it.
                ZStack {
                    Color(uiColor: .systemBackground)
                        .ignoresSafeArea()
                    cover()
                }
                .opacity(isCoverVisible ? 1 : 0)
                // Only the opacity animates: the content's first layout must not.
                .animation(isCoverVisible ? Self.fadeIn : Self.fadeOut, value: isCoverVisible)
                .presentationBackground(.clear)
                .onAppear {
                    // After the first (transparent) frame, so the fade has a start.
                    Task { @MainActor in
                        isCoverVisible = isWanted
                    }
                }
            }
            .onChange(of: isPresented, initial: true) { _, wanted in
                isWanted = wanted
                update(wanted)
            }
    }

    private func update(_ wanted: Bool) {
        if wanted {
            if isCoverPresented {
                // Wanted again while fading out.
                isCoverVisible = true
            } else {
                // A turn later: a cover requested in the app's very first update would
                // otherwise be presented with the slide.
                Task { @MainActor in
                    guard isWanted, !isCoverPresented else { return }
                    withoutAnimation { isCoverPresented = true }
                }
            }
        } else if isCoverPresented {
            isCoverVisible = false
            fadeOut += 1
            let thisFadeOut = fadeOut
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(Self.fadeOutDuration))
                guard thisFadeOut == fadeOut, !isWanted, isCoverPresented else { return }
                withoutAnimation { isCoverPresented = false }
            }
        } else {
            // Not up yet (its presentation waits a turn), and now it never will be.
            onDismiss()
        }
    }

    private func withoutAnimation(_ change: () -> Void) {
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction, change)
    }
}

extension View {
    /// Presents `cover` full screen while `isPresented`, cross-fading in and out.
    func fadingFullScreenCover<Cover: View>(
        isPresented: Bool,
        @ViewBuilder cover: @escaping () -> Cover,
        onDismiss: @escaping () -> Void = {}
    ) -> some View {
        modifier(FadingCover(isPresented: isPresented, cover: cover, onDismiss: onDismiss))
    }
}
