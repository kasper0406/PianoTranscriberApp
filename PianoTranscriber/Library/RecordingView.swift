//
//  RecordingView.swift
//  PianoTranscriber
//

import SwiftUI

/// The recording screen, presented full screen by the library while `RecordingController`
/// records: the cat, the elapsed time, an input level meter, Stop and Cancel.
struct RecordingView: View {
    let controller: RecordingController

    @State private var isConfirmingDiscard = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 24) {
                    Image("SmileWithEars")
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: 180, maxHeight: 180)
                        .accessibilityHidden(true)

                    VStack(spacing: 8) {
                        Label("Recording", systemImage: "record.circle")
                            .font(.headline)
                            .foregroundStyle(.red)
                        Text(Self.formattedElapsed(controller.elapsed))
                            .font(.system(.largeTitle, design: .rounded, weight: .semibold))
                            .monospacedDigit()
                            .accessibilityLabel("Elapsed time")
                            .accessibilityValue(Duration.seconds(controller.elapsed.rounded(.down)).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .wide)))
                    }

                    LevelMeter(level: controller.level)
                        .frame(maxWidth: 260)

                    Text("Put your phone near the piano and play.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)

                    Button {
                        Task { await controller.stop() }
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                            .frame(minWidth: 160)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.extraLarge)
                    .tint(.red)
                    .disabled(controller.state != .recording)
                    .accessibilityHint("Stops recording, saves it and transcribes it")
                }
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .scrollBounceBehavior(.basedOnSize)
            .defaultScrollAnchor(.center)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel", action: cancel)
                        .disabled(controller.state != .recording)
                }
            }
        }
        .confirmationDialog("Discard this recording?", isPresented: $isConfirmingDiscard, titleVisibility: .visible) {
            Button("Discard Recording", role: .destructive) {
                controller.discard()
            }
            Button("Keep Recording", role: .cancel) {}
        }
        .alert(
            "Recording Too Short",
            isPresented: Binding(get: { controller.state == .tooShort }, set: { if !$0 { controller.dismissMessage() } }),
            actions: { Button("OK") {} },
            message: { Text("Record at least a second of piano to transcribe.") }
        )
        .alert(
            "Recording Stopped Early",
            isPresented: Binding(get: { controller.state == .stoppedEarly }, set: { if !$0 { controller.dismissMessage() } }),
            actions: { Button("OK") {} },
            message: { Text("Something went wrong while recording, so it stopped. What was recorded is saved in your library; tap it there to transcribe it.") }
        )
        .alert(
            "Can't Record",
            isPresented: Binding(get: { failureMessage != nil }, set: { if !$0 { controller.dismissMessage() } }),
            actions: { Button("OK") {} },
            message: { Text(failureMessage ?? "") }
        )
        .onChange(of: scenePhase) { _, phase in
            // Without background audio the recording cannot go on; keep what was recorded.
            if phase == .background {
                Task { await controller.stop() }
            }
        }
        #if DEBUG
        .task {
            if let delay = DebugLaunchOptions.consumeStopRecordingAfter() {
                try? await Task.sleep(for: .seconds(delay))
                await controller.stop()
            }
        }
        #endif
    }

    private var failureMessage: String? {
        if case .failed(let message) = controller.state { message } else { nil }
    }

    private func cancel() {
        if controller.cancelNeedsConfirmation {
            isConfirmingDiscard = true
        } else {
            controller.discard()
        }
    }

    static func formattedElapsed(_ seconds: TimeInterval) -> String {
        Duration.seconds(seconds.rounded(.down)).formatted(.time(pattern: seconds >= 3600 ? .hourMinuteSecond : .minuteSecond))
    }
}

/// A row of bars that light up with the input level. Changes are discrete steps, so no motion is
/// added beyond a short fade, and none at all with Reduce Motion.
private struct LevelMeter: View {
    let level: Double

    private static let barCount = 12
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let lit = Int((level * Double(Self.barCount)).rounded())
        HStack(spacing: 4) {
            ForEach(0..<Self.barCount, id: \.self) { index in
                Capsule()
                    .fill(index < lit ? AnyShapeStyle(Self.color(for: index)) : AnyShapeStyle(.fill.tertiary))
                    .frame(height: 12)
            }
        }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.08), value: lit)
        .accessibilityHidden(true)
    }

    private static func color(for index: Int) -> Color {
        index >= barCount - 2 ? .orange : .green
    }
}

#if DEBUG
/// Launch arguments for exercising recording without touch input (simulator):
/// `-PTStartRecording YES` starts a recording when the library appears, and
/// `-PTStopRecordingAfter <seconds>` presses Stop after that long.
extension DebugLaunchOptions {
    @MainActor private static var didStartRecording = false
    @MainActor private static var didStopRecording = false

    @MainActor
    static func consumeStartRecording() -> Bool {
        guard !didStartRecording, UserDefaults.standard.bool(forKey: "PTStartRecording") else { return false }
        didStartRecording = true
        return true
    }

    @MainActor
    static func consumeStopRecordingAfter() -> Double? {
        let delay = UserDefaults.standard.double(forKey: "PTStopRecordingAfter")
        guard !didStopRecording, delay > 0 else { return nil }
        didStopRecording = true
        return delay
    }
}
#endif
