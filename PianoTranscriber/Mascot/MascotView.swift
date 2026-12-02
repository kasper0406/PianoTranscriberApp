//
//  MascotView.swift
//  PianoTranscriber
//

import SwiftUI

/// The app icon's cat, drawn as vectors, with a state for each part of a transcription: the wave
/// runs into its left ear while it listens, the keys light up as it works out the notes, note
/// bars stream out of its right ear as it writes them down, and the keys flash once when it is
/// done. Idle, it is the icon.
///
/// Motion runs only while the view is on screen in an active scene, and never with Reduce
/// Motion, which shows each state still.
struct MascotView: View {
    enum Mood: Equatable {
        case idle
        /// `level` (0...1) is the microphone input while recording; nil while reading a file.
        case listening(level: Double?)
        /// `progress` is the model's, 0...1.
        case thinking(progress: Double)
        case writing
        case done
    }

    var mood: Mood

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var isOnScreen = false
    @State private var flash: Double = 0

    var body: some View {
        // Under Reduce Motion the wave does not follow the microphone either (the level meter does).
        let base = MascotPose(reduceMotion ? mood.steady : mood)
        var pose = base
        pose.flash = flash
        return AnimatedMascot(
            pose: pose,
            isMoving: isMoving,
            palette: .forScheme(colorScheme)
        )
        .animation(reduceMotion ? nil : .easeOut(duration: 0.4), value: base)
        .aspectRatio(1, contentMode: .fit)
        .onAppear { isOnScreen = true }
        .onDisappear { isOnScreen = false }
        .onChange(of: mood.kind) { _, kind in
            guard kind == .done, !reduceMotion else { return }
            withAnimation(.easeOut(duration: 0.08)) {
                flash = 1
            } completion: {
                withAnimation(.easeIn(duration: 0.22)) {
                    flash = 0
                }
            }
        }
        .accessibilityElement()
        .accessibilityLabel(accessibilityLabel)
        .accessibilityValue(accessibilityValue)
    }

    private var isMoving: Bool {
        guard !reduceMotion, isOnScreen, scenePhase == .active else { return false }
        switch mood {
        case .idle: return false
        case .listening, .thinking, .writing, .done: return true
        }
    }

    private var accessibilityLabel: Text {
        switch mood {
        case .idle: Text("Piano Transcriber cat")
        case .listening: Text("Listening")
        case .thinking: Text("Working out the notes")
        case .writing: Text("Writing them down")
        case .done: Text("Done")
        }
    }

    private var accessibilityValue: Text {
        switch mood {
        case .thinking(let progress):
            Text(min(max(progress, 0), 1), format: .percent.precision(.fractionLength(0)))
        case .writing, .done:
            Text(1, format: .percent.precision(.fractionLength(0)))
        case .idle, .listening:
            Text(verbatim: "")
        }
    }
}

extension MascotView.Mood {
    enum Kind: Hashable { case idle, listening, thinking, writing, done }

    var kind: Kind {
        switch self {
        case .idle: .idle
        case .listening: .listening
        case .thinking: .thinking
        case .writing: .writing
        case .done: .done
        }
    }

    /// The mood without what changes many times a second: listening shows a fixed wave rather
    /// than following the input level.
    var steady: Self {
        if case .listening = self { .listening(level: nil) } else { self }
    }

    /// The mood for a stage of the transcribing screen.
    init(stage: ProcessingStage, progress: Double) {
        switch stage {
        case .listening: self = .listening(level: nil)
        case .thinking: self = .thinking(progress: progress)
        case .writing: self = .writing
        case .done: self = .done
        }
    }
}

extension MascotPose {
    /// The still pose for `mood`, before the done flash.
    init(_ mood: MascotView.Mood) {
        let keys = Double(MascotArtwork.whiteKeyCount)
        switch mood {
        case .idle:
            self.init(litKeys: 0, accent: 1, wave: 1, waveAmplitude: 1, waveReach: 0, notes: 1)
        case .listening(let level):
            let amplitude = level.map { 0.3 + 0.9 * min(max($0, 0), 1) } ?? 0.8
            self.init(litKeys: 0, accent: 0, wave: 1, waveAmplitude: amplitude, waveReach: 1, notes: 0)
        case .thinking(let progress):
            let fraction = progress.isFinite ? min(max(progress, 0), 1) : 0
            self.init(litKeys: keys * fraction, accent: 0, wave: 0, waveAmplitude: 0.8, waveReach: 1, notes: 0, pulse: 1)
        case .writing, .done:
            self.init(litKeys: keys, accent: 0, wave: 0, waveAmplitude: 0.8, waveReach: 1, notes: 1)
        }
    }
}

/// Interpolates the pose between states; the clock moves the wave and the notes.
private struct AnimatedMascot: View, Animatable {
    var pose: MascotPose
    let isMoving: Bool
    let palette: MascotArtwork.Palette

    nonisolated var animatableData: MascotPose {
        get { pose }
        set { pose = newValue }
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: !isMoving)) { timeline in
            let time = isMoving ? timeline.date.timeIntervalSinceReferenceDate : nil
            Canvas { context, size in
                MascotArtwork.draw(pose, time: time, palette: palette, in: context, size: size)
            }
        }
    }
}
