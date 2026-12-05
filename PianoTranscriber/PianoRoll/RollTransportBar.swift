//
//  RollTransportBar.swift
//  PianoTranscriber
//
//  The transport floats over the full-bleed roll as glass: a capsule with restart, play/pause in
//  the design's accent and the density scrubber with elapsed / remaining time, beside a round ••• menu
//  (audio source, the design's options and, once there is more than one, the design picker).
//  Portrait (and iPad): a capsule above the home indicator. Landscape on iPhone: a slim one-line
//  capsule in the navigation bar row, so the keyboard keeps the scarce height.
//  Liquid Glass (`glassEffect`, `GlassEffectContainer`) on iOS 26+, `.ultraThinMaterial` before.
//

import SwiftUI

extension View {
    /// Liquid Glass in `shape` on iOS 26+, an ultra-thin material with a hairline edge before.
    @ViewBuilder
    func floatingGlass<S: Shape>(in shape: S, interactive: Bool = false) -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(interactive ? .regular.interactive() : .regular, in: shape)
        } else {
            background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(.separator, lineWidth: 0.5))
        }
    }
}

/// Groups glass shapes so they render (and morph) together on iOS 26+.
struct FloatingGlassGroup<Content: View>: View {
    var spacing: CGFloat
    @ViewBuilder var content: Content

    var body: some View {
        if #available(iOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) { content }
        } else {
            content
        }
    }
}

struct RollTransportBar: View {
    let playback: RollPlayback
    let design: any RollDesign
    @Binding var audioSelection: AudioSelector
    @Binding var designSelection: RollDesignID
    /// EXPERIMENT: sampled or modelled piano.
    @Binding var instrument: PlaybackInstrument
    /// One 44 pt line for the navigation bar row (landscape iPhone) instead of the taller capsule.
    var isSlim = false

    @Environment(\.colorScheme) private var colorScheme

    /// Minimum tap target.
    private static let target: CGFloat = 44

    var body: some View {
        let style = design.chromeStyle(in: RollPalette.resolve(colorScheme))
        FloatingGlassGroup(spacing: 8) {
            if isSlim {
                HStack(spacing: 8) {
                    capsule(style: style, inlineAudio: false)
                    moreMenu(inlineAudio: false)
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        capsule(style: style, inlineAudio: true)
                        moreMenu(inlineAudio: true)
                    }
                    HStack(spacing: 8) {
                        capsule(style: style, inlineAudio: false)
                        moreMenu(inlineAudio: false)
                    }
                }
            }
        }
    }

    private func capsule(style: RollChromeStyle, inlineAudio: Bool) -> some View {
        HStack(spacing: isSlim ? 2 : 4) {
            Button {
                playback.restart()
            } label: {
                Image(systemName: "backward.end.fill")
                    .font(.system(size: 15, weight: .semibold))
                    .frame(width: Self.target, height: Self.target)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(playback.displayPosition == 0 && !playback.isPlaying)
            .accessibilityLabel("Back to Start")

            Button {
                playback.togglePlayback()
            } label: {
                let diameter: CGFloat = isSlim ? 36 : 44
                Image(systemName: playback.showsPause ? "pause.fill" : "play.fill")
                    .font(.system(size: isSlim ? 16 : 19, weight: .semibold))
                    .foregroundStyle(style.accentInk.color)
                    .offset(x: playback.showsPause ? 0 : 1.5)
                    .frame(width: diameter, height: diameter)
                    .background(style.accent.color, in: Circle())
                    .frame(width: Self.target, height: Self.target)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(playback.showsPause ? "Pause" : "Play")

            switch design.transportMiddle {
            case .scrubber:
                scrubber(style: style)
            case .preciseTime:
                preciseTime
            case .dynamic:
                dynamic(style: style)
            }

            if inlineAudio {
                audioPicker
                    .pickerStyle(.segmented)
                    .fixedSize()
                    .padding(.leading, 6)
            }
        }
        .padding(.leading, isSlim ? 2 : 4)
        .padding(.trailing, isSlim ? 14 : 18)
        .frame(height: isSlim ? Self.target : 58)
        .floatingGlass(in: Capsule())
    }

    @ViewBuilder
    private func scrubber(style: RollChromeStyle) -> some View {
        let elapsed = Text(RollTimeFormat.short(playback.displayPosition))
        let remaining = Text(verbatim: "-" + RollTimeFormat.short(playback.duration - playback.displayPosition))
        if isSlim {
            HStack(spacing: 8) {
                elapsed.timeLabel()
                RollScrubber(playback: playback, ramp: style.densityRamp)
                    .frame(minWidth: 140, idealWidth: 300, maxWidth: .infinity)
                    .frame(height: 22)
                remaining.timeLabel()
            }
        } else {
            VStack(spacing: 0) {
                RollScrubber(playback: playback, ramp: style.densityRamp)
                    .frame(height: 24)
                HStack {
                    elapsed
                    Spacer(minLength: 8)
                    remaining
                }
                .timeLabel()
            }
            .frame(minWidth: 150, idealWidth: 280, maxWidth: .infinity)
        }
    }

    /// Editor: the position to the hundredth and the length.
    @ViewBuilder
    private var preciseTime: some View {
        let position = Text(RollTimeFormat.precise(playback.displayPosition))
            .font(.system(size: isSlim ? 15 : 17, weight: .semibold))
            .monospacedDigit()
            .lineLimit(1)
        let length = Text("of \(RollTimeFormat.short(playback.duration))").timeLabel()
        Group {
            if isSlim {
                HStack(alignment: .firstTextBaseline, spacing: 6) { position; length }
            } else {
                VStack(alignment: .leading, spacing: 0) { position; length }
            }
        }
        .padding(.leading, 6)
        .frame(minWidth: isSlim ? 150 : 110, maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Position"))
        .accessibilityValue(Text("\(RollTimeFormat.spoken(playback.displayPosition)) of \(RollTimeFormat.spoken(playback.duration))"))
    }

    /// Ribbon: the score dynamic in effect, and the time.
    @ViewBuilder
    private func dynamic(style: RollChromeStyle) -> some View {
        let current = playback.model.dynamic(at: playback.displayPosition)
        let marking = Text(verbatim: current?.marking ?? "–")
            .font(.system(size: isSlim ? 19 : 22, weight: .bold, design: .serif).italic())
            .foregroundStyle(style.accent.color)
            .lineLimit(1)
            .frame(minWidth: 30, alignment: .leading)
        let time = Text(verbatim: RollTimeFormat.short(playback.displayPosition) + " / " + RollTimeFormat.short(playback.duration))
            .timeLabel()
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            marking
            time
        }
        .padding(.leading, 6)
        .frame(minWidth: isSlim ? 150 : 110, maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("Dynamic"))
        .accessibilityValue(Text(current?.spokenName ?? String(localized: "none")))
    }

    private func moreMenu(inlineAudio: Bool) -> some View {
        let design = design
        return TransportMoreMenu(
            model: TransportMoreMenu.Model(
                inlineAudio: inlineAudio,
                isSlim: isSlim,
                sections: design.accessorySections,
                audioSelection: audioSelection,
                designSelection: designSelection,
                instrument: instrument
            ),
            setAudio: { audioSelection = $0 },
            setDesign: { designSelection = $0 },
            selectOption: { sectionID, optionID in
                design.accessorySections.first { $0.id == sectionID }?.select(optionID)
            },
            setInstrument: { instrument = $0 }
        )
        // Skips the menu's body while only the clock advances (see `TransportMoreMenu`).
        .equatable()
    }

    private var audioPicker: some View {
        AudioSourcePicker(selection: $audioSelection)
    }
}

private struct AudioSourcePicker: View {
    @Binding var selection: AudioSelector

    var body: some View {
        Picker("Audio", selection: $selection) {
            Text("Midi").tag(AudioSelector.midi)
            Text("Original").tag(AudioSelector.original)
            Text("Mix").tag(AudioSelector.mix)
        }
    }
}

/// The round ••• menu: audio source, the design's options and the design picker.
///
/// It lives in its own view, with only plain values as input, because the transport bar's body
/// is re-evaluated ~10x a second while playing (time labels, scrubber, dynamic). A `Menu` whose
/// content is rebuilt while its UIKit context menu is open drops taps, so selecting an item did
/// nothing during playback. The bar wraps this in `.equatable()`: `==` compares `model` only
/// (never the closures), so the body does not run again until something the menu shows changes.
struct TransportMoreMenu: View, Equatable {
    /// Everything the menu shows. Nothing here depends on the playback position.
    struct Model: Equatable {
        var inlineAudio: Bool
        var isSlim: Bool
        var sections: [RollAccessorySection]
        var audioSelection: AudioSelector
        var designSelection: RollDesignID
        var designs: [RollDesignID] = RollDesignID.available
        var instrument: PlaybackInstrument = .sampled
    }

    nonisolated let model: Model
    let setAudio: @MainActor (AudioSelector) -> Void
    let setDesign: @MainActor (RollDesignID) -> Void
    let selectOption: @MainActor (_ sectionID: String, _ optionID: String) -> Void
    var setInstrument: @MainActor (PlaybackInstrument) -> Void = { _ in }

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool { lhs.model == rhs.model }

    private var size: CGFloat { model.isSlim ? 44 : 58 }

    var body: some View {
        Menu {
            if !model.inlineAudio {
                AudioSourcePicker(selection: Binding(get: { model.audioSelection }, set: setAudio))
                    .pickerStyle(.inline)
            }
            Section("Instrument") {
                Picker("Instrument", selection: Binding(get: { model.instrument }, set: setInstrument)) {
                    ForEach(PlaybackInstrument.allCases) { instrument in
                        Text(instrument.title).tag(instrument)
                    }
                }
                .pickerStyle(.inline)
            }
            ForEach(model.sections) { section in
                Section {
                    ForEach(section.options) { option in
                        Button {
                            selectOption(section.id, option.id)
                        } label: {
                            if option.id == section.selectedID {
                                Label { Text(option.title) } icon: { Image(systemName: "checkmark") }
                            } else {
                                Text(option.title)
                            }
                        }
                    }
                } header: {
                    Text(section.title)
                }
            }
            if model.designs.count > 1 {
                Picker("Design", selection: Binding(get: { model.designSelection }, set: setDesign)) {
                    ForEach(model.designs) { id in
                        Text(id.title).tag(id)
                    }
                }
                .pickerStyle(.inline)
            }
        } label: {
            Image(systemName: "ellipsis")
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(.primary)
                .frame(width: size, height: size)
                .contentShape(Circle())
                .floatingGlass(in: Circle(), interactive: true)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("More Options")
    }
}

private extension View {
    func timeLabel() -> some View {
        font(.caption.weight(.medium))
            .monospacedDigit()
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .accessibilityHidden(true)
    }
}

/// The position slider: the piece's note density as bars (coloured by loudness, played part
/// solid), with a thumb. Drag anywhere to seek; VoiceOver sees a standard slider.
struct RollScrubber: View {
    let playback: RollPlayback
    let ramp: VelocityRamp

    @Environment(\.colorScheme) private var colorScheme
    @State private var isDragging = false
    /// Resets when the drag ends or is cancelled (SwiftUI's `onEnded` is not called on cancel).
    @GestureState private var isTouching = false
    @State private var width: CGFloat = 0

    private static let inset: CGFloat = 7

    var body: some View {
        let position = playback.displayPosition
        let duration = playback.duration
        let density = playback.model.density
        let chrome = RollPalette.resolve(colorScheme).chrome
        Canvas { context, size in
            let width = size.width - 2 * Self.inset
            guard width > 0 else { return }
            let mid = size.height / 2
            let playedX = Self.inset + (duration > 0 ? CGFloat(position / duration) : 0) * width
            // Merge the 0.5 s bins into columns at least 2.5 pt wide.
            let binCount = density.counts.count
            let columns = max(1, min(binCount, Int(width / 2.5)))
            let columnWidth = width / CGFloat(columns)
            for column in 0..<columns {
                let first = column * binCount / columns
                let last = max(first + 1, (column + 1) * binCount / columns)
                var count = 0
                var velocity = 0
                for bin in first..<min(last, binCount) {
                    count = max(count, density.counts[bin])
                    velocity = max(velocity, density.maxVelocities[bin])
                }
                guard count > 0 else { continue }
                let barHeight = max(2, (size.height - 6) * CGFloat(pow(Double(count) / Double(density.maxCount), 0.6)))
                let x = Self.inset + CGFloat(column) * columnWidth
                var bar = Path()
                WaterfallDesign.addRoundedRect(&bar, CGRect(x: x + 0.4, y: mid - barHeight / 2, width: max(1, columnWidth - 0.8), height: barHeight), radius: 1)
                let isPlayed = x + columnWidth <= playedX
                var barContext = context
                barContext.opacity = isPlayed ? 1 : 0.35
                barContext.fill(bar, with: .color(ramp[velocity].color))
            }
            let thumb = Path(ellipseIn: CGRect(x: playedX - 6.5, y: mid - 6.5, width: 13, height: 13))
            var shadowed = context
            shadowed.addFilter(.shadow(color: chrome.shadow.color, radius: 2, y: 1))
            shadowed.fill(thumb, with: .color(chrome.thumb.color))
            context.stroke(thumb, with: .color(chrome.separator.color), lineWidth: 0.5)
        }
        .contentShape(Rectangle())
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .gesture(
            DragGesture(minimumDistance: 0)
                .updating($isTouching) { _, state, _ in state = true }
                .onChanged { value in
                    if !isDragging {
                        isDragging = true
                        playback.beginScrub()
                    }
                    playback.scrub(to: time(at: value.location.x))
                }
                .onEnded { _ in
                    finishScrub()
                }
        )
        .onChange(of: isTouching) { _, touching in
            if !touching { finishScrub() }
        }
        // Rotating mid-drag can remove this scrubber (portrait capsule to landscape slim bar).
        .onDisappear { finishScrub() }
        .accessibilityRepresentation {
            Slider(value: Binding(get: { playback.displayPosition }, set: { playback.seek(to: $0) }),
                   in: 0...max(duration, 0.01)) {
                Text("Position")
            }
            .accessibilityValue(Text("\(RollTimeFormat.spoken(position)) of \(RollTimeFormat.spoken(duration))"))
        }
    }

    /// Ends this scrubber's scrub once, however the drag finished.
    private func finishScrub() {
        guard isDragging else { return }
        isDragging = false
        playback.endScrub()
    }

    private func time(at x: CGFloat) -> Double {
        let usable = width - 2 * Self.inset
        guard usable > 0 else { return 0 }
        return Double((x - Self.inset) / usable) * playback.duration
    }
}
