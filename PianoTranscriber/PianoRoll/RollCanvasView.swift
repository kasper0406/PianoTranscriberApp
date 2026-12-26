//
//  RollCanvasView.swift
//  PianoTranscriber
//
//  Hosts a `RollDesign`: a `Canvas` redrawn by `TimelineView(.animation)` while the music moves
//  (or the design animates), gesture recognition (a SwiftUI drag plus the bridged directional
//  pinch, see `RollPinchGesture.swift`), safe areas and accessibility.
//

import SwiftUI

struct RollCanvasView: View {
    let playback: RollPlayback
    let design: any RollDesign
    /// The printed score's bars, if known (nil: none to draw).
    var bars: RollBarsSource? = nil

    @AppStorage(RollBarsSource.visibilityKey) private var showsBarLines = true
    /// True for the moment newly arrived bars fade in, so a paused roll keeps drawing.
    @State private var isFadingInBars = false
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ScaledMetric(relativeTo: .caption2) private var scaledLabelSize: CGFloat = 11
    @State private var gestures = GestureTracker()
    @GestureState private var isTouching = false
    @State private var safeFrame: CGRect = .zero
    @State private var fullFrame: CGRect = .zero
    /// The note VoiceOver's note navigation is on (an index into the model).
    @State private var navigatedNote: Int?

    /// Insets between the unobstructed frame (this view, inside the safe areas and the floating
    /// chrome's `safeAreaInset`s) and the full-bleed canvas.
    private var occupiedInsets: EdgeInsets {
        guard !safeFrame.isEmpty, !fullFrame.isEmpty else { return EdgeInsets() }
        return EdgeInsets(top: max(0, safeFrame.minY - fullFrame.minY), leading: max(0, safeFrame.minX - fullFrame.minX),
                          bottom: max(0, fullFrame.maxY - safeFrame.maxY), trailing: max(0, fullFrame.maxX - safeFrame.maxX))
    }

    /// Key labels follow Dynamic Type up to here; beyond it labels thin out instead (see `OctaveLabels`).
    private static let maximumLabelSize: CGFloat = 16

    var body: some View {
        // The roll is full-bleed: it runs under the status bar, the floating navigation buttons,
        // the transport and the notch. The design gets the covered insets (measured as the
        // difference between this safe-area-respecting frame and the canvas frame; a view that
        // ignores the safe area reports zero insets itself) and keeps essentials clear of them.
        Color.clear
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { safeFrame = $0 }
            .overlay {
                canvas(insets: occupiedInsets)
                    .contentShape(Rectangle())
                    .gesture(dragGesture)
                    .gesture(pinchGesture)
                    .gesture(scrollGesture(.trackpad))
                    .gesture(scrollGesture(.wheel))
                    .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { fullFrame = $0 }
                    .ignoresSafeArea(.container)
            }
        .onChange(of: isTouching) { _, touching in
            if !touching { gestures.touchEnded() }
        }
        .onChange(of: design.id) {
            // A design switched mid-touch: close the old design's drag and pinch.
            gestures.cancelAll()
        }
        .onDisappear { gestures.cancelAll() }
        .onChange(of: reduceMotion, initial: true) { _, value in
            playback.reduceMotion = value
        }
        .accessibilityElement()
        .accessibilityLabel(Text("Piano roll"))
        .accessibilityIdentifier("piano-roll-\(design.id.rawValue)")
        .accessibilityValue(Text(accessibilityValue))
        .accessibilityHint(Text("Swipe up or down to move 5 seconds."))
        .accessibilityAddTraits(.updatesFrequently)
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: playback.skip(by: 5)
            case .decrement: playback.skip(by: -5)
            @unknown default: break
            }
        }
        .accessibilityAction(named: Text("Next note")) { moveToNote(forward: true) }
        .accessibilityAction(named: Text("Previous note")) { moveToNote(forward: false) }
    }

    // MARK: - Note navigation (VoiceOver)

    private func moveToNote(forward: Bool) {
        let model = playback.model
        let position = playback.position
        let current = RollNoteNavigation.validated(navigatedNote, in: model, position: position, isPlaying: playback.isPlaying)
        let target = forward
            ? RollNoteNavigation.next(in: model, current: current, position: position)
            : RollNoteNavigation.previous(in: model, current: current, position: position)
        guard let target else {
            AccessibilityNotification.Announcement(forward ? String(localized: "No later note") : String(localized: "No earlier note")).post()
            return
        }
        let note = model.notes[target]
        navigatedNote = target
        playback.seek(to: note.onset)
        design.selectNote(at: target)
        AccessibilityNotification.Announcement(note.spokenDescription).post()
    }

    private func canvas(insets: EdgeInsets) -> some View {
        // Reading these here (not only inside the Canvas closure) makes the view update when
        // the position is moved while paused, even though the timeline is paused.
        let paused = !(playback.isMoving || design.needsAnimationFrames || isFadingInBars)
        let palette = RollPalette.resolve(colorScheme)
        let labelSize = min(scaledLabelSize, Self.maximumLabelSize)
        let reduceMotion = reduceMotion
        let shownBars = shownBars
        let barsArrival = bars?.arrivalTime ?? 0
        // Fading from the moment the bars arrive (before the timer below has started), so the
        // first frame with them is not drawn opaque; once settled they are opaque whatever the
        // paused timeline's date.
        let isFading = !reduceMotion
            && (isFadingInBars || Date.timeIntervalSinceReferenceDate - barsArrival < Self.barsFadeDuration)
        return TimelineView(.animation(minimumInterval: nil, paused: paused)) { timeline in
            let position = playback.position
            let isPlaying = playback.isPlaying
            let time = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, size in
                var frame = RollFrame(size: size, occupiedInsets: insets, position: position, isPlaying: isPlaying,
                                      time: time, palette: palette, reduceMotion: reduceMotion, labelSize: labelSize)
                frame.bars = shownBars
                frame.barsOpacity = isFading ? min(1, max(0, (time - barsArrival) / Self.barsFadeDuration)) : 1
                design.draw(in: &context, frame: frame)
            }
        }
        // One timer per arrival; a newer arrival cancels the older timer.
        .task(id: barsArrival) {
            guard barsArrival > 0, !reduceMotion else { return }
            isFadingInBars = true
            guard (try? await Task.sleep(for: .seconds(Self.barsFadeDuration + 0.05))) != nil else { return }
            isFadingInBars = false
        }
    }

    private static let barsFadeDuration = 0.4

    /// The bars the design draws: nil when the user hides them or the design has none.
    private var shownBars: ScoreBars? {
        guard showsBarLines, design.id.showsBarLines, let bars = bars?.bars, !bars.isEmpty else { return nil }
        return bars
    }

    // MARK: - Gestures

    private var dragGesture: some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .updating($isTouching) { _, state, _ in state = true }
            .onChanged { value in
                gestures.dragChanged(start: value.startLocation, location: value.location, design: design)
            }
            .onEnded { value in
                gestures.dragEnded(start: value.startLocation, location: value.location,
                                   velocity: CGVector(dx: value.velocity.width, dy: value.velocity.height), design: design)
            }
    }

    private var pinchGesture: DirectionalPinchGesture {
        DirectionalPinchGesture(
            began: { pinch in gestures.pinchBegan(pinch, design: design) },
            changed: { pinch in gestures.pinchChanged(pinch) },
            ended: { gestures.pinchEnded() }
        )
    }

    private func scrollGesture(_ input: RollScrollInput) -> RollScrollGesture {
        RollScrollGesture(
            input: input,
            began: { pointer in gestures.scrollBegan(at: pointer, input: input, design: design) },
            changed: { translation in gestures.scrollChanged(translation) },
            ended: { velocity in gestures.scrollEnded(velocity: velocity) },
            cancelled: { gestures.scrollCancelled() }
        )
    }

    private var accessibilityValue: String {
        let position = playback.displayPosition
        var parts = [String(localized: "\(RollTimeFormat.spoken(position)) of \(RollTimeFormat.spoken(playback.duration))")]
        let model = playback.model
        if let index = RollNoteNavigation.validated(navigatedNote, in: model, position: position, isPlaying: playback.isPlaying) {
            parts.append(String(localized: "Note \(model.notes[index].spokenDescription)"))
        }
        let sounding = model.soundingNotes(at: position)
        if !sounding.isEmpty {
            let names = sounding.prefix(6).map { PianoKeys.name($0.key) }.joined(separator: ", ")
            parts.append(String(localized: "Playing \(names)"))
        }
        if let bar = shownBars?.bar(at: position) {
            if bar.isPickup {
                parts.append(String(localized: "Pickup bar"))
            } else if bar.pass == 2 {
                parts.append(String(localized: "Bar \(bar.printedNumber), second time"))
            } else if bar.pass == 1 {
                parts.append(String(localized: "Bar \(bar.printedNumber), first time"))
            } else {
                parts.append(String(localized: "Bar \(bar.printedNumber)"))
            }
        }
        if let summary = design.accessibilitySummary {
            parts.append(summary)
        }
        return parts.joined(separator: ". ")
    }
}

/// Turns the drag and pinch callbacks into the design's touch-down / move / up / pinch calls,
/// like pointer events: a pinch cancels the one-finger drag it started from, and the remaining
/// finger is ignored until it lifts. Every path that ends a touch is idempotent.
@MainActor
private final class GestureTracker {
    private var handler: RollDragHandler?
    private var dragStart: CGPoint?
    /// The design receiving the current pinch.
    private var pinchingDesign: (any RollDesign)?
    private var isPinching: Bool { pinchingDesign != nil }
    private var ignoresDrag = false
    /// The scroll in progress, if any. Whichever of drag, pinch and scroll starts last wins.
    private var scroll: RollScrollTracker?

    func dragChanged(start: CGPoint, location: CGPoint, design: any RollDesign) {
        if dragStart != start {
            // A new touch (the previous one may have been cancelled without an end).
            handler?.cancelled()
            scrollCancelled()
            dragStart = start
            ignoresDrag = isPinching
            handler = isPinching ? nil : design.beginDrag(at: start)
        }
        guard !isPinching, !ignoresDrag else { return }
        handler?.changed(location)
    }

    func dragEnded(start: CGPoint, location: CGPoint, velocity: CGVector, design: any RollDesign) {
        if dragStart != start, !isPinching {
            handler?.cancelled()
            handler = design.beginDrag(at: start)
            ignoresDrag = false
        }
        if !isPinching, !ignoresDrag {
            handler?.ended(location, velocity)
        }
        reset()
    }

    func pinchBegan(_ pinch: RollPinch, design: any RollDesign) {
        pinchEnded()
        scrollCancelled()
        handler?.cancelled()
        handler = nil
        ignoresDrag = true
        pinchingDesign = design
        design.beginPinch(pinch)
    }

    func pinchChanged(_ pinch: RollPinch) {
        pinchingDesign?.pinch(pinch)
    }

    func pinchEnded() {
        guard let design = pinchingDesign else { return }
        pinchingDesign = nil
        design.endPinch()
    }

    func scrollBegan(at pointer: CGPoint, input: RollScrollInput, design: any RollDesign) {
        scrollCancelled()
        guard !isPinching else { return }
        handler?.cancelled()
        handler = nil
        ignoresDrag = true
        scroll = RollScrollTracker(at: pointer, input: input, design: design)
    }

    func scrollChanged(_ translation: CGPoint) {
        scroll?.scroll(by: translation)
    }

    func scrollEnded(velocity: CGVector) {
        let ending = scroll
        scroll = nil
        ending?.end(velocity: velocity)
    }

    func scrollCancelled() {
        let ending = scroll
        scroll = nil
        ending?.cancel()
    }

    /// The drag ended or was cancelled (e.g. when the pinch took the touches): close its handler.
    /// The pinch reports its own end through the UIKit recognizer.
    func touchEnded() {
        handler?.cancelled()
        reset()
    }

    /// Cancels the open drag and ends the open pinch (e.g. the design was switched).
    func cancelAll() {
        handler?.cancelled()
        reset()
        pinchEnded()
        scrollCancelled()
    }

    private func reset() {
        handler = nil
        dragStart = nil
        ignoresDrag = false
    }
}
