//
//  RollDesign.swift
//  PianoTranscriber
//
//  The seam between the shared roll engine and a visual design. A design draws one frame into a
//  `GraphicsContext`, interprets the gestures the host recognises, and contributes options to the
//  transport. The host (`RollCanvasView`) owns the timeline, gesture recognition, safe areas and
//  accessibility; `RollPlayback` owns time. A design is a `RollDesign` class with a
//  `RollDesignID`: Waterfall, Editor and Ribbon.
//

import SwiftUI

/// The piano roll designs. The user's choice is stored under `storageKey`.
enum RollDesignID: String, CaseIterable, Identifiable, Sendable {
    /// Notes fall onto a keyboard. For watching a piece being played.
    case waterfall
    /// Fixed playhead, pitch gutter, velocity and pedal lanes. For checking and fixing.
    case editor
    /// Notes drawn as their sound (attack and decay). For hearing the shape of the music.
    case ribbon

    static let storageKey = "pianoRoll.design"
    static let `default` = RollDesignID.waterfall

    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .waterfall: "Waterfall"
        case .editor: "Editor"
        case .ribbon: "Ribbon"
        }
    }

    /// Designs that draw the score's bar and beat lines (and so offer the toggle).
    var showsBarLines: Bool { self != .ribbon }

    @MainActor
    func makeDesign(playback: RollPlayback) -> any RollDesign {
        switch self {
        case .waterfall: WaterfallDesign(playback: playback)
        case .editor: EditorDesign(playback: playback)
        case .ribbon: RibbonDesign(playback: playback)
        }
    }
}

/// Everything a design needs to draw one frame.
struct RollFrame {
    /// The canvas size: the whole screen area of the player (the roll is full-bleed).
    var size: CGSize
    /// What covers each edge of the canvas: safe areas (status bar, notch / Dynamic Island, home
    /// indicator) plus the floating chrome (navigation buttons, transport capsule). Backgrounds and
    /// moving content may run underneath; anything that must be read or tapped (a keyboard, a
    /// playhead, a locator) stays clear of them.
    var occupiedInsets: EdgeInsets
    /// The roll position in seconds (from `RollPlayback.position`).
    var position: Double
    var isPlaying: Bool
    /// Wall-clock time in seconds (`Date.timeIntervalSinceReferenceDate`), for animations that run
    /// in real time rather than music time (zoom easing).
    var time: TimeInterval
    var palette: RollPalette
    var reduceMotion: Bool
    /// Point size of key labels (follows Dynamic Type, capped by the host).
    var labelSize: CGFloat
    /// The printed score's bars to draw as bar and beat lines, nil when they are hidden or not
    /// known yet. Designs that show them draw them in the same pass as the notes.
    var bars: ScoreBars? = nil
    /// 0…1 while the bars fade in after they arrive.
    var barsOpacity: Double = 1

    /// The full height between the horizontal insets (notch / Dynamic Island in landscape).
    var contentRect: CGRect {
        CGRect(x: occupiedInsets.leading, y: 0,
               width: max(1, size.width - occupiedInsets.leading - occupiedInsets.trailing),
               height: size.height)
    }
}

/// Follows one finger from touch-down (see `RollDesign.beginDrag`). A drag that never moves
/// more than a few points is a tap: the design decides that in `ended`.
@MainActor
struct RollDragHandler {
    var changed: @MainActor (CGPoint) -> Void = { _ in }
    /// The finger lifted at a point, moving at a velocity in points per second.
    var ended: @MainActor (CGPoint, CGVector) -> Void = { _, _ in }
    /// The system took the touch, or a second finger turned it into a pinch.
    var cancelled: @MainActor () -> Void = {}
    /// The one direction this drag moves something in, if there is only one. A scroll the other
    /// way is not for it (a finger that moves the other way may still be a tap).
    var axis: Axis?
    /// Whether a mouse wheel, which only turns up and down, moves along a horizontal time axis.
    var wheelMovesAlongTime = false
}

extension RollDragHandler {
    /// Scrubs with the finger along a horizontal time axis (dragging left moves forward), with a
    /// coast after a flick.
    /// - Parameters:
    ///   - pixelsPerSecond: the design's current scale (a pinch may change it).
    ///   - onTap: a touch that did not move.
    ///   - onEnd: the finger is gone, before anything else happens because of it.
    static func scrub(from point: CGPoint, on playback: RollPlayback, pixelsPerSecond: @escaping @MainActor () -> CGFloat,
                      onTap: (@MainActor (CGPoint) -> Void)?, onEnd: @escaping @MainActor () -> Void) -> RollDragHandler {
        var hasStarted = false
        var last = point
        return RollDragHandler(
            changed: { location in
                if !hasStarted, hypot(location.x - point.x, location.y - point.y) > 6 {
                    hasStarted = true
                    playback.beginScrub()
                }
                if hasStarted {
                    playback.scrub(by: -Double((location.x - last.x) / pixelsPerSecond()))
                }
                last = location
            },
            ended: { location, velocity in
                onEnd()
                if hasStarted {
                    playback.endScrub(velocity: -Double(velocity.dx / pixelsPerSecond()))
                } else {
                    onTap?(location)
                }
            },
            cancelled: {
                onEnd()
                if hasStarted { playback.endScrub() }
            },
            axis: .horizontal
        )
    }

    /// Moves through the whole piece on a strip that shows all of it: touch to jump, drag to
    /// scrub. The jump waits until the touch is a tap or has moved, so the first finger of a pinch
    /// that starts here does not seek; a cancelled drag puts the position back.
    /// - Parameters:
    ///   - time: the time for a finger at `x` in the current layout, so a resize or rotation
    ///     mid-drag keeps the finger and the music together.
    ///   - onEnd: the finger is gone, before anything else happens because of it.
    static func timeline(from point: CGPoint, on playback: RollPlayback, time: @escaping @MainActor (_ x: CGFloat) -> Double,
                         onEnd: @escaping @MainActor () -> Void) -> RollDragHandler {
        let origin = playback.position
        var hasStarted = false
        return RollDragHandler(
            changed: { location in
                if !hasStarted, hypot(location.x - point.x, location.y - point.y) > 4 {
                    hasStarted = true
                    playback.beginScrub()
                }
                if hasStarted { playback.scrub(to: time(location.x)) }
            },
            ended: { location, _ in
                onEnd()
                if hasStarted {
                    playback.scrub(to: time(location.x))
                    playback.endScrub()
                } else {
                    playback.seek(to: time(location.x))
                }
            },
            cancelled: {
                onEnd()
                if hasStarted {
                    playback.scrub(to: origin)
                    playback.endScrub()
                }
            },
            axis: .horizontal
        )
    }
}

/// A group of mutually exclusive options a design adds to the transport's ••• menu.
///
/// Equatable on what the menu shows (not on `select`), so the menu can tell whether it needs to
/// be rebuilt; see `TransportMoreMenu`.
struct RollAccessorySection: Identifiable, Equatable {
    struct Option: Identifiable, Equatable {
        let id: String
        let title: LocalizedStringResource
    }

    let id: String
    let title: LocalizedStringResource
    let options: [Option]
    /// The checked option, nil when none applies (e.g. a manual zoom).
    let selectedID: String?
    let select: @MainActor (String) -> Void

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.id == rhs.id && lhs.title == rhs.title && lhs.options == rhs.options && lhs.selectedID == rhs.selectedID
    }
}

/// What the middle of the transport row shows.
enum RollTransportMiddle {
    /// The density scrubber with elapsed and remaining time (Waterfall).
    case scrubber
    /// The position to the hundredth of a second and the length (Editor; it scrubs on the roll).
    case preciseTime
    /// The current score dynamic and the time (Ribbon; it scrubs on its loudness strip).
    case dynamic
}

/// Colours a design lends the shared transport.
struct RollChromeStyle {
    var accent: RollColor
    var accentInk: RollColor
    /// Colours the scrubber's density bars by loudness.
    var densityRamp: VelocityRamp
}

/// A piano roll design. Implementations are `@Observable` classes: observed properties are the
/// ones that change what the host shows when the music is not moving (`needsAnimationFrames`,
/// menu state); per-frame drawing state stays `@ObservationIgnored`.
@MainActor
protocol RollDesign: AnyObject {
    var id: RollDesignID { get }

    /// True while the design animates on its own (zoom easing, a key still glowing from a tap,
    /// a gesture in progress), so the host keeps the timeline running while paused.
    var needsAnimationFrames: Bool { get }

    /// Draws one frame. Called on every timeline tick; may advance the design's own animations.
    func draw(in context: inout GraphicsContext, frame: RollFrame)

    /// A finger touched down at `point` (canvas coordinates of the last frame). Returns how to
    /// follow it, or nil to ignore the rest of the touch.
    func beginDrag(at point: CGPoint) -> RollDragHandler?

    /// A second finger landed: a pinch begins (see `RollPinch` for its direction).
    func beginPinch(_ pinch: RollPinch)
    /// Scales are relative to the start of the pinch.
    func pinch(_ pinch: RollPinch)
    func endPinch()

    func chromeStyle(in palette: RollPalette) -> RollChromeStyle
    var transportMiddle: RollTransportMiddle { get }
    /// The design's options for the ••• menu.
    var accessorySections: [RollAccessorySection] { get }
    /// Spoken after the time and sounding notes (e.g. "Keys C2 to C6").
    var accessibilitySummary: String? { get }

    /// Selects the note at `index` without playing it (VoiceOver's note navigation), if the design
    /// supports selection (the Editor).
    func selectNote(at index: Int)
}

extension RollDesign {
    func selectNote(at index: Int) {}
}

/// Keeps a design's timeline running for the frames it needs while the music is not moving: a
/// change made while paused (a selection, a pan) asks for frames with `request()`, and each
/// frame says with `publish(_:)` whether more are needed. Publishing happens after the frame,
/// never while drawing, so observed state is not mutated mid-render.
@MainActor
@Observable
final class RollAnimationGate {
    private(set) var isRunning = true
    @ObservationIgnored private var pending: Bool?

    func request() {
        pending = nil
        isRunning = true
    }

    func publish(_ running: Bool) {
        guard running != isRunning || pending != nil, pending != running else { return }
        pending = running
        Task { @MainActor [weak self] in
            guard let self, self.pending == running else { return }
            self.pending = nil
            self.isRunning = running
        }
    }
}

/// Keeps one design instance per id for the life of a player, so switching back and forth
/// keeps each design's zoom. Designs share the player's `RollPlayback`, so switching never
/// changes the position or whether it plays.
@MainActor
final class RollDesignStore {
    private var designs: [RollDesignID: any RollDesign] = [:]

    func design(for id: RollDesignID, playback: RollPlayback) -> any RollDesign {
        if let design = designs[id] { return design }
        let design = id.makeDesign(playback: playback)
        designs[id] = design
        return design
    }
}

/// `m:ss` (or `h:mm:ss`) for transport labels.
enum RollTimeFormat {
    static func short(_ seconds: Double) -> String {
        let total = Int(max(0, seconds).rounded(.down))
        let hours = total / 3600
        let minutes = (total % 3600) / 60
        let secs = total % 60
        return hours > 0
            ? String(format: "%d:%02d:%02d", hours, minutes, secs)
            : String(format: "%d:%02d", minutes, secs)
    }

    /// `m:ss.hh` (hundredths, truncated) for the Editor's readout.
    static func precise(_ seconds: Double) -> String {
        let hundredths = Int((max(0, seconds) * 100).rounded(.down))
        let minutes = hundredths / 6000
        let rest = hundredths % 6000
        return String(format: "%d:%02d.%02d", minutes, rest / 100, rest % 100)
    }

    /// `m:ss.t` (tenths, truncated) for fine ruler labels.
    static func tenths(_ seconds: Double) -> String {
        let tenths = Int((max(0, seconds) * 10 + 1e-6).rounded(.down))
        let minutes = tenths / 600
        let rest = tenths % 600
        return String(format: "%d:%02d.%d", minutes, rest / 10, rest % 10)
    }

    /// "1 minute, 5 seconds" for VoiceOver.
    static func spoken(_ seconds: Double) -> String {
        Duration.seconds(max(0, seconds).rounded(.down))
            .formatted(.units(allowed: [.hours, .minutes, .seconds], width: .wide))
    }
}
