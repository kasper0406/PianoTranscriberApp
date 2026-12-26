//
//  RollPinchGesture.swift
//  PianoTranscriber
//
//  A pinch that knows its direction. SwiftUI's `MagnifyGesture` reports only a scale, so the
//  canvas host bridges a `UIPinchGestureRecognizer` (via `UIGestureRecognizerRepresentable`)
//  and reads the two touches itself: fingers placed side by side pinch horizontally, one above
//  the other vertically, anything in between both ways. Every design receives the result
//  through `RollDesign.beginPinch(_:)` / `pinch(_:)`; the Editor zooms pitch with a vertical
//  pinch and time otherwise. Ported from the prototype's `gestures()` (`startPinch`).
//

import SwiftUI
import UIKit

/// The direction of a pinch, fixed when the second finger lands.
enum RollPinchAxis: Sendable, Equatable {
    case horizontal
    case vertical
    /// Diagonal: no dominant direction.
    case both
}

/// One update of a pinch, in the canvas's coordinates.
struct RollPinch: Equatable, Sendable {
    /// The midpoint of the two fingers when the pinch began.
    var anchor: CGPoint
    var axis: RollPinchAxis
    /// Finger distance relative to the start.
    var scale: CGFloat
    /// Horizontal finger spread relative to the start (1 when the fingers started too close
    /// horizontally to measure it).
    var scaleX: CGFloat
    /// Vertical finger spread relative to the start (likewise).
    var scaleY: CGFloat

    /// The scale a one-dimensional zoom should use: the spread along the pinch's axis, or the
    /// finger distance for a diagonal pinch.
    var axisScale: CGFloat {
        switch axis {
        case .horizontal: scaleX
        case .vertical: scaleY
        case .both: scale
        }
    }
}

/// Turns two touch locations into `RollPinch` values. Pure, so the direction logic is testable.
struct DirectionalPinchTracker: Equatable, Sendable {
    /// One spread must exceed the other by this factor for the pinch to have a direction.
    static let dominance: CGFloat = 1.4
    /// Spreads below this (points) at the start are too small to scale along.
    static let minimumSpread: CGFloat = 20

    let anchor: CGPoint
    let axis: RollPinchAxis
    private let startDX: CGFloat
    private let startDY: CGFloat
    private let startDistance: CGFloat

    init(_ a: CGPoint, _ b: CGPoint) {
        startDX = abs(a.x - b.x)
        startDY = abs(a.y - b.y)
        startDistance = max(1, hypot(startDX, startDY))
        anchor = CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
        if startDX > Self.dominance * startDY {
            axis = .horizontal
        } else if startDY > Self.dominance * startDX {
            axis = .vertical
        } else {
            axis = .both
        }
    }

    var start: RollPinch { RollPinch(anchor: anchor, axis: axis, scale: 1, scaleX: 1, scaleY: 1) }

    func pinch(_ a: CGPoint, _ b: CGPoint) -> RollPinch {
        let dx = abs(a.x - b.x)
        let dy = abs(a.y - b.y)
        return RollPinch(anchor: anchor, axis: axis, scale: max(1, hypot(dx, dy)) / startDistance,
                         scaleX: startDX > Self.minimumSpread ? max(dx, 1) / startDX : 1,
                         scaleY: startDY > Self.minimumSpread ? max(dy, 1) / startDY : 1)
    }
}

extension RollPinch {
    /// A pinch on a trackpad, which reports how far but not where the fingers are: it has no
    /// direction, and zooms around the pointer.
    static func trackpad(scale: CGFloat, at pointer: CGPoint) -> RollPinch {
        RollPinch(anchor: pointer, axis: .both, scale: scale, scaleX: scale, scaleY: scale)
    }
}

/// The UIKit pinch, bridged into the canvas host. It recognises alongside the host's SwiftUI
/// drag (the host decides that a pinch cancels the one-finger drag it began from).
struct DirectionalPinchGesture: UIGestureRecognizerRepresentable {
    var began: @MainActor (RollPinch) -> Void
    var changed: @MainActor (RollPinch) -> Void
    var ended: @MainActor () -> Void

    @MainActor
    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var tracker: DirectionalPinchTracker?
        /// Where the pointer was when a trackpad pinch began.
        var trackpadAnchor: CGPoint?

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                               shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer) -> Bool {
            true
        }
    }

    func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator {
        Coordinator()
    }

    func makeUIGestureRecognizer(context: Context) -> UIPinchGestureRecognizer {
        let recognizer = UIPinchGestureRecognizer()
        recognizer.delegate = context.coordinator
        return recognizer
    }

    func handleUIGestureRecognizerAction(_ recognizer: UIPinchGestureRecognizer, context: Context) {
        let coordinator = context.coordinator
        switch recognizer.state {
        case .began, .changed:
            // A trackpad's fingers are not touches.
            if recognizer.numberOfTouches == 0, coordinator.tracker == nil {
                if let anchor = coordinator.trackpadAnchor {
                    changed(.trackpad(scale: recognizer.scale, at: anchor))
                } else {
                    let anchor = context.converter.localLocation
                    coordinator.trackpadAnchor = anchor
                    began(.trackpad(scale: recognizer.scale, at: anchor))
                }
                return
            }
            // Lifting one finger keeps the pinch alive with a single touch: hold the last value.
            guard recognizer.numberOfTouches >= 2, let view = recognizer.view else { return }
            // Touch locations come in the recognizer's view; shift them into the SwiftUI view's
            // local space by the difference between the two centroids.
            let centroid = recognizer.location(in: view)
            let local = context.converter.localLocation
            let dx = local.x - centroid.x
            let dy = local.y - centroid.y
            let first = recognizer.location(ofTouch: 0, in: view)
            let second = recognizer.location(ofTouch: 1, in: view)
            let a = CGPoint(x: first.x + dx, y: first.y + dy)
            let b = CGPoint(x: second.x + dx, y: second.y + dy)
            if let tracker = coordinator.tracker {
                changed(tracker.pinch(a, b))
            } else {
                let tracker = DirectionalPinchTracker(a, b)
                coordinator.tracker = tracker
                began(tracker.start)
            }
        case .ended, .cancelled, .failed:
            if coordinator.tracker != nil || coordinator.trackpadAnchor != nil {
                coordinator.tracker = nil
                coordinator.trackpadAnchor = nil
                ended()
            }
        default:
            break
        }
    }
}

/// Scrolling with a trackpad or a mouse wheel over the roll, reported like a drag that starts at
/// the pointer. Touches are left to the host's own drag. A trackpad scrolls continuously, a mouse
/// wheel in steps: each needs a gesture of its own to be told apart.
struct RollScrollGesture: UIGestureRecognizerRepresentable {
    var input: RollScrollInput
    var began: @MainActor (_ pointer: CGPoint) -> Void
    var changed: @MainActor (_ translation: CGPoint) -> Void
    /// The velocity is in points per second.
    var ended: @MainActor (_ velocity: CGVector) -> Void
    var cancelled: @MainActor () -> Void

    func makeUIGestureRecognizer(context: Context) -> UIPanGestureRecognizer {
        let recognizer = UIPanGestureRecognizer()
        recognizer.allowedScrollTypesMask = input == .wheel ? .discrete : .continuous
        recognizer.allowedTouchTypes = []
        return recognizer
    }

    func handleUIGestureRecognizerAction(_ recognizer: UIPanGestureRecognizer, context: Context) {
        switch recognizer.state {
        case .began:
            began(context.converter.localLocation)
            changed(recognizer.translation(in: recognizer.view))
        case .changed:
            changed(recognizer.translation(in: recognizer.view))
        case .ended:
            changed(recognizer.translation(in: recognizer.view))
            let velocity = recognizer.velocity(in: recognizer.view)
            ended(CGVector(dx: velocity.x, dy: velocity.y))
        case .cancelled, .failed:
            cancelled()
        default:
            break
        }
    }
}

enum RollScrollInput: Sendable {
    case trackpad
    case wheel
}

/// Follows one scroll as the drag it stands for.
@MainActor
struct RollScrollTracker {
    /// A scroll shorter than this (points), or one across the only direction the drag has, does
    /// nothing. In particular it is not a tap where the pointer is.
    static let minimumDistance: CGFloat = 8

    private let start: CGPoint
    private var location: CGPoint
    private var hasStarted = false
    private let handler: RollDragHandler
    /// An ordinary wheel only turns up and down. Where the design asks for it, that moves along the
    /// horizontal time axis instead: wheel down, which moves a page's content up, moves forward.
    private let turnsWheel: Bool

    /// Nil where the design has nothing to drag.
    init?(at pointer: CGPoint, input: RollScrollInput = .trackpad, design: any RollDesign) {
        guard let handler = design.beginDrag(at: pointer) else { return nil }
        self.handler = handler
        turnsWheel = input == .wheel && handler.wheelMovesAlongTime
        start = pointer
        location = pointer
    }

    mutating func scroll(by scrolled: CGPoint) {
        // With Shift held the system reports the wheel as horizontal already.
        let translation = turnsWheel ? CGPoint(x: scrolled.x + scrolled.y, y: 0) : scrolled
        location = CGPoint(x: start.x + translation.x, y: start.y + translation.y)
        let distance = switch handler.axis {
        case .horizontal: abs(translation.x)
        case .vertical: abs(translation.y)
        case nil: hypot(translation.x, translation.y)
        }
        if distance >= Self.minimumDistance { hasStarted = true }
        if hasStarted { handler.changed(location) }
    }

    func end(velocity: CGVector) {
        let velocity = turnsWheel ? CGVector(dx: velocity.dx + velocity.dy, dy: 0) : velocity
        if hasStarted { handler.ended(location, velocity) } else { handler.cancelled() }
    }

    func cancel() { handler.cancelled() }
}
