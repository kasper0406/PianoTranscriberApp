//
//  KeyRangeFitter.swift
//  PianoTranscriber
//
//  Chooses which keys a keyboard-axis design shows: fitted to the passage being played, to the
//  whole piece, all 88 keys, or a range the user pinched/panned to. Ported from the prototype's
//  Waterfall (`WF.target` / `WF.updateRange`).
//

import Foundation

enum KeyRangeMode: String, CaseIterable, Sendable {
    /// Follow the notes on screen: widen at once when a note would fall off the side, narrow
    /// only after the passage has stayed narrower for a moment (so the zoom does not pump).
    case passage
    /// Every key the piece uses.
    case piece
    /// All 88 keys.
    case all
    /// Where the user pinched or panned to.
    case manual
}

struct KeyRangeFitter: Sendable {
    static let fullRange = 0...Double(PianoKeys.whiteKeyCount)
    /// Narrowest manual zoom, in white keys.
    static let minimumZoomSpan = 7.0
    /// How long a narrower passage must last before the range narrows.
    static let shrinkDelay = 1.1
    /// Time constant of the zoom easing.
    static let easing = 0.32
    /// A position change larger than this is a jump (seek): the range snaps instead of easing.
    static let jumpThreshold = 1.5

    private(set) var mode: KeyRangeMode = .passage
    private(set) var low = 0.0
    private(set) var high = Double(PianoKeys.whiteKeyCount)
    private(set) var targetLow = 0.0
    private(set) var targetHigh = Double(PianoKeys.whiteKeyCount)
    private var shrinkTimer = 0.0
    private var lastPosition: Double?
    private var isReady = false

    var visibleRange: ClosedRange<Double> { low...high }
    var span: Double { high - low }

    /// Nothing left to animate.
    var isSettled: Bool {
        abs(low - targetLow) < 0.0005 && abs(high - targetHigh) < 0.0005 && shrinkTimer == 0
    }

    /// The range `mode` wants at `position`. `lookahead` is how many seconds of upcoming notes are
    /// on screen; `minimumSpan` the narrowest fit in white keys (wider screens show more keys).
    static func target(mode: KeyRangeMode, position: Double, lookahead: Double, model: RollModel,
                       minimumSpan: Double, current: ClosedRange<Double>) -> ClosedRange<Double> {
        var a: Double
        var b: Double
        switch mode {
        case .manual:
            return current
        case .all:
            return fullRange
        case .piece:
            let keys = model.keyRange ?? 48...72
            let span = PianoKeys.span(of: keys)
            (a, b) = (span.lowerBound, span.upperBound)
        case .passage:
            var lowest = Int.max
            var highest = Int.min
            model.forEachNote(from: position - 0.3, to: position + lookahead) { _, note in
                lowest = min(lowest, note.key)
                highest = max(highest, note.key)
            }
            guard lowest <= highest else { return current }
            let span = PianoKeys.span(of: lowest...highest)
            (a, b) = (span.lowerBound, span.upperBound)
        }
        a = (a - 0.5).rounded(.down)
        b = (b + 0.5).rounded(.up)
        let full = Double(PianoKeys.whiteKeyCount)
        let minimum = min(full, minimumSpan.rounded(.up))
        if b - a < minimum {
            let center = (a + b) / 2
            a = (center - minimum / 2 + 0.5).rounded(.down)
            b = a + minimum
        }
        if a < 0 {
            b -= a
            a = 0
        }
        if b > full {
            a -= b - full
            b = full
        }
        a = max(0, a)
        return a...b
    }

    /// Advances one frame.
    mutating func update(position: Double, deltaTime: Double, lookahead: Double, model: RollModel,
                         minimumSpan: Double, reduceMotion: Bool) {
        if !isReady {
            let initial = Self.target(mode: mode, position: position, lookahead: lookahead, model: model,
                                      minimumSpan: minimumSpan, current: Self.fullRange)
            (low, high, targetLow, targetHigh) = (initial.lowerBound, initial.upperBound, initial.lowerBound, initial.upperBound)
            isReady = true
        }
        if mode != .manual {
            let target = Self.target(mode: mode, position: position, lookahead: lookahead, model: model,
                                     minimumSpan: minimumSpan, current: targetLow...targetHigh)
            if mode == .passage, let lastPosition, abs(position - lastPosition) < Self.jumpThreshold {
                if target.lowerBound < targetLow || target.upperBound > targetHigh {
                    targetLow = min(targetLow, target.lowerBound)
                    targetHigh = max(targetHigh, target.upperBound)
                    shrinkTimer = 0
                } else if target.lowerBound > targetLow || target.upperBound < targetHigh {
                    shrinkTimer += deltaTime
                    if shrinkTimer > Self.shrinkDelay {
                        (targetLow, targetHigh) = (target.lowerBound, target.upperBound)
                        shrinkTimer = 0
                    }
                } else {
                    shrinkTimer = 0
                }
            } else {
                (targetLow, targetHigh) = (target.lowerBound, target.upperBound)
                shrinkTimer = 0
            }
        }
        lastPosition = position
        let f = reduceMotion ? 1 : 1 - exp(-deltaTime / Self.easing)
        low += (targetLow - low) * f
        high += (targetHigh - high) * f
        if abs(low - targetLow) < 0.0005 { low = targetLow }
        if abs(high - targetHigh) < 0.0005 { high = targetHigh }
    }

    mutating func setMode(_ mode: KeyRangeMode) {
        self.mode = mode
        retarget()
    }

    /// The next update fits afresh instead of waiting out the shrink delay (mode or size changed).
    mutating func retarget() {
        shrinkTimer = 0
        lastPosition = nil
    }

    /// Start over (a new transcription): the next update snaps to the fit.
    mutating func reset() {
        isReady = false
        retarget()
    }

    /// Shows `range` (clamped to the keyboard, span kept) and stops following the music.
    mutating func setManual(_ range: ClosedRange<Double>) {
        let full = Double(PianoKeys.whiteKeyCount)
        let span = min(max(range.upperBound - range.lowerBound, Self.minimumZoomSpan), full)
        let lower = min(max(range.lowerBound, 0), full - span)
        mode = .manual
        (low, targetLow) = (lower, lower)
        (high, targetHigh) = (lower + span, lower + span)
        shrinkTimer = 0
        isReady = true
    }
}
