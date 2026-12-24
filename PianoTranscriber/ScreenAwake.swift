//
//  ScreenAwake.swift
//  PianoTranscriber
//

import UIKit

/// Keeps the screen on while anything in the app needs it: the one place that sets
/// `isIdleTimerDisabled`, so that one part being done does not turn auto-lock back on for another.
@MainActor
final class ScreenAwake {
    static let shared = ScreenAwake()

    enum Reason: Hashable {
        case playing, recording, transcribing
    }

    private var reasons: Set<Reason> = []
    private let setIdleTimerDisabled: (Bool) -> Void

    init(setIdleTimerDisabled: @escaping (Bool) -> Void = { UIApplication.shared.isIdleTimerDisabled = $0 }) {
        self.setIdleTimerDisabled = setIdleTimerDisabled
    }

    /// Keeps the screen on for `reason`, or no longer does. Saying the same again changes nothing.
    func keep(_ isNeeded: Bool, for reason: Reason) {
        if isNeeded { reasons.insert(reason) } else { reasons.remove(reason) }
        setIdleTimerDisabled(!reasons.isEmpty)
    }
}
