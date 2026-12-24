//
//  AppForeground.swift
//  PianoTranscriber
//
//  iOS refuses the GPU to an app in the background, so work the models do there fails. The
//  transcriber and the sheet music scorer then wait here until the app is back, and go on.
//

import UIKit

@MainActor
enum AppForeground {
    /// Returns once the app is in the foreground, and whether it had to wait for that. Throws
    /// `CancellationError` when cancelled, before or while waiting.
    /// `isInBackground` and `center` are the app's (tests replace them).
    static func wait(isInBackground: () -> Bool = { UIApplication.shared.applicationState == .background },
                     center: NotificationCenter = .default) async throws -> Bool {
        // Listening starts before the state is read, so coming back in between is not missed. For
        // becoming active, not for entering the foreground: while that is announced the app still
        // counts as in the background, so work that failed again right after it would wait for an
        // announcement that has already been made.
        var returns = center.notifications(named: UIApplication.didBecomeActiveNotification)
            .map { _ in }.makeAsyncIterator()
        let mustWait = isInBackground()
        if mustWait { await returns.next() }
        try Task.checkCancellation()
        return mustWait
    }
}
