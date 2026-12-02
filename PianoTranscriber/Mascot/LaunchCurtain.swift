//
//  LaunchCurtain.swift
//  PianoTranscriber
//

import SwiftUI

/// Carries the launch screen into the app. Its first frame is the launch screen: the
/// `LaunchBackground` colour with the `LaunchMascot` image (rendered from `MascotView`) centred
/// at its natural size, exactly as `UILaunchScreen` shows them. Once the first screen is ready
/// the background fades and the cat either glides to `destination` (the empty library's cat, the
/// same size, so it then hands over invisibly) or fades out a little smaller where it is (a
/// list). Under half a second; with Reduce Motion it only fades.
///
/// `isCutShort` (the transcribing screen is wanted) ends it as soon as the system's own launch
/// transition is over, so that screen is not kept waiting; the owner then fades it out.
struct LaunchCurtain: View {
    /// The cat's resting frame in global coordinates, or nil to fade it out where it is.
    let destination: CGRect?
    /// Whether the first screen is laid out (and `destination` known, if there is one).
    let isReady: Bool
    var isCutShort = false
    let onFinished: () -> Void

    @State private var isRevealing = false
    @State private var revealedAt: ContinuousClock.Instant?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// The launch image's size in points (`LaunchMascot` is 600 px at 3x, 400 px at 2x).
    static let mascotSize: CGFloat = 200
    /// The system cross-fades from its launch snapshot to the app's first frame for about
    /// 0.15 s; the cat holds still until then, or the two would show doubled.
    static let holdStill: TimeInterval = 0.2
    static let moveDuration: TimeInterval = 0.3
    static let fadeDuration: TimeInterval = 0.35

    var body: some View {
        GeometryReader { proxy in
            let origin = proxy.frame(in: .global).origin
            let centre = CGPoint(x: proxy.size.width / 2, y: proxy.size.height / 2)
            let glides = destination != nil && !reduceMotion
            let target = destination.map { CGPoint(x: $0.midX - origin.x, y: $0.midY - origin.y) } ?? centre
            ZStack {
                // Fading the background alone is not motion, so it starts at once.
                Color("LaunchBackground")
                    .opacity(isRevealing ? 0 : 1)
                    .animation(.easeOut(duration: Self.fadeDuration), value: isRevealing)
                Image("LaunchMascot")
                    .resizable()
                    .frame(width: Self.mascotSize, height: Self.mascotSize)
                    .scaleEffect(isRevealing && !glides && !reduceMotion ? 0.9 : 1)
                    .opacity(isRevealing && !glides ? 0 : 1)
                    .position(isRevealing && glides ? target : centre)
                    .animation(catAnimation, value: isRevealing)
            }
        }
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
        .task(id: isReady || isCutShort) {
            guard isReady || isCutShort, revealedAt == nil else { return }
            // After the first frame is on screen, so that frame is exactly the launch screen.
            await Task.yield()
            revealedAt = .now
            isRevealing = true
        }
        .task(id: Ending(isRevealing: revealedAt != nil, isCutShort: isCutShort)) {
            guard let revealedAt else { return }
            let length = isCutShort ? Self.holdStill : reduceMotion ? Self.fadeDuration : Self.holdStill + Self.moveDuration
            do {
                try await Task.sleep(until: revealedAt + .seconds(length), clock: .continuous)
            } catch {
                return // Replaced by the cut-short ending, or gone.
            }
            onFinished()
        }
    }

    private struct Ending: Hashable {
        let isRevealing: Bool
        let isCutShort: Bool
    }

    private var catAnimation: Animation {
        if reduceMotion {
            return .easeOut(duration: 0.25)
        }
        return destination != nil
            ? .easeInOut(duration: Self.moveDuration).delay(Self.holdStill)
            : .easeOut(duration: 0.25).delay(Self.holdStill)
    }
}
