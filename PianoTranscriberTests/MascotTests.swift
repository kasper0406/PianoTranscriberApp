//
//  MascotTests.swift
//  PianoTranscriberTests
//
//  The transcribing screen's pacing (stage mapping, monotonic progress, minimum stage time,
//  runs and their results), the mascot's poses, and the launch image staying in sync with the drawing.
//

import SwiftData
import SwiftUI
import UIKit
import XCTest
@testable import PianoTranscriber

final class ProcessingStageTests: XCTestCase {
    func testMapsTranscriberProgressToStages() {
        XCTAssertNil(ProcessingStage(.notRunning), "Copying or saving keeps what is showing")
        XCTAssertEqual(ProcessingStage(.loadingAudio), .listening)
        XCTAssertEqual(ProcessingStage(.inferring(0)), .thinking)
        XCTAssertEqual(ProcessingStage(.inferring(0.7)), .thinking)
        XCTAssertEqual(ProcessingStage(.stiching), .writing)
        XCTAssertEqual(ProcessingStage(.eventizing), .writing)
        XCTAssertEqual(InferenceProgress.inferring(0.25).inferenceFraction, 0.25)
        XCTAssertNil(InferenceProgress.eventizing.inferenceFraction)
    }

    func testStagesAreOrdered() {
        XCTAssertEqual(ProcessingStage.allCases.sorted(), [.listening, .thinking, .writing, .done])
        XCTAssertEqual(ProcessingStage.listening.next, .thinking)
        XCTAssertEqual(ProcessingStage.done.next, .done)
    }

    func testMonotonicProgressNeverGoesBackOrOutOfRange() {
        var progress = MonotonicProgress()
        progress.update(0.4)
        XCTAssertEqual(progress.value, 0.4)
        progress.update(0.2)
        XCTAssertEqual(progress.value, 0.4, "Never backwards")
        progress.update(.nan)
        XCTAssertEqual(progress.value, 0.4)
        progress.update(1.7)
        XCTAssertEqual(progress.value, 1)
        progress.reset()
        XCTAssertEqual(progress.value, 0)
        progress.update(-1)
        XCTAssertEqual(progress.value, 0)
    }

    func testPacerHoldsEachStageForTheMinimumTime() {
        var pacer = StagePacer(minimumDisplay: 0.5, at: 10)
        pacer.receive(.thinking, at: 10.1)
        XCTAssertEqual(pacer.shown, .listening, "Listening was up only 0.1 s")
        XCTAssertEqual(pacer.nextAdvance, 10.5)
        pacer.receive(.writing, at: 10.2)
        pacer.advance(at: 10.5)
        XCTAssertEqual(pacer.shown, .thinking, "One stage at a time, so thinking is seen")
        XCTAssertEqual(pacer.nextAdvance, 11.0)
        pacer.advance(at: 10.8)
        XCTAssertEqual(pacer.shown, .thinking)
        pacer.advance(at: 11.0)
        XCTAssertEqual(pacer.shown, .writing)
        XCTAssertNil(pacer.nextAdvance, "Caught up")
    }

    func testPacerPassesSlowStagesStraightThrough() {
        var pacer = StagePacer(minimumDisplay: 0.5, at: 0)
        pacer.receive(.thinking, at: 2)
        XCTAssertEqual(pacer.shown, .thinking)
        pacer.receive(.writing, at: 9)
        XCTAssertEqual(pacer.shown, .writing)
    }

    func testDoneIsShownAtOnceSoPacingNeverDelaysTheResult() {
        var pacer = StagePacer(minimumDisplay: 0.5, at: 0)
        pacer.receive(.thinking, at: 0.05)
        pacer.receive(.writing, at: 0.1)
        pacer.receive(.done, at: 0.12)
        XCTAssertEqual(pacer.shown, .done)
        XCTAssertNil(pacer.nextAdvance)
    }

    func testPacerNeverGoesBack() {
        var pacer = StagePacer(minimumDisplay: 0.5, at: 0)
        pacer.receive(.writing, at: 1)
        pacer.advance(at: 1.6)
        XCTAssertEqual(pacer.shown, .writing)
        pacer.receive(.listening, at: 3)
        XCTAssertEqual(pacer.shown, .writing)
        XCTAssertEqual(pacer.latest, .writing)
    }
}

@MainActor
final class ProcessingPresenterTests: XCTestCase {
    private var clock: TimeInterval = 100

    private func makePresenter() -> ProcessingPresenter {
        ProcessingPresenter(minimumStageDisplay: 0.5, now: { [unowned self] in self.clock })
    }

    func testProgressIsMonotonicAndFullAfterThinking() {
        let presenter = makePresenter()
        presenter.start(run: 1)
        presenter.observe(.loadingAudio)
        clock += 1
        presenter.observe(.inferring(0))
        XCTAssertEqual(presenter.stage, .thinking)
        presenter.observe(.inferring(0.5))
        XCTAssertEqual(presenter.progress, 0.5)
        presenter.observe(.inferring(0.3))
        XCTAssertEqual(presenter.progress, 0.5, "Never backwards")
        presenter.observe(.inferring(1.4))
        XCTAssertEqual(presenter.progress, 1, "Clamped")
        clock += 1
        presenter.observe(.eventizing)
        XCTAssertEqual(presenter.stage, .writing)
        XCTAssertEqual(presenter.progress, 1)
        presenter.observe(.notRunning)
        XCTAssertEqual(presenter.stage, .writing, "Saving keeps the stage")
    }

    func testProgressNeverDecreasesWithinARunWhateverTheTranscriberReports() {
        let presenter = makePresenter()
        presenter.start(run: 1)
        var shown: [Double] = []
        let reports: [InferenceProgress] = [
            .loadingAudio, .inferring(0.2), .inferring(-3), .inferring(.nan), .inferring(0.6),
            .loadingAudio, .inferring(0.1), .stiching, .inferring(0.4), .eventizing, .notRunning,
        ]
        for report in reports {
            clock += 0.6
            presenter.observe(report)
            shown.append(presenter.progress)
        }
        presenter.showResult(ofRun: 1)
        shown.append(presenter.progress)
        XCTAssertEqual(shown, shown.sorted(), "Never backwards: \(shown)")
        XCTAssertTrue(shown.allSatisfy { (0...1).contains($0) }, "\(shown)")
        XCTAssertEqual(shown.last, 1)
    }

    func testFastStageIsHeldThenAdvancesOnItsOwn() async throws {
        let presenter = ProcessingPresenter(minimumStageDisplay: 0.1)
        presenter.start(run: 1)
        presenter.observe(.loadingAudio)
        presenter.observe(.inferring(1))
        XCTAssertEqual(presenter.stage, .listening, "Listening is held")
        XCTAssertEqual(presenter.progress, 0, "Keys stay dark while listening shows")
        try await Task.sleep(for: .seconds(0.3))
        XCTAssertEqual(presenter.stage, .thinking)
        XCTAssertEqual(presenter.progress, 1)
    }

    func testResultShowsDoneAtOnceWithoutHoldingAnything() {
        let presenter = makePresenter()
        presenter.start(run: 1)
        presenter.observe(.loadingAudio)
        presenter.observe(.inferring(0.3))
        XCTAssertEqual(presenter.stage, .listening, "Thinking is still waiting")
        presenter.showResult(ofRun: 1)
        XCTAssertEqual(presenter.stage, .done, "Done shows at once, skipping held stages")
        XCTAssertEqual(presenter.progress, 1)
        clock += 5
        presenter.observe(.notRunning)
        XCTAssertEqual(presenter.stage, .done, "Still done while the screen fades")
    }

    func testAFreshPresenterShowsTheStartOfARun() {
        // The screen does not depend on the presenter to go away, so a presenter made again
        // (the scene was recreated) after a result only has to start clean.
        let presenter = makePresenter()
        XCTAssertNil(presenter.run)
        XCTAssertEqual(presenter.stage, .listening)
        XCTAssertEqual(presenter.progress, 0)
    }

    func testEachRunStartsOverAndHoldsListeningFromItsStart() {
        let presenter = makePresenter()
        // The cover came up for a recording long ago.
        presenter.reset()
        clock += 60
        // The recording is handed off: its run starts now, so listening is held from here even
        // though the screen has been up for a minute.
        presenter.start(run: 1)
        presenter.observe(.loadingAudio)
        clock += 0.1
        presenter.observe(.inferring(0.2))
        XCTAssertEqual(presenter.stage, .listening, "Listening is seen after a long recording")
        clock += 0.5
        presenter.observe(.inferring(0.3))
        XCTAssertEqual(presenter.stage, .thinking)
        presenter.start(run: 1)
        XCTAssertEqual(presenter.stage, .thinking, "The same run does not start over")
    }

    func testQueuedRunStartsOverAtItsCopyWhicheverOrderTheResultArrivesIn() {
        // The previous result first, then the next run starts (copying reports .notRunning).
        let first = makePresenter()
        first.start(run: 1)
        first.observe(.inferring(0.8))
        first.showResult(ofRun: 1)
        XCTAssertEqual(first.stage, .done)
        first.start(run: 2)
        first.observe(.notRunning)
        XCTAssertEqual(first.stage, .listening, "Done does not linger through the next file's copy")
        XCTAssertEqual(first.progress, 0)

        // Both in one turn, the next run seen first: the stale result is ignored.
        let second = makePresenter()
        second.start(run: 1)
        second.observe(.inferring(0.8))
        second.start(run: 2)
        second.showResult(ofRun: 1)
        XCTAssertEqual(second.stage, .listening)
        XCTAssertEqual(second.progress, 0)
        XCTAssertEqual(second.run, 2)
    }

    func testResultOfTheCurrentOrALaterRunIsShown() {
        let presenter = makePresenter()
        presenter.showResult(ofRun: 3)
        XCTAssertEqual(presenter.stage, .done, "A presenter that missed the start still shows the result")
        XCTAssertEqual(presenter.run, 3)
        presenter.start(run: 4)
        presenter.showResult(ofRun: 4)
        XCTAssertEqual(presenter.stage, .done)
    }

    func testAPendingStageStepIsDroppedWhenTheRunEnds() async throws {
        let presenter = ProcessingPresenter(minimumStageDisplay: 0.1)
        presenter.start(run: 1)
        presenter.observe(.inferring(0.5))
        XCTAssertEqual(presenter.stage, .listening)
        presenter.start(run: 2)
        try await Task.sleep(for: .seconds(0.3))
        XCTAssertEqual(presenter.stage, .listening, "The old run's step does not move the new one on")
        XCTAssertEqual(presenter.progress, 0)
    }
}

final class MascotPoseTests: XCTestCase {
    func testIdleIsTheIcon() {
        let pose = MascotPose(MascotView.Mood.idle)
        XCTAssertEqual(pose.accent, 1, "The icon's two lit keys")
        XCTAssertEqual(pose.litKeys, 0)
        XCTAssertEqual(pose.wave, 1)
        XCTAssertEqual(pose.notes, 1)
        XCTAssertEqual(pose.waveReach, 0)
    }

    func testThinkingLightsKeysWithProgress() {
        let keys = Double(MascotArtwork.whiteKeyCount)
        XCTAssertEqual(MascotPose(.thinking(progress: 0)).litKeys, 0)
        XCTAssertEqual(MascotPose(.thinking(progress: 0.5)).litKeys, keys / 2, accuracy: 1e-9)
        XCTAssertEqual(MascotPose(.thinking(progress: 2)).litKeys, keys)
        XCTAssertEqual(MascotPose(.thinking(progress: .nan)).litKeys, 0)
        XCTAssertEqual(MascotPose(.writing).litKeys, keys)
        XCTAssertEqual(MascotPose(.done).litKeys, keys)
        XCTAssertEqual(MascotPose(.thinking(progress: 0.2)).pulse, 1, "The next key breathes while thinking")
        XCTAssertEqual(MascotPose(.writing).pulse, 0)
        XCTAssertEqual(MascotPose(.idle).pulse, 0)
    }

    func testListeningFollowsTheInputLevel() {
        let quiet = MascotPose(.listening(level: 0)).waveAmplitude
        let loud = MascotPose(.listening(level: 1)).waveAmplitude
        XCTAssertLessThan(quiet, loud)
        XCTAssertEqual(MascotPose(.listening(level: 5)).waveAmplitude, loud, "Clamped")
        XCTAssertEqual(MascotPose(.listening(level: nil)).notes, 0)
    }

    func testSteadyMoodIgnoresTheInputLevel() {
        XCTAssertEqual(MascotView.Mood.listening(level: 0.9).steady, .listening(level: nil))
        XCTAssertEqual(
            MascotPose(MascotView.Mood.listening(level: 0).steady),
            MascotPose(MascotView.Mood.listening(level: 1).steady),
            "Reduce Motion: the wave keeps still whatever the level"
        )
        XCTAssertEqual(MascotView.Mood.thinking(progress: 0.4).steady, .thinking(progress: 0.4))
        XCTAssertEqual(MascotView.Mood.idle.steady, .idle)
    }

    func testStagesMapToMoods() {
        XCTAssertEqual(MascotView.Mood(stage: .listening, progress: 0), .listening(level: nil))
        XCTAssertEqual(MascotView.Mood(stage: .thinking, progress: 0.4), .thinking(progress: 0.4))
        XCTAssertEqual(MascotView.Mood(stage: .writing, progress: 1), .writing)
        XCTAssertEqual(MascotView.Mood(stage: .done, progress: 1), .done)
    }

    func testPoseArithmeticInterpolates() {
        let a = MascotPose(.idle)
        let b = MascotPose(.done)
        let halfway = a + (b - a).scaled(by: 0.5)
        XCTAssertEqual(halfway.accent, 0.5, accuracy: 1e-9)
        XCTAssertEqual(halfway.litKeys, Double(MascotArtwork.whiteKeyCount) / 2, accuracy: 1e-9)
    }

    func testKeyboardIsOneOctave() {
        XCTAssertEqual(MascotArtwork.whiteKeys.count, 7)
        XCTAssertEqual(MascotArtwork.blackKeys.count, 5)
        let rects = MascotArtwork.whiteKeyRects
        XCTAssertEqual(rects.first!.minX, 215, accuracy: 1e-9)
        XCTAssertEqual(rects.last!.maxX, 809, accuracy: 1e-9, "Same span as the icon's key bed")
        XCTAssertEqual(Set(rects.map { ($0.width * 1000).rounded() }).count, 1, "Equal white keys")
        XCTAssertEqual(rects[0].midX + rects[6].midX, 1024, accuracy: 1e-9, "Centred under the cat")
    }
}

/// The launch screen shows `LaunchMascot`, which must be the idle `MascotView` at 200 pt, so
/// the launch screen and the app's first frame match.
///
/// To regenerate the images after changing the drawing, run the tests with
/// `TEST_RUNNER_PT_EXPORT_LAUNCH_IMAGES=<asset folder>` (xcodebuild passes it on without the
/// prefix); they are written there instead of compared.
@MainActor
final class LaunchImageTests: XCTestCase {
    private static func render(_ scheme: ColorScheme, scale: CGFloat) throws -> CGImage {
        let renderer = ImageRenderer(
            content: MascotView(mood: .idle)
                .frame(width: LaunchCurtain.mascotSize, height: LaunchCurtain.mascotSize)
                .environment(\.colorScheme, scheme)
        )
        renderer.scale = scale
        renderer.isOpaque = false
        return try XCTUnwrap(renderer.cgImage)
    }

    private static func filename(_ scheme: ColorScheme, scale: Int) -> String {
        "LaunchMascot\(scheme == .dark ? "-Dark" : "")@\(scale)x.png"
    }

    func testLaunchImageMatchesTheMascotDrawing() throws {
        if let exportDirectory = ProcessInfo.processInfo.environment["PT_EXPORT_LAUNCH_IMAGES"].map({ URL(filePath: $0) }) {
            for scheme in [ColorScheme.light, .dark] {
                for scale in [2, 3] {
                    let rendered = try Self.render(scheme, scale: CGFloat(scale))
                    let data = try XCTUnwrap(UIImage(cgImage: rendered, scale: CGFloat(scale), orientation: .up).pngData())
                    try data.write(to: exportDirectory.appending(path: Self.filename(scheme, scale: scale)))
                }
            }
            return
        }
        // The installed catalog is thinned to the device's scale, so compare what it serves.
        let bundle = Bundle(for: ImportController.self)
        for scheme in [ColorScheme.light, .dark] {
            let traits = UITraitCollection { traits in
                traits.userInterfaceStyle = scheme == .dark ? .dark : .light
            }
            let image = try XCTUnwrap(UIImage(named: "LaunchMascot", in: bundle, compatibleWith: traits))
            let asset = try XCTUnwrap(image.cgImage)
            XCTAssertEqual(image.size, CGSize(width: LaunchCurtain.mascotSize, height: LaunchCurtain.mascotSize), "Shown at its natural size")
            let rendered = try Self.render(scheme, scale: image.scale)
            let difference = try Self.meanDifference(rendered, asset)
            XCTAssertLessThan(difference, 0.01, "LaunchMascot (\(scheme), @\(image.scale)x) is out of date; regenerate it")
        }
    }

    /// Mean absolute difference of premultiplied RGBA, 0...1.
    private static func meanDifference(_ a: CGImage, _ b: CGImage) throws -> Double {
        guard a.width == b.width, a.height == b.height else { return 1 }
        let pixelsA = try pixels(a)
        let pixelsB = try pixels(b)
        var total = 0
        for index in pixelsA.indices {
            total += abs(Int(pixelsA[index]) - Int(pixelsB[index]))
        }
        return Double(total) / Double(pixelsA.count) / 255
    }

    private static func pixels(_ image: CGImage) throws -> [UInt8] {
        var data = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let drawn = data.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
                bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        XCTAssertTrue(drawn)
        return data
    }
}
