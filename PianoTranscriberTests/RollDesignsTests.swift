//
//  RollDesignsTests.swift
//  PianoTranscriberTests
//
//  Pure logic of the Editor and Ribbon designs and the shared seam: the directional pinch,
//  editor time/pitch mapping and hit testing, the overview, the ruler grid, the ribbon's stroke
//  decay and loudness contour, dynamic markings, the Waterfall's bottom layout, and switching
//  designs without touching playback.
//

import CoreGraphics
import SwiftUI
import XCTest
@testable import PianoTranscriber

private func note(_ onset: Double, _ offset: Double, _ key: Int, _ velocity: Int = 80) -> TranscribedNote {
    TranscribedNote(onset: onset, offset: offset, key: key, velocity: velocity)
}

// MARK: - Directional pinch

final class DirectionalPinchTests: XCTestCase {
    func testAxisIsFixedByTheFingersAtTheStart() {
        XCTAssertEqual(DirectionalPinchTracker(CGPoint(x: 100, y: 200), CGPoint(x: 250, y: 220)).axis, .horizontal)
        XCTAssertEqual(DirectionalPinchTracker(CGPoint(x: 100, y: 100), CGPoint(x: 120, y: 300)).axis, .vertical)
        XCTAssertEqual(DirectionalPinchTracker(CGPoint(x: 100, y: 100), CGPoint(x: 200, y: 190)).axis, .both)
    }

    func testScalesPerAxisAndAnchor() {
        let tracker = DirectionalPinchTracker(CGPoint(x: 100, y: 100), CGPoint(x: 110, y: 300))
        XCTAssertEqual(tracker.start.anchor, CGPoint(x: 105, y: 200))
        let pinch = tracker.pinch(CGPoint(x: 100, y: 0), CGPoint(x: 110, y: 400))
        XCTAssertEqual(pinch.axis, .vertical)
        XCTAssertEqual(pinch.scaleY, 2, accuracy: 1e-9)
        XCTAssertEqual(pinch.scaleX, 1, "A 10 pt horizontal spread is too small to scale along")
        XCTAssertEqual(pinch.axisScale, 2, accuracy: 1e-9)
        XCTAssertEqual(pinch.anchor, tracker.anchor, "The anchor stays where the pinch began")

        let wide = DirectionalPinchTracker(CGPoint(x: 0, y: 0), CGPoint(x: 200, y: 10))
        let narrower = wide.pinch(CGPoint(x: 50, y: 0), CGPoint(x: 150, y: 10))
        XCTAssertEqual(narrower.axisScale, 0.5, accuracy: 1e-9)

        let diagonal = DirectionalPinchTracker(CGPoint(x: 0, y: 0), CGPoint(x: 100, y: 100))
        XCTAssertEqual(diagonal.pinch(CGPoint(x: 0, y: 0), CGPoint(x: 150, y: 150)).axisScale, 1.5, accuracy: 1e-9)
    }
}

// MARK: - Editor

final class EditorGeometryTests: XCTestCase {
    private func viewport(position: Double = 10, pitch: EditorPitchWindow = EditorPitchWindow(top: 72.5, rows: 24)) -> EditorViewport {
        EditorViewport(roll: CGRect(x: 44, y: 100, width: 356, height: 480), playheadX: 150, position: position,
                       pixelsPerSecond: 100, pitch: pitch)
    }

    func testPitchWindowFitClampPanAndZoom() {
        let fitted = EditorPitchWindow.fitted(to: 48...72)
        XCTAssertEqual(fitted.top, 73.5)
        XCTAssertEqual(fitted.rows, 27)
        XCTAssertEqual(EditorPitchWindow.fitted(to: 60...62).rows, 14, "At least 14 rows")

        XCTAssertEqual(EditorPitchWindow(top: 200, rows: 24).top, 108.5, "Clamped to C8")
        XCTAssertEqual(EditorPitchWindow(top: 0, rows: 24).bottom, 20.5, "Clamped to A0")
        XCTAssertEqual(EditorPitchWindow(top: 80, rows: 2).rows, 12)
        XCTAssertEqual(EditorPitchWindow(top: 80, rows: 200).rows, 88)

        XCTAssertEqual(fitted.panned(by: 5).top, 78.5)
        XCTAssertEqual(fitted.panned(by: 100).top, 108.5)

        // Zooming around the middle keeps the middle pitch in place.
        let window = EditorPitchWindow(top: 84.5, rows: 24)
        let zoomed = window.zoomed(rows: 12, anchor: 0.5)
        XCTAssertEqual(zoomed.rows, 12)
        XCTAssertEqual(zoomed.top - 0.5 * zoomed.rows, window.top - 0.5 * window.rows, accuracy: 1e-9)
    }

    func testTimeAndPitchMapping() {
        let view = viewport()
        XCTAssertEqual(view.x(10), 150, "The position is at the fixed playhead")
        XCTAssertEqual(view.x(11.5), 300)
        XCTAssertEqual(view.time(atX: 300), 11.5, accuracy: 1e-9)
        XCTAssertEqual(view.visibleTimes.lowerBound, 10 - 1.06, accuracy: 1e-9)
        XCTAssertEqual(view.rowHeight, 20)
        XCTAssertEqual(view.rowTop(72), 100, "The top row is the highest key")
        XCTAssertEqual(view.rowTop(71), 120)
        XCTAssertEqual(view.key(atY: 105), 72)
        XCTAssertEqual(view.key(atY: 125), 71)
        XCTAssertEqual(view.key(atY: 579), 49)
        XCTAssertEqual(view.visibleKeys, 49...72)
        XCTAssertEqual(view.key(atY: -1000), 108, "Clamped to the piano")
    }

    func testHitTestingPicksTheNoteUnderATap() {
        let model = RollModel(notes: [note(10, 11, 60), note(10.2, 10.6, 62), note(12, 12.01, 64)], pedals: [], duration: 20)
        let view = viewport()
        // C4's row: 100 + (72.5 - 60.5) * 20 = 340 … 360.
        XCTAssertEqual(view.hitNote(at: CGPoint(x: 200, y: 350), in: model, selected: nil), 0)
        XCTAssertEqual(view.hitNote(at: CGPoint(x: 200, y: 312), in: model, selected: nil), 1, "D4 is one row up")
        XCTAssertNil(view.hitNote(at: CGPoint(x: 280, y: 312), in: model, selected: nil), "Past D4's end")
        XCTAssertNil(view.hitNote(at: CGPoint(x: 200, y: 50), in: model, selected: nil), "Outside the roll")
        // A very short note is still 2.5 pt long, with 2 pt of slack.
        XCTAssertEqual(view.hitNote(at: CGPoint(x: 352, y: 270), in: model, selected: nil), 2)
        // Within half a row of D4; just outside C4's row only the selected note still hits.
        XCTAssertEqual(view.hitNote(at: CGPoint(x: 200, y: 318), in: model, selected: nil), 1)
        XCTAssertNil(view.hitNote(at: CGPoint(x: 200, y: 339), in: model, selected: nil))
        XCTAssertEqual(view.hitNote(at: CGPoint(x: 200, y: 339), in: model, selected: 0), 0)
    }

    func testOverviewMappingAndGrab() {
        let overview = EditorOverview(rect: CGRect(x: 0, y: 100, width: 216, height: 30), duration: 100)
        XCTAssertEqual(overview.x(0), 8)
        XCTAssertEqual(overview.x(100), 208)
        XCTAssertEqual(overview.time(atX: 108), 50, accuracy: 1e-9)
        XCTAssertEqual(overview.time(atX: -50), 0, "Clamped")
        let frame = overview.viewport(40...60)
        XCTAssertEqual(frame.minX, 88)
        XCTAssertEqual(frame.width, 40)
        XCTAssertEqual(overview.viewport(-5...0.5).width, 4, "At least 4 pt wide")

        // Grabbed inside: the playhead keeps its offset from the finger.
        XCTAssertEqual(EditorOverview.grabOffset(touchTime: 55, visible: 40...60, position: 46), -9)
        // Grabbed outside: the viewport centres on the finger.
        XCTAssertEqual(EditorOverview.grabOffset(touchTime: 80, visible: 40...60, position: 46), -4)
    }

    func testRulerSteps() {
        let normal = EditorTimeGrid(pixelsPerSecond: 90)
        XCTAssertEqual(normal.minor, 0.25)
        XCTAssertEqual(normal.major, 1)
        XCTAssertEqual(normal.label(65), "1:05")
        let zoomedIn = EditorTimeGrid(pixelsPerSecond: 400)
        XCTAssertEqual(zoomedIn.minor, 0.05)
        XCTAssertEqual(zoomedIn.major, 0.2, accuracy: 1e-9)
        XCTAssertEqual(zoomedIn.label(61.2), "1:01.2")
        let zoomedOut = EditorTimeGrid(pixelsPerSecond: 12)
        XCTAssertEqual(zoomedOut.minor, 2)
        XCTAssertGreaterThanOrEqual(zoomedOut.major * 12, 64)
    }

    func testLayoutKeepsEssentialsClearOfChromeAndTheDynamicIsland() {
        let portrait = EditorLayout(size: CGSize(width: 402, height: 874),
                                    insets: EdgeInsets(top: 106, leading: 0, bottom: 92, trailing: 0), labelSize: 11)
        XCTAssertGreaterThanOrEqual(portrait.overview.minY, 106)
        XCTAssertLessThanOrEqual(portrait.pedal.maxY, 874 - 92)
        XCTAssertEqual(portrait.roll.minY, portrait.ruler.maxY)
        XCTAssertEqual(portrait.velocity.minY, portrait.roll.maxY)
        XCTAssertGreaterThan(portrait.roll.height, 300)
        XCTAssertEqual(portrait.gutter.minX, 0)
        XCTAssertEqual(portrait.playheadX, (44 + 358 * 0.3).rounded())

        let landscape = EditorLayout(size: CGSize(width: 874, height: 402),
                                     insets: EdgeInsets(top: 56, leading: 62, bottom: 21, trailing: 62), labelSize: 11)
        XCTAssertEqual(landscape.gutter.minX, 62, "The gutter stays clear of the Dynamic Island")
        XCTAssertLessThan(landscape.playheadX, 874 - 62)
        XCTAssertLessThanOrEqual(landscape.overview.maxX, 874 - 62)
        XCTAssertEqual(landscape.roll.maxX, 874, "Notes run on under the trailing margin")
        XCTAssertLessThanOrEqual(landscape.pedal.maxY, 402 - 21)
        XCTAssertGreaterThan(landscape.roll.height, 150)
    }

    func testSelectionInfo() {
        let model = RollModel(notes: [note(1, 1.45, 72, 70)], pedals: [], duration: 3)
        let selection = EditorSelection(index: 0, note: model.notes[0])
        XCTAssertEqual(selection.title, "C5")
        XCTAssertTrue(selection.details.hasPrefix("mf · vel 70 · 0.45 s · "))
        XCTAssertTrue(selection.details.hasSuffix("hand?"))
    }
}

// MARK: - Ribbon and loudness

final class RibbonGeometryTests: XCTestCase {
    func testStrokeThicknessFollowsVelocity() {
        XCTAssertEqual(RibbonStroke.thickness(velocity: 1), 1.4, accuracy: 1e-9)
        XCTAssertEqual(RibbonStroke.thickness(velocity: 127), 12.4, accuracy: 1e-9)
        XCTAssertLessThan(RibbonStroke.thickness(velocity: 50), RibbonStroke.thickness(velocity: 90))
    }

    func testDecayIsPitchDependent() {
        XCTAssertEqual(RibbonStroke.envelope(elapsed: 0, key: 60), 1, accuracy: 1e-12)
        XCTAssertGreaterThan(RibbonStroke.envelope(elapsed: 1, key: 30), RibbonStroke.envelope(elapsed: 1, key: 90), "Bass rings longer")
        XCTAssertEqual(RibbonStroke.envelope(elapsed: 1000, key: 60), 0.22, accuracy: 1e-9, "Never thinner than the floor")
        let tau = RollModel.decayTime(key: 60)
        XCTAssertEqual(RibbonStroke.envelope(elapsed: tau, key: 60), 0.22 + 0.78 / M_E, accuracy: 1e-9)
    }

    func testOutlineIsPrecomputableAndBounded() {
        let points = RibbonStroke.outline(duration: 1, key: 60, halfThickness: 5, pixelsPerSecond: 80)
        XCTAssertEqual(points.count, 11, "One segment per 8 pt")
        XCTAssertEqual(points.first?.y, 5)
        XCTAssertEqual(points.last?.x ?? 0, 80, accuracy: 1e-9)
        XCTAssertTrue(zip(points, points.dropFirst()).allSatisfy { $0.y >= $1.y }, "Thins monotonically")
        XCTAssertEqual(RibbonStroke.outline(duration: 0.001, key: 60, halfThickness: 5, pixelsPerSecond: 80).count, 3, "At least 2 segments")
        XCTAssertEqual(RibbonStroke.outline(duration: 60, key: 60, halfThickness: 5, pixelsPerSecond: 80).count, 25, "At most 24")
        let bounds = RibbonStroke.path(duration: 1, key: 60, halfThickness: 5, pixelsPerSecond: 80).boundingRect
        XCTAssertEqual(bounds.minX, -5, accuracy: 0.01, "The round attack")
        XCTAssertEqual(bounds.maxX, 80, accuracy: 0.01)
        XCTAssertEqual(bounds.height, 10, accuracy: 0.01)
    }

    func testLoudnessContour() {
        let single = RollModel(notes: [note(1, 3, 60, 100)], pedals: [], duration: 6)
        let contour = single.loudness.values
        XCTAssertEqual(contour.count, 61)
        XCTAssertEqual(contour.max() ?? 0, 1, accuracy: 1e-6, "Normalised")
        XCTAssertEqual(contour[0], 0)
        XCTAssertGreaterThan(contour[11], contour[25], "Decays while held")
        XCTAssertEqual(contour[40], 0, "Silent after the release")

        // The key-up drop: a pedal holds the string past the key-up at 60 %.
        let pedalled = RollModel(notes: [note(1, 1.5, 40, 100)], pedals: [SustainPedalEvent(onset: 0.5, offset: 4)], duration: 6)
        let values = pedalled.loudness.values
        XCTAssertGreaterThan(values[30], 0, "Still ringing on the pedal")
        let tau = RollModel.decayTime(key: 40)
        // Bins 1.2 s (held, with both neighbours) vs 1.8 s (released, with both neighbours).
        let expectedRatio = 0.6 * exp(-0.6 / tau)
        XCTAssertEqual(Double(values[18] / values[12]), expectedRatio.squareRoot(), accuracy: 0.01)

        // A quiet note contributes less than a loud one.
        let pair = RollModel(notes: [note(1, 1.5, 60, 30), note(3, 3.5, 60, 120)], pedals: [], duration: 5)
        XCTAssertLessThan(pair.loudness.maximum(from: 0.9, to: 1.3), pair.loudness.maximum(from: 2.9, to: 3.3))
    }

    func testDynamicThresholds() {
        let cases: [(Int, RollDynamic)] = [(1, .pianissimo), (35, .pianissimo), (36, .piano), (51, .piano), (52, .mezzoPiano),
                                           (67, .mezzoPiano), (68, .mezzoForte), (83, .mezzoForte), (84, .forte), (99, .forte),
                                           (100, .fortissimo), (127, .fortissimo)]
        for (velocity, dynamic) in cases {
            XCTAssertEqual(RollDynamic(velocity: velocity), dynamic, "velocity \(velocity)")
        }
        XCTAssertEqual(RollDynamic.allCases.map(\.marking), ["pp", "p", "mp", "mf", "f", "ff"])
    }

    func testScoreDynamicsMarkChangesOnly() {
        var notes: [TranscribedNote] = []
        // 0–4 s soft, 4–6 s a single note (ignored), 6–8 s loud.
        for i in 0..<8 { notes.append(note(Double(i) * 0.5, Double(i) * 0.5 + 0.3, 60, 40)) }
        notes.append(note(4.5, 4.8, 60, 120))
        for i in 0..<4 { notes.append(note(6 + Double(i) * 0.5, 6.3 + Double(i) * 0.5, 64, 105)) }
        let model = RollModel(notes: notes, pedals: [], duration: 8)
        XCTAssertEqual(model.dynamics, [RollDynamicMark(time: 0, dynamic: .piano), RollDynamicMark(time: 6, dynamic: .fortissimo)])
        XCTAssertEqual(model.dynamic(at: 3), .piano)
        XCTAssertEqual(model.dynamic(at: 7), .fortissimo)
        XCTAssertNil(RollModel(notes: [], pedals: [], duration: 3).dynamic(at: 1))
    }

    func testRibbonLayoutMappingAndHitTest() {
        let layout = RibbonLayout(size: CGSize(width: 402, height: 874),
                                  insets: EdgeInsets(top: 106, leading: 0, bottom: 92, trailing: 0), keyRange: 36...84)
        XCTAssertGreaterThanOrEqual(layout.strip.minY, 106)
        XCTAssertLessThanOrEqual(layout.roll.maxY, 874 - 92)
        XCTAssertEqual(layout.lowKey, 34)
        XCTAssertEqual(layout.highKey, 86)
        XCTAssertEqual(layout.y(86), layout.roll.minY + RibbonLayout.topPadding)
        XCTAssertEqual(layout.y(34), layout.roll.maxY - RibbonLayout.bottomPadding, accuracy: 1e-9)
        XCTAssertEqual(layout.x(5, position: 5, pixelsPerSecond: 70), layout.nowX)

        let model = RollModel(notes: [note(5, 6, 60, 100), note(5, 6, 64, 30)], pedals: [], duration: 10)
        let onC = CGPoint(x: layout.nowX + 20, y: layout.y(60) + 2)
        XCTAssertEqual(layout.hitStroke(at: onC, in: model, position: 5, pixelsPerSecond: 70), 0)
        XCTAssertEqual(layout.hitStroke(at: CGPoint(x: layout.nowX + 20, y: layout.y(64)), in: model, position: 5, pixelsPerSecond: 70), 1)
        XCTAssertNil(layout.hitStroke(at: CGPoint(x: layout.nowX + 120, y: layout.y(60)), in: model, position: 5, pixelsPerSecond: 70),
                     "Past the release")

        // A narrow piece is not blown up beyond the maximum semitone height.
        let narrow = RibbonLayout(size: CGSize(width: 402, height: 874), insets: EdgeInsets(), keyRange: 60...60)
        XCTAssertLessThanOrEqual(narrow.semitone, RibbonLayout.maximumSemitone + 1e-9)

        let landscape = RibbonLayout(size: CGSize(width: 874, height: 402),
                                     insets: EdgeInsets(top: 56, leading: 62, bottom: 21, trailing: 62), keyRange: 30...100)
        XCTAssertEqual(landscape.gutter.minX, 62)
        XCTAssertLessThan(landscape.nowX, 874 - 62)
        XCTAssertGreaterThan(landscape.semitone, 1.5)
    }

    func testStripMapping() {
        let strip = RibbonStrip(rect: CGRect(x: 0, y: 0, width: 228, height: 60), duration: 100)
        XCTAssertEqual(strip.x(0), 14)
        XCTAssertEqual(strip.x(100), 214)
        XCTAssertEqual(strip.time(atX: 114), 50, accuracy: 1e-9)
        XCTAssertEqual(strip.time(atX: 500), 100)
        let model = RollModel(notes: [note(10, 30, 60, 100)], pedals: [], duration: 100)
        let bounds = strip.contour(model.loudness).boundingRect
        XCTAssertEqual(bounds.minY, strip.middle - strip.amplitude - 0.75, accuracy: 0.5, "The loudest point reaches full height")
    }
}

// MARK: - Waterfall layout

final class WaterfallLayoutTests: XCTestCase {
    func testKeysSitAsLowAsTheBottomAllows() {
        // Portrait: above the transport capsule with the locator and normal spacing between.
        XCTAssertEqual(WaterfallLayout.keyboardBottom(height: 874, bottomInset: 80), 874 - 80 - 15)
        // Landscape: right on the home indicator; the locator sits inside its inset.
        XCTAssertEqual(WaterfallLayout.keyboardBottom(height: 402, bottomInset: 21), 381)
        // No inset at all: room for the locator.
        XCTAssertEqual(WaterfallLayout.keyboardBottom(height: 402, bottomInset: 0), 402 - 11)

        let landscape = WaterfallLayout(size: CGSize(width: 874, height: 402),
                                        insets: EdgeInsets(top: 56, leading: 62, bottom: 21, trailing: 62), labelSize: 11,
                                        visibleRange: 20...40)
        XCTAssertLessThanOrEqual(landscape.locator.rect.maxY, 402)
        XCTAssertEqual(landscape.locator.rect.minX, 62 + 14, "The locator stays inside the safe area")
        XCTAssertGreaterThan(landscape.drawnKeys.count, landscape.keyboard.visibleKeys.count,
                             "Context keys continue into the side margins")
        XCTAssertEqual(landscape.keyboard.position(ofWhiteCoordinate: 20), 62, "The fitted range fills the safe area")
    }
}

// MARK: - Design switching

@MainActor
private final class SilentEngine: PlaybackEngine {
    weak var transport: PlaybackTransport?
    var isPlaying = false
    let isStaged = true
    func releaseResources() {}
    var originalAudioDuration: Double = 30
    var playbackPosition: TimeInterval = 0
    var outputLatency: TimeInterval = 0
    func stage(_ transcription: Transcription) throws {}
    func play() throws { isPlaying = true }
    func pause() { isPlaying = false }
    func setPlaybackTime(_ time: TimeInterval) { playbackPosition = time }
}

@MainActor
final class RollDesignSwitchingTests: XCTestCase {
    func testDesignsAreInOrderWithWaterfallFirst() {
        XCTAssertEqual(RollDesignID.allCases, [.waterfall, .editor, .ribbon])
        XCTAssertEqual(RollDesignID.default, .waterfall)
        let playback = RollPlayback()
        XCTAssertTrue(RollDesignID.editor.makeDesign(playback: playback) is EditorDesign)
        XCTAssertTrue(RollDesignID.ribbon.makeDesign(playback: playback) is RibbonDesign)
        XCTAssertTrue(RollDesignID.waterfall.makeDesign(playback: playback) is WaterfallDesign)
    }

    func testSwitchingDesignsKeepsPositionAndPlaybackState() throws {
        let engine = SilentEngine()
        let playback = RollPlayback()
        try playback.load(Transcription(audioFileUrl: URL(fileURLWithPath: "/dev/null"), notes: [note(1, 2, 60)]), on: engine)
        let store = RollDesignStore()
        let waterfall = store.design(for: .waterfall, playback: playback)
        playback.seek(to: 6)
        playback.play()
        engine.playbackPosition = 7.5

        for id in [RollDesignID.editor, .ribbon, .waterfall, .editor] {
            let design = store.design(for: id, playback: playback)
            XCTAssertEqual(design.id, id)
            XCTAssertTrue(playback.isPlaying, "Switching to \(id) keeps playing")
            XCTAssertEqual(playback.position, 7.5, "Switching to \(id) keeps the position")
        }
        XCTAssertTrue(store.design(for: .waterfall, playback: playback) === waterfall, "Each design keeps its instance (and zoom)")

        playback.pause()
        _ = store.design(for: .ribbon, playback: playback)
        XCTAssertFalse(playback.isPlaying)
        XCTAssertEqual(playback.position, 7.5)
    }

    func testEveryDesignDescribesItselfForVoiceOver() throws {
        let engine = SilentEngine()
        let playback = RollPlayback()
        var notes: [TranscribedNote] = []
        for i in 0..<12 { notes.append(note(Double(i) * 0.4, Double(i) * 0.4 + 0.3, 60 + i % 5, 70)) }
        try playback.load(Transcription(audioFileUrl: URL(fileURLWithPath: "/dev/null"), notes: notes,
                                        pedals: [SustainPedalEvent(onset: 0, offset: 3)]), on: engine)
        playback.seek(to: 1)
        let ribbon = RibbonDesign(playback: playback)
        XCTAssertEqual(ribbon.accessibilitySummary, "Dynamic mezzo forte. Pedal down")
        let editor = EditorDesign(playback: playback)
        editor.select(0)
        XCTAssertTrue(editor.accessibilitySummary?.contains("Selected C4") == true)
        editor.select(nil)
        XCTAssertNil(editor.selection)
    }
}


// MARK: - Overview and strip drags, stems, chip, pedalled tails

@MainActor
private func render(_ design: any RollDesign, size: CGSize = CGSize(width: 402, height: 874), insets: EdgeInsets = EdgeInsets(top: 60, leading: 0, bottom: 80, trailing: 0),
                    time: TimeInterval = 0, reduceMotion: Bool = true) {
    let content = Canvas { context, canvasSize in
        let frame = RollFrame(size: canvasSize, occupiedInsets: insets, position: 0, isPlaying: false, time: time,
                              palette: RollPalette.resolve(.light), reduceMotion: reduceMotion, labelSize: 11)
        design.draw(in: &context, frame: frame)
    }
    .frame(width: size.width, height: size.height)
    let renderer = ImageRenderer(content: content)
    _ = renderer.cgImage
}

@MainActor
final class OverviewDragTests: XCTestCase {
    private func makePlayback() throws -> RollPlayback {
        let playback = RollPlayback()
        let notes = (0..<20).map { note(Double($0), Double($0) + 0.5, 60 + $0 % 7) }
        try playback.load(Transcription(audioFileUrl: URL(fileURLWithPath: "/dev/null"), notes: notes), on: SilentEngine())
        playback.seek(to: 5)
        return playback
    }

    func testEditorOverviewDoesNotSeekUntilTheTouchIsATapOrMoves() throws {
        let playback = try makePlayback()
        let design = EditorDesign(playback: playback)
        render(design)
        let layout = try XCTUnwrap(design.layout)
        let point = CGPoint(x: layout.overview.maxX - 20, y: layout.overview.midY)

        // A pinch takes the touch: nothing moved.
        var handler = try XCTUnwrap(design.beginDrag(at: point))
        XCTAssertEqual(playback.position, 5, "Touch-down alone does not seek")
        XCTAssertFalse(playback.isScrubbing)
        handler.cancelled()
        XCTAssertEqual(playback.position, 5)

        // A tap jumps.
        handler = try XCTUnwrap(design.beginDrag(at: point))
        handler.ended(point, .zero)
        XCTAssertGreaterThan(playback.position, 15)

        // A drag that is cancelled restores the position it started from.
        playback.seek(to: 5)
        handler = try XCTUnwrap(design.beginDrag(at: point))
        handler.changed(CGPoint(x: point.x - 60, y: point.y))
        XCTAssertTrue(playback.isScrubbing)
        XCTAssertNotEqual(playback.position, 5)
        handler.cancelled()
        XCTAssertFalse(playback.isScrubbing)
        XCTAssertEqual(playback.position, 5, accuracy: 1e-9)
    }

    func testRibbonStripDoesNotSeekUntilTheTouchIsATapOrMoves() throws {
        let playback = try makePlayback()
        let design = RibbonDesign(playback: playback)
        render(design)
        let layout = try XCTUnwrap(design.layout)
        let point = CGPoint(x: layout.strip.maxX - 30, y: layout.strip.midY)

        var handler = try XCTUnwrap(design.beginDrag(at: point))
        XCTAssertEqual(playback.position, 5)
        handler.cancelled()
        XCTAssertEqual(playback.position, 5)

        handler = try XCTUnwrap(design.beginDrag(at: point))
        handler.ended(point, .zero)
        XCTAssertGreaterThan(playback.position, 15)

        playback.seek(to: 5)
        handler = try XCTUnwrap(design.beginDrag(at: point))
        handler.changed(CGPoint(x: point.x - 80, y: point.y))
        XCTAssertNotEqual(playback.position, 5)
        handler.cancelled()
        XCTAssertEqual(playback.position, 5, accuracy: 1e-9)
    }

    /// A mouse wheel only turns up and down: wheel down moves forward over the Ribbon's roll, and
    /// does nothing over its strip or keys. A trackpad stays directional.
    func testAWheelMovesThroughTheMusicOverTheRibbonsRoll() throws {
        let playback = try makePlayback()
        let design = RibbonDesign(playback: playback)
        render(design)
        let layout = try XCTUnwrap(design.layout)
        let scale = Double(design.pixelsPerSecond)
        func scroll(_ input: RollScrollInput, at point: CGPoint, by dy: CGFloat, velocity: CGFloat = 0) throws {
            playback.seek(to: 5)
            var scroll = try XCTUnwrap(RollScrollTracker(at: point, input: input, design: design))
            scroll.scroll(by: CGPoint(x: 0, y: dy))
            scroll.end(velocity: CGVector(dx: 0, dy: velocity))
        }
        let roll = CGPoint(x: layout.roll.midX, y: layout.roll.midY)
        try scroll(.wheel, at: roll, by: -40)
        XCTAssertEqual(playback.position, 5 + 40 / scale, accuracy: 1e-6, "wheel down")
        try scroll(.wheel, at: roll, by: 40)
        XCTAssertEqual(playback.position, 5 - 40 / scale, accuracy: 1e-6, "wheel up")
        try scroll(.wheel, at: roll, by: -40, velocity: -800)
        XCTAssertGreaterThan(try XCTUnwrap(playback.inertia).position(at: .greatestFiniteMagnitude), playback.position, "coasts on")
        for (input, point) in [(RollScrollInput.trackpad, roll), (.wheel, CGPoint(x: layout.strip.midX, y: layout.strip.midY)),
                               (.wheel, CGPoint(x: layout.roll.minX - 4, y: layout.roll.midY))] {
            try scroll(input, at: point, by: -40)
            XCTAssertEqual(playback.position, 5, accuracy: 1e-9)
        }
    }

    /// The Editor's ruler and the Ribbon's roll: dragging left moves forward at the design's scale
    /// once the finger has moved, a flick coasts on, and a cancelled drag stays where it is.
    func testScrubbingFollowsTheFingerAndCoastsInTheEditorAndTheRibbon() async throws {
        func check(_ design: any RollDesign, _ playback: RollPlayback, at point: CGPoint, pixelsPerSecond: Double,
                   line: UInt = #line) async throws {
            try await settle(design)
            XCTAssertFalse(design.needsAnimationFrames, line: line)
            var handler = try XCTUnwrap(design.beginDrag(at: point), line: line)
            XCTAssertTrue(design.needsAnimationFrames, line: line)
            handler.changed(CGPoint(x: point.x - 5, y: point.y))
            XCTAssertFalse(playback.isScrubbing, "may still be a tap", line: line)
            handler.changed(CGPoint(x: point.x - 10, y: point.y))
            XCTAssertTrue(playback.isScrubbing, line: line)
            handler.changed(CGPoint(x: point.x - 60, y: point.y))
            XCTAssertEqual(playback.position, 5 + 55 / pixelsPerSecond, accuracy: 1e-6, line: line)
            handler.ended(CGPoint(x: point.x - 60, y: point.y), CGVector(dx: -800, dy: 0))
            XCTAssertTrue(playback.isCoasting, "a flick", line: line)
            XCTAssertFalse(design.needsAnimationFrames, "the finger is gone", line: line)
            XCTAssertGreaterThan(try XCTUnwrap(playback.inertia).position(at: .greatestFiniteMagnitude), playback.position, "forward", line: line)

            playback.seek(to: 5)
            handler = try XCTUnwrap(design.beginDrag(at: point), line: line)
            handler.changed(CGPoint(x: point.x + 50, y: point.y))
            XCTAssertTrue(design.needsAnimationFrames, line: line)
            handler.cancelled()
            XCTAssertFalse(design.needsAnimationFrames, "the touch was taken", line: line)
            XCTAssertFalse(playback.isScrubbing, line: line)
            XCTAssertFalse(playback.isCoasting, line: line)
            XCTAssertEqual(playback.position, 5 - 50 / pixelsPerSecond, accuracy: 1e-6, line: line)
        }
        let editorPlayback = try makePlayback()
        let editor = EditorDesign(playback: editorPlayback)
        render(editor)
        let ruler = try XCTUnwrap(editor.layout).ruler
        try await check(editor, editorPlayback, at: CGPoint(x: ruler.midX, y: ruler.midY), pixelsPerSecond: Double(editor.pixelsPerSecond))

        let ribbonPlayback = try makePlayback()
        let ribbon = RibbonDesign(playback: ribbonPlayback)
        render(ribbon)
        let roll = try XCTUnwrap(ribbon.layout).roll
        try await check(ribbon, ribbonPlayback, at: CGPoint(x: roll.midX, y: roll.midY), pixelsPerSecond: Double(ribbon.pixelsPerSecond))
    }

    /// Renders frames until the design needs no more. Returns the time of the last one.
    @discardableResult
    private func settle(_ design: any RollDesign, from start: TimeInterval = 0, reduceMotion: Bool = true) async throws -> TimeInterval {
        var time = start
        for _ in 0..<600 where design.needsAnimationFrames {
            time += 1.0 / 60
            render(design, time: time, reduceMotion: reduceMotion)
            try await Task.sleep(for: .milliseconds(1)) // published after the frame
        }
        return time
    }

    /// The Waterfall asks for frames (and the host hears of it) while its key range eases, and
    /// stops when it has arrived.
    func testTheWaterfallRunsTheTimelineOnlyWhileItAnimates() async throws {
        let playback = try makePlayback()
        let design = WaterfallDesign(playback: playback)
        func whiteKeyWidth() throws -> CGFloat { try XCTUnwrap(design.layout).keyboard.whiteKeyExtent }
        let settled = try await settle(design, reduceMotion: false)
        XCTAssertFalse(design.needsAnimationFrames, "settled")

        let notified = expectation(description: "the host is told")
        withObservationTracking { _ = design.needsAnimationFrames } onChange: { notified.fulfill() }
        design.setRangeMode(.all)
        XCTAssertTrue(design.needsAnimationFrames, "the range changes")
        await fulfillment(of: [notified], timeout: 1)
        let arrived = try await settle(design, from: settled, reduceMotion: false)
        XCTAssertFalse(design.needsAnimationFrames, "settled again")
        XCTAssertGreaterThan(arrived - settled, 0.1, "It eased rather than jumped")
        XCTAssertEqual(try whiteKeyWidth(), 402 / 52, accuracy: 0.05, "All 88 keys are shown")
    }

    func testOverviewDragFollowsTheCurrentLayoutWhenTheCanvasResizesMidDrag() throws {
        let playback = try makePlayback()
        let design = EditorDesign(playback: playback)
        render(design, size: CGSize(width: 402, height: 874))
        let start = try XCTUnwrap(design.layout)
        let point = CGPoint(x: start.overview.minX + EditorOverview.inset, y: start.overview.midY)
        let handler = try XCTUnwrap(design.beginDrag(at: point))
        handler.changed(CGPoint(x: point.x + 10, y: point.y))
        // Wider canvas (iPad window resize): the right end of the overview is somewhere else now.
        render(design, size: CGSize(width: 802, height: 874))
        let wide = try XCTUnwrap(design.layout)
        handler.changed(CGPoint(x: wide.overview.maxX - EditorOverview.inset, y: point.y))
        XCTAssertEqual(playback.heldPosition, playback.duration, accuracy: 0.01, "The right end of the current overview is the end of the piece")
        handler.cancelled()
    }
}

final class EditorLaneAndChipTests: XCTestCase {
    func testStemHitUsesTheTipsHeightInAChord() {
        let layout = EditorLayout(size: CGSize(width: 402, height: 874), insets: EdgeInsets(top: 60, leading: 0, bottom: 80, trailing: 0), labelSize: 11)
        let viewport = EditorViewport(roll: layout.roll, playheadX: layout.playheadX, position: 10, pixelsPerSecond: 100,
                                      pitch: .fitted(to: 55...70))
        // A chord: three notes at one onset with different velocities (sorted by key: 0 is the quietest).
        let model = RollModel(notes: [note(10, 11, 55, 30), note(10, 11, 60, 120), note(10, 11, 64, 75)], pedals: [], duration: 20)
        func tip(_ index: Int) -> CGPoint {
            CGPoint(x: viewport.x(10) + 0.75, y: layout.stemBase - CGFloat(model.notes[index].velocity) * layout.stemScale)
        }
        for index in model.notes.indices {
            XCTAssertEqual(layout.hitStem(at: tip(index), in: model, viewport: viewport, selected: nil), index, "tip of note \(index)")
        }
        // Away from every tip in y but within the x tolerance: nearest x (the first of the chord).
        let far = CGPoint(x: tip(0).x + 2, y: layout.velocity.minY - 100)
        XCTAssertEqual(layout.hitStem(at: far, in: model, viewport: viewport, selected: nil), 0)
        XCTAssertNil(layout.hitStem(at: CGPoint(x: tip(0).x + 60, y: tip(0).y), in: model, viewport: viewport, selected: nil))
    }

    func testSelectionChipStaysClearOfTheNoteAndItsNeighbouringRows() {
        let roll = CGRect(x: 44, y: 100, width: 356, height: 300)
        let size = CGSize(width: 220, height: 28)
        let rowHeight: CGFloat = 20
        for noteY in stride(from: roll.minY, through: roll.maxY - rowHeight, by: 5) {
            let note = CGRect(x: 120, y: noteY, width: 60, height: rowHeight - 1)
            let chip = EditorSelectionChip.frame(size: size, noteRect: note, roll: roll, rowHeight: rowHeight)
            XCTAssertTrue(roll.contains(chip), "inside the roll at \(noteY)")
            XCTAssertFalse(chip.intersects(note.insetBy(dx: 0, dy: -rowHeight)), "clear of the note and the rows around it at \(noteY)")
        }
        // Very few rows visible: the chip still never covers the note.
        let short = CGRect(x: 44, y: 100, width: 356, height: 100)
        let note = CGRect(x: 120, y: 110, width: 60, height: 19)
        let chip = EditorSelectionChip.frame(size: size, noteRect: note, roll: short, rowHeight: 20)
        XCTAssertFalse(chip.intersects(note))
    }
}

final class RibbonTailHitTests: XCTestCase {
    func testPedalledTailIsTappable() {
        let layout = RibbonLayout(size: CGSize(width: 402, height: 874), insets: EdgeInsets(top: 60, leading: 0, bottom: 80, trailing: 0), keyRange: 50...70)
        let pedals = [SustainPedalEvent(onset: 0, offset: 6)]
        let model = RollModel(notes: [note(1, 1.5, 60, 90)], pedals: pedals, duration: 10)
        let release = model.notes[0].release
        XCTAssertGreaterThan(release, 3, "The pedal keeps the string ringing")
        let pps: CGFloat = 30
        let inTail = CGPoint(x: layout.x(release - 0.2, position: 1, pixelsPerSecond: pps), y: layout.y(60))
        XCTAssertEqual(layout.hitStroke(at: inTail, in: model, position: 1, pixelsPerSecond: pps), 0)
        let pastTail = CGPoint(x: layout.x(release + 0.5, position: 1, pixelsPerSecond: pps), y: layout.y(60))
        XCTAssertNil(layout.hitStroke(at: pastTail, in: model, position: 1, pixelsPerSecond: pps))
    }
}
