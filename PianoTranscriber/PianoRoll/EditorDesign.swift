//
//  EditorDesign.swift
//  PianoTranscriber
//
//  B · Editor: for checking a transcription. A horizontal time axis under a fixed playhead, a
//  seconds ruler, a keyboard gutter fitted to the piece (treble at the top, C labels, middle C,
//  an 88-key locator), octave bands and black-key rows, notes coloured by hand with velocity as
//  lightness, a velocity lane (stems) and a pedal lane under the roll, and an overview of the
//  whole piece at the top with a draggable viewport. Ported from design/piano-roll-prototypes.html.
//
//  Gestures: drag sideways scrubs (flick to coast), drag up/down pans pitch, pinch zooms time
//  (a vertical pinch zooms pitch), tap a note to select it, drag the overview to jump.
//  Editing (move, resize, delete, undo, velocity stems, loops on the ruler) comes later; the
//  selection is kept as an index into the model so editing can act on it.
//

import SwiftUI
import UIKit

// MARK: - Pure geometry

/// The visible pitch rows: `rows` semitones whose top edge is at `top` (in key units, so key
/// `k`'s row spans `k - 0.5 … k + 0.5`, drawn top to bottom from `top`).
struct EditorPitchWindow: Equatable, Sendable {
    static let minimumRows = 12.0
    static let maximumRows = 88.0
    /// The top edge of A0's … C8's row range.
    static let lowestEdge = Double(PianoKeys.lowest) - 0.5
    static let highestEdge = Double(PianoKeys.highest) + 0.5

    var top: Double
    var rows: Double

    init(top: Double, rows: Double) {
        self.top = top
        self.rows = rows
        clamp()
    }

    /// The piece's keys with a row and a half above and below (at least 14 rows).
    static func fitted(to keys: ClosedRange<Int>?) -> EditorPitchWindow {
        let keys = keys ?? 48...72
        return EditorPitchWindow(top: Double(keys.upperBound) + 1.5, rows: max(14, Double(keys.upperBound - keys.lowerBound + 3)))
    }

    static let all = EditorPitchWindow(top: highestEdge, rows: maximumRows)

    var bottom: Double { top - rows }

    mutating func clamp() {
        rows = min(max(rows, Self.minimumRows), Self.maximumRows)
        top = min(max(top, Self.lowestEdge + rows), Self.highestEdge)
    }

    /// Moves the window by `rows` semitones (positive: towards the treble).
    func panned(by delta: Double) -> EditorPitchWindow {
        EditorPitchWindow(top: top + delta, rows: rows)
    }

    /// Shows `rows` rows, keeping the pitch at `anchor` (0 = top edge, 1 = bottom edge) in place.
    func zoomed(rows newRows: Double, anchor: Double) -> EditorPitchWindow {
        let fraction = min(max(anchor, 0), 1)
        let clampedRows = min(max(newRows, Self.minimumRows), Self.maximumRows)
        let pitch = top - fraction * rows
        return EditorPitchWindow(top: pitch + fraction * clampedRows, rows: clampedRows)
    }
}

/// Maps time and pitch to the roll for one frame: a fixed playhead at `playheadX`.
struct EditorViewport: Equatable, Sendable {
    static let minimumPixelsPerSecond: CGFloat = 12
    static let maximumPixelsPerSecond: CGFloat = 800
    static let defaultPixelsPerSecond: CGFloat = 90

    /// Where notes are drawn.
    var roll: CGRect
    var playheadX: CGFloat
    var position: Double
    var pixelsPerSecond: CGFloat
    var pitch: EditorPitchWindow

    var rowHeight: CGFloat { roll.height / CGFloat(pitch.rows) }

    func x(_ time: Double) -> CGFloat { playheadX + CGFloat(time - position) * pixelsPerSecond }

    func time(atX x: CGFloat) -> Double { position + Double((x - playheadX) / pixelsPerSecond) }

    /// Top of key `key`'s row.
    func rowTop(_ key: Int) -> CGFloat { roll.minY + CGFloat(pitch.top - (Double(key) + 0.5)) * rowHeight }

    /// The key whose row contains `y` (clamped to the piano).
    func key(atY y: CGFloat) -> Int {
        let pitchAtY = pitch.top - Double((y - roll.minY) / rowHeight)
        return min(max(Int((pitchAtY + 0.5).rounded(.down)), PianoKeys.lowest), PianoKeys.highest)
    }

    /// Keys with at least part of their row inside the roll.
    var visibleKeys: ClosedRange<Int> {
        let low = max(PianoKeys.lowest, Int((pitch.bottom + 0.5).rounded(.down)))
        let high = min(PianoKeys.highest, Int((pitch.top - 0.5).rounded(.up)))
        return low...max(low, high)
    }

    /// The times at the left and right edges of the roll.
    var visibleTimes: ClosedRange<Double> { time(atX: roll.minX)...time(atX: roll.maxX) }

    /// A note's rectangle (at least 2.5 pt long).
    func noteRect(_ note: RollNote) -> CGRect {
        let x0 = x(note.onset)
        let x1 = max(x0 + 2.5, x(note.offset))
        let rowHeight = rowHeight
        return CGRect(x: x0, y: rowTop(note.key) + 0.5, width: x1 - x0, height: max(1.5, rowHeight - 1))
    }

    /// The note under a tap: within 2 pt of its ends and nearest by row (within half a row, at
    /// least 7 pt). The selected note wins within a slightly larger area, so it stays easy to hit.
    func hitNote(at point: CGPoint, in model: RollModel, selected: Int?) -> Int? {
        guard roll.contains(point) else { return nil }
        let rowHeight = rowHeight
        if let selected, model.notes.indices.contains(selected) {
            let rect = noteRect(model.notes[selected])
            if point.x >= rect.minX - 2, point.x <= rect.maxX + 10,
               abs(point.y - (rowTop(model.notes[selected].key) + rowHeight / 2)) <= max(rowHeight / 2 + 2, 8) {
                return selected
            }
        }
        var best: Int?
        var bestDistance = CGFloat.greatestFiniteMagnitude
        let tolerance = max(rowHeight / 2, 7)
        model.forEachNote(from: time(atX: point.x - 4.5), to: time(atX: point.x + 2)) { index, note in
            let rect = noteRect(note)
            guard point.x >= rect.minX - 2, point.x <= rect.maxX + 2 else { return }
            let distance = abs(point.y - (rowTop(note.key) + rowHeight / 2))
            if distance <= tolerance, distance < bestDistance {
                bestDistance = distance
                best = index
            }
        }
        return best
    }
}

/// The whole-piece overview strip: time across `rect` (8 pt in from each end).
struct EditorOverview: Equatable, Sendable {
    static let inset: CGFloat = 8

    var rect: CGRect
    var duration: Double

    private var usableWidth: CGFloat { max(1, rect.width - 2 * Self.inset) }

    func x(_ time: Double) -> CGFloat {
        rect.minX + Self.inset + (duration > 0 ? CGFloat(time / duration) : 0) * usableWidth
    }

    func time(atX x: CGFloat) -> Double {
        min(max(Double((x - rect.minX - Self.inset) / usableWidth) * duration, 0), duration)
    }

    /// The frame marking `visible` (at least 4 pt wide), clamped to the piece.
    func viewport(_ visible: ClosedRange<Double>) -> CGRect {
        let x0 = x(max(0, visible.lowerBound))
        let x1 = x(min(duration, visible.upperBound))
        return CGRect(x: x0, y: rect.minY + 1.5, width: max(4, x1 - x0), height: max(1, rect.height - 3))
    }

    /// Dragging the overview moves the position by the finger: grabbed inside the viewport, the
    /// playhead keeps its offset from the finger; grabbed outside, the viewport centres on it.
    /// Returns `position - time under finger` to keep while dragging.
    static func grabOffset(touchTime: Double, visible: ClosedRange<Double>, position: Double) -> Double {
        let anchor = visible.contains(touchTime) ? touchTime : (visible.lowerBound + visible.upperBound) / 2
        return position - anchor
    }
}

/// Ruler and grid spacing: minor ticks at least 16 pt apart, labelled majors at least `labelSpacing`.
struct EditorTimeGrid: Equatable, Sendable {
    var minor: Double
    var ratio: Int
    var major: Double { minor * Double(ratio) }

    init(pixelsPerSecond: CGFloat, labelSpacing: CGFloat = 64) {
        let pps = Double(pixelsPerSecond)
        let minor = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60].first { $0 * pps >= 16 } ?? 60
        self.minor = minor
        ratio = [2, 4, 5, 10, 20].first { minor * Double($0) * pps >= Double(labelSpacing) } ?? 10
    }

    /// Label for a major tick: `m:ss`, or `m:ss.t` below one second.
    func label(_ time: Double) -> String {
        major >= 1 ? RollTimeFormat.short(time) : RollTimeFormat.tenths(time)
    }
}

/// Where everything sits (canvas coordinates). Essentials stay inside the unobstructed rect.
struct EditorLayout: Equatable, Sendable {
    static let overviewHeight: CGFloat = 30
    static let pedalHeight: CGFloat = 20
    static let playheadFraction: CGFloat = 0.3

    var size: CGSize
    var content: CGRect
    var overview: CGRect
    var ruler: CGRect
    var gutter: CGRect
    var roll: CGRect
    var velocity: CGRect
    var pedal: CGRect
    var playheadX: CGFloat

    init(size: CGSize, insets: EdgeInsets, labelSize: CGFloat) {
        self.size = size
        content = CGRect(x: insets.leading, y: insets.top, width: max(1, size.width - insets.leading - insets.trailing),
                         height: max(1, size.height - insets.top - insets.bottom))
        let gutterWidth = max(44, (labelSize * 2.2 + 20).rounded())
        let rulerHeight = max(22, (labelSize + 11).rounded())
        let top = content.minY + 6
        let bottom = content.maxY - 6
        let available = max(0, bottom - top)
        let velocityHeight = min(max(available * 0.1, 38), 54).rounded()
        overview = CGRect(x: content.minX, y: top, width: content.width, height: Self.overviewHeight)
        let rollX = content.minX + gutterWidth
        ruler = CGRect(x: rollX, y: overview.maxY + 4, width: max(1, size.width - rollX), height: rulerHeight)
        let laneTop = max(ruler.maxY + 40, bottom - Self.pedalHeight - velocityHeight)
        roll = CGRect(x: rollX, y: ruler.maxY, width: ruler.width, height: max(1, laneTop - ruler.maxY))
        gutter = CGRect(x: content.minX, y: roll.minY, width: gutterWidth, height: roll.height)
        velocity = CGRect(x: rollX, y: roll.maxY, width: roll.width, height: velocityHeight)
        pedal = CGRect(x: rollX, y: velocity.maxY, width: roll.width, height: Self.pedalHeight)
        playheadX = (rollX + (content.maxX - rollX) * Self.playheadFraction).rounded()
    }

    /// Baseline and scale of the velocity stems.
    var stemBase: CGFloat { velocity.maxY - 5 }
    var stemScale: CGFloat { (velocity.height - 11) / 127 }

    /// How far a stem's tip may be from a tap to be hit, and how far its x may be otherwise.
    static let stemTipTolerance: CGFloat = 16

    /// The stem under a tap in the velocity lane: the nearest tip (in x and y, so the tallest stem
    /// of a chord is reachable) within `stemTipTolerance`, else the nearest stem by x alone. The
    /// selected note wins ties by x within a few extra points.
    func hitStem(at point: CGPoint, in model: RollModel, viewport: EditorViewport, selected: Int?) -> Int? {
        var nearestTip: Int?
        var tipDistance = Self.stemTipTolerance
        var nearestX: Int?
        var xDistance = Self.stemTipTolerance
        let base = stemBase
        let scale = stemScale
        model.forEachNote(from: viewport.time(atX: point.x - 20), to: viewport.time(atX: point.x + 20)) { index, note in
            let dx = abs(viewport.x(note.onset) + 0.75 - point.x)
            let tipY = base - CGFloat(note.velocity) * scale
            let toTip = hypot(dx, point.y - tipY)
            if toTip < tipDistance {
                tipDistance = toTip
                nearestTip = index
            }
            let biased = dx - (index == selected ? 6 : 0)
            if biased < xDistance {
                xDistance = biased
                nearestX = index
            }
        }
        return nearestTip ?? nearestX
    }
}

/// The selected note (an index into the model, checked against the note it pointed at).
struct EditorSelection: Equatable, Sendable {
    var index: Int
    var note: RollNote

    /// "C4", "mf · vel 72 · 0.45 s · right hand?" for the info chip.
    var title: String { PianoKeys.name(note.key) }
    var details: String {
        let hand = note.hand == .right ? String(localized: "right hand?") : String(localized: "left hand?")
        let duration = String(format: "%.2f s", note.duration)
        return "\(RollDynamic(velocity: note.velocity).marking) · vel \(note.velocity) · \(duration) · \(hand)"
    }

    var spoken: String {
        let hand = note.hand == .right ? String(localized: "probably right hand") : String(localized: "probably left hand")
        return String(localized: "Selected \(PianoKeys.name(note.key)), \(RollDynamic(velocity: note.velocity).spokenName), velocity \(note.velocity), \(String(format: "%.2f", note.duration)) seconds, \(hand)")
    }
}

/// Where the floating selection chip sits: clear of the selected note and the rows directly above
/// and below it. Preferably just beyond those rows, above the note, else below; when the roll
/// is too short for either, docked to the top or bottom edge, whichever is farther from the note.
enum EditorSelectionChip {
    static func frame(size: CGSize, noteRect: CGRect, roll: CGRect, rowHeight: CGFloat) -> CGRect {
        let x = min(max(noteRect.minX, roll.minX + 6), max(roll.minX + 6, roll.maxX - size.width - 6))
        let keepClear = noteRect.insetBy(dx: 0, dy: -rowHeight)
        let minY = roll.minY + 4
        let maxY = roll.maxY - size.height - 4
        let gap: CGFloat = 4
        let above = keepClear.minY - gap - size.height
        let below = keepClear.maxY + gap
        func chip(_ y: CGFloat) -> CGRect { CGRect(x: x, y: y, width: size.width, height: size.height) }
        if above >= minY { return chip(above) }
        if below <= maxY { return chip(below) }
        // Neither fits: dock at the edge farther from the note.
        let top = chip(minY)
        let bottom = chip(max(minY, maxY))
        return abs(top.midY - noteRect.midY) >= abs(bottom.midY - noteRect.midY) ? top : bottom
    }
}

// MARK: - Style

/// The Editor's colours for one appearance, derived once from `RollPalette`.
struct EditorStyle: Sendable {
    let tokens: RollPalette.Editor
    let isDark: Bool
    let notes: HandRamps
    let soundingNotes: HandRamps
    let shadow: Color
    /// The score's bar lines, beat lines and bar numbers: faint, under the notes.
    let barLine: Color
    let beatLine: Color
    let barNumber: Color

    static let light = EditorStyle(palette: .light)
    static let dark = EditorStyle(palette: .dark)

    init(palette: RollPalette) {
        tokens = palette.editor
        isDark = palette.isDark
        notes = tokens.hands
        soundingNotes = tokens.hands.mixed(with: isDark ? .white : .black, amount: isDark ? 0.35 : 0.2)
        shadow = palette.chrome.shadow.color
        barLine = tokens.gridStrong.withOpacity(0.2).color
        beatLine = tokens.grid.withOpacity(isDark ? 0.06 : 0.07).color
        barNumber = tokens.text.color
    }

    static func resolve(_ palette: RollPalette) -> EditorStyle { palette.isDark ? dark : light }

    /// Text on a note of `color`.
    func ink(on color: RollColor) -> Color {
        color.luminance > 0.4 ? Color.black.opacity(0.62) : Color.white.opacity(0.9)
    }
}

// MARK: - Design

@MainActor
@Observable
final class EditorDesign: RollDesign {
    let id = RollDesignID.editor
    private(set) var selection: EditorSelection?
    /// Which pitch preset the window matches ("fit", "all"), for the ••• menu.
    private(set) var pitchPreset: String? = "fit"
    private var isInteracting = false
    /// Changes every frame of a pan or pinch, so it is not observed (see `pitchPreset`).
    @ObservationIgnored private(set) var pitch: EditorPitchWindow? {
        didSet { updatePitchPreset() }
    }
    @ObservationIgnored private let gate = RollAnimationGate()

    @ObservationIgnored private let playback: RollPlayback
    @ObservationIgnored private var pixelsPerSecond = EditorViewport.defaultPixelsPerSecond
    @ObservationIgnored private(set) var layout: EditorLayout?
    @ObservationIgnored private(set) var viewport: EditorViewport?
    @ObservationIgnored private var loadedGeneration = -1
    @ObservationIgnored private var pinchStart: (pixelsPerSecond: CGFloat, pitch: EditorPitchWindow, anchor: Double)?
    // Per-frame scratch.
    @ObservationIgnored private var pressed = [RollNote?](repeating: nil, count: 128)
    @ObservationIgnored private var sounding: [RollNote] = []
    // Caches of time-independent drawing.
    @ObservationIgnored private var rowCache: RowCache?
    @ObservationIgnored private var overviewImage: (key: OverviewKey, image: CGImage)?

    private struct RowCache {
        var roll: CGRect
        var gutter: CGRect
        var pitch: EditorPitchWindow
        var bands = Path()
        var blackRows = Path()
        var octaveLines = Path()
        var middleC: CGRect?
        var blackKeys = Path()
        var keyLines = Path()
    }

    private struct OverviewKey: Equatable {
        var generation: Int
        var size: CGSize
        var isDark: Bool
        var scale: CGFloat
    }

    init(playback: RollPlayback) {
        self.playback = playback
        sounding.reserveCapacity(64)
    }

    var needsAnimationFrames: Bool { gate.isRunning || isInteracting }
    var transportMiddle: RollTransportMiddle { .preciseTime }

    func chromeStyle(in palette: RollPalette) -> RollChromeStyle {
        RollChromeStyle(accent: palette.editor.accent, accentInk: palette.editor.accentInk, densityRamp: palette.editor.hands.right)
    }

    var accessorySections: [RollAccessorySection] {
        [RollAccessorySection(
            id: "pitch",
            title: "Pitch",
            options: [.init(id: "fit", title: "Fit to Piece"), .init(id: "all", title: "All 88")],
            selectedID: pitchPreset,
            select: { [weak self] id in
                guard let self else { return }
                self.pitch = id == "all" ? .all : EditorPitchWindow.fitted(to: self.playback.model.keyRange)
                self.gate.request()
            }
        )]
    }

    var accessibilitySummary: String? {
        var parts: [String] = []
        if let viewport {
            let keys = viewport.visibleKeys
            let seconds = Double(viewport.roll.width / viewport.pixelsPerSecond)
            parts.append(String(localized: "Keys \(PianoKeys.name(keys.lowerBound)) to \(PianoKeys.name(keys.upperBound)), \(String(format: "%.1f", seconds)) seconds on screen"))
        }
        if let selection {
            parts.append(selection.spoken)
        }
        return parts.isEmpty ? nil : parts.joined(separator: ". ")
    }

    private func updatePitchPreset() {
        let fitted = EditorPitchWindow.fitted(to: playback.model.keyRange)
        let preset: String? = pitch == nil || pitch == fitted ? "fit" : pitch == .all ? "all" : nil
        if preset != pitchPreset { pitchPreset = preset }
    }

    // MARK: Drawing

    func draw(in context: inout GraphicsContext, frame: RollFrame) {
        let model = playback.model
        var isReloaded = false
        if playback.loadGeneration != loadedGeneration {
            loadedGeneration = playback.loadGeneration
            overviewImage = nil
            isReloaded = true
            // Observed state is reset after the frame, never while drawing.
            Task { @MainActor [weak self] in
                self?.pitch = nil
                self?.selection = nil
            }
        }
        let style = EditorStyle.resolve(frame.palette)
        let tokens = style.tokens
        let layout = EditorLayout(size: frame.size, insets: frame.occupiedInsets, labelSize: frame.labelSize)
        self.layout = layout
        let window = (isReloaded ? nil : pitch) ?? EditorPitchWindow.fitted(to: model.keyRange)
        let viewport = EditorViewport(roll: layout.roll, playheadX: layout.playheadX, position: frame.position,
                                      pixelsPerSecond: pixelsPerSecond, pitch: window)
        self.viewport = viewport
        let selection = isReloaded ? nil : self.selection
        let size = frame.size
        let roll = layout.roll
        let rowHeight = viewport.rowHeight
        let position = frame.position
        let times = viewport.visibleTimes
        let keys = viewport.visibleKeys

        // Backgrounds: the roll colour everywhere, the gutter column (and the side margin
        // left of it) and the lanes' label column in the gutter colour.
        context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(tokens.background.color))
        context.fill(Path(CGRect(x: 0, y: layout.ruler.minY, width: layout.gutter.maxX, height: size.height - layout.ruler.minY)),
                     with: .color(tokens.gutter.color))

        // Roll background: octave bands, black-key rows, C lines, middle C.
        let rows = rowGeometry(layout: layout, viewport: viewport)
        var rollContext = context
        rollContext.clip(to: Path(roll))
        rollContext.fill(rows.bands, with: .color(tokens.octaveBand.color))
        rollContext.fill(rows.blackRows, with: .color(tokens.blackKeyRow.color))
        rollContext.fill(rows.octaveLines, with: .color(tokens.gridStrong.color))
        if let middleC = rows.middleC {
            var accent = rollContext
            accent.opacity = 0.5
            accent.fill(Path(middleC), with: .color(tokens.accent.color))
        }
        let grid = EditorTimeGrid(pixelsPerSecond: pixelsPerSecond, labelSpacing: max(64, frame.labelSize * 6))
        if let bars = frame.bars, !bars.isEmpty {
            // The score's bars replace the seconds grid in the roll (the ruler keeps the seconds).
            drawBars(bars, in: &rollContext, frame: frame, viewport: viewport, style: style)
        } else {
            var minorLines = Path()
            var majorLines = Path()
            var tick = Int((times.lowerBound / grid.minor).rounded(.up))
            let lastTick = Int((times.upperBound / grid.minor).rounded(.down))
            while tick <= lastTick {
                let x = viewport.x(Double(tick) * grid.minor)
                if tick % grid.ratio == 0 {
                    majorLines.addRect(CGRect(x: x, y: roll.minY, width: 0.5, height: roll.height))
                } else {
                    minorLines.addRect(CGRect(x: x, y: roll.minY, width: 0.5, height: roll.height))
                }
                tick += 1
            }
            rollContext.fill(minorLines, with: .color(tokens.grid.color))
            rollContext.fill(majorLines, with: .color(tokens.gridStrong.color))
        }

        // Notes. What is held at the playhead is collected before the pitch cull, so the gutter
        // and the locator show it even when its row is scrolled away.
        for key in 0..<128 { pressed[key] = nil }
        sounding.removeAll(keepingCapacity: true)
        let selectedIndex = selection?.index
        var selectedRect: CGRect?
        let showsNoteNames = rowHeight >= frame.labelSize + 2
        // Notes that end at the key release: a faint, thin tail after the note while the pedal
        // keeps the string sounding (up to `RollNote.release`), as in the Waterfall.
        if model.noteEnd == .keyRelease {
            var tails = rollContext
            tails.opacity = WaterfallDesign.pedalTailOpacity
            model.forEachRingingNote(from: times.lowerBound, to: times.upperBound) { _, note in
                guard note.isHeldByPedal, keys.contains(note.key) else { return }
                let rect = viewport.noteRect(note)
                let tailHeight = max(1.5, rect.height * 0.3)
                let tail = CGRect(x: rect.maxX, y: rect.midY - tailHeight / 2,
                                  width: max(0, viewport.x(note.release) - rect.maxX), height: tailHeight)
                tails.fill(Path(tail), with: .color(style.notes.color(note).color))
            }
        }
        model.forEachNote(from: times.lowerBound, to: times.upperBound) { index, note in
            let isSounding = note.isSounding(at: position)
            if isSounding {
                pressed[note.key] = note
                sounding.append(note)
            }
            guard keys.contains(note.key) else { return }
            let rect = viewport.noteRect(note)
            if index == selectedIndex { selectedRect = rect }
            let color = (isSounding ? style.soundingNotes : style.notes).color(note)
            var path = Path()
            WaterfallDesign.addRoundedRect(&path, rect, radius: min(3, rowHeight * 0.3))
            rollContext.fill(path, with: .color(color.color))
            if showsNoteNames, rect.width > 32 {
                let label = Text(PianoKeys.name(note.key))
                    .font(.system(size: frame.labelSize, weight: .semibold))
                    .foregroundStyle(style.ink(on: color))
                rollContext.draw(label, at: CGPoint(x: rect.minX + 4, y: rect.midY + 0.5), anchor: .leading)
            }
        }
        if let selectedRect {
            var outline = Path()
            WaterfallDesign.addRoundedRect(&outline, selectedRect.insetBy(dx: -1, dy: -1), radius: 3)
            rollContext.stroke(outline, with: .color(tokens.textStrong.color), lineWidth: 2)
        }

        drawGutter(in: &context, layout: layout, viewport: viewport, rows: rows, style: style, labelSize: frame.labelSize)
        drawLanes(in: &context, layout: layout, viewport: viewport, model: model, style: style, labelSize: frame.labelSize)
        drawRuler(in: &context, layout: layout, viewport: viewport, grid: grid, style: style, frame: frame)
        drawOverview(in: &context, layout: layout, viewport: viewport, model: model, style: style, palette: frame.palette)

        // Playhead.
        let playhead = layout.playheadX
        context.fill(Path(CGRect(x: playhead - 0.75, y: layout.ruler.minY + 4, width: 1.5, height: layout.pedal.maxY - layout.ruler.minY - 4)),
                     with: .color(tokens.accent.color))
        var marker = Path()
        marker.move(to: CGPoint(x: playhead - 6, y: layout.ruler.minY + 1))
        marker.addLine(to: CGPoint(x: playhead + 6, y: layout.ruler.minY + 1))
        marker.addLine(to: CGPoint(x: playhead, y: layout.ruler.minY + 9))
        marker.closeSubpath()
        context.fill(marker, with: .color(tokens.accent.color))

        if let selection, model.notes.indices.contains(selection.index) {
            drawSelectionChip(in: &context, selection: selection, viewport: viewport, style: style, labelSize: frame.labelSize)
        }

        gate.publish(false)
    }

    /// Bar lines down the roll, lighter beat lines between them, and bar numbers along its top edge
    /// (thinned out when bars are narrow), under the notes. A time signature is written beside the
    /// number where it changes.
    private func drawBars(_ bars: ScoreBars, in context: inout GraphicsContext, frame: RollFrame, viewport: EditorViewport,
                          style: EditorStyle) {
        let roll = viewport.roll
        let times = viewport.visibleTimes
        var barLines = Path()
        var beatLines = Path()
        bars.forEachBar(from: times.lowerBound, to: times.upperBound) { _, bar in
            if !bar.isPickup {
                barLines.addRect(CGRect(x: viewport.x(bar.start) - 0.5, y: roll.minY, width: 1, height: roll.height))
            }
            for beat in bar.beats where beat > bar.start + 1e-6 && times.contains(beat) {
                beatLines.addRect(CGRect(x: viewport.x(beat) - 0.25, y: roll.minY, width: 0.5, height: roll.height))
            }
        }
        if let last = bars.bars.last, times.contains(last.end) {
            barLines.addRect(CGRect(x: viewport.x(last.end) - 0.5, y: roll.minY, width: 1, height: roll.height))
        }
        var lines = context
        lines.opacity = frame.barsOpacity
        lines.fill(beatLines, with: .color(style.beatLine))
        lines.fill(barLines, with: .color(style.barLine))

    }

    /// Rows, bands and gutter keys depend only on the layout and the pitch window.
    private func rowGeometry(layout: EditorLayout, viewport: EditorViewport) -> RowCache {
        if let rowCache, rowCache.roll == layout.roll, rowCache.gutter == layout.gutter, rowCache.pitch == viewport.pitch {
            return rowCache
        }
        var cache = RowCache(roll: layout.roll, gutter: layout.gutter, pitch: viewport.pitch)
        let rowHeight = viewport.rowHeight
        let roll = layout.roll
        let keyX = layout.gutter.minX + 10
        let keyWidth = layout.gutter.maxX - keyX
        for key in viewport.visibleKeys {
            let y = viewport.rowTop(key)
            if (key / 12) % 2 == 0 { cache.bands.addRect(CGRect(x: roll.minX, y: y, width: roll.width, height: rowHeight)) }
            if PianoKeys.isBlack(key) {
                cache.blackRows.addRect(CGRect(x: roll.minX, y: y, width: roll.width, height: rowHeight))
                cache.blackKeys.addRect(CGRect(x: keyX, y: y + 0.5, width: keyWidth * 0.58, height: max(0.5, rowHeight - 1)))
            }
            if PianoKeys.isC(key) {
                if key == PianoKeys.middleC {
                    cache.middleC = CGRect(x: roll.minX, y: y + rowHeight - 0.5, width: roll.width, height: 1)
                } else {
                    cache.octaveLines.addRect(CGRect(x: roll.minX, y: y + rowHeight - 0.5, width: roll.width, height: 0.6))
                }
            }
            if key % 12 == 0 || key % 12 == 5 {
                cache.keyLines.addRect(CGRect(x: keyX, y: y + rowHeight - 0.5, width: keyWidth, height: 0.5))
            }
        }
        rowCache = cache
        return cache
    }

    private func drawGutter(in context: inout GraphicsContext, layout: EditorLayout, viewport: EditorViewport, rows: RowCache,
                            style: EditorStyle, labelSize: CGFloat) {
        let tokens = style.tokens
        let gutter = layout.gutter
        let rowHeight = viewport.rowHeight
        let keyX = gutter.minX + 10
        let keyWidth = gutter.maxX - keyX
        var gutterContext = context
        gutterContext.clip(to: Path(gutter))
        gutterContext.fill(Path(CGRect(x: keyX, y: gutter.minY, width: keyWidth, height: gutter.height)), with: .color(tokens.whiteKey.color))
        gutterContext.fill(rows.blackKeys, with: .color(tokens.blackKey.color))
        for key in viewport.visibleKeys {
            guard let note = pressed[key] else { continue }
            let y = viewport.rowTop(key)
            gutterContext.fill(Path(CGRect(x: keyX, y: y + 0.5, width: PianoKeys.isBlack(key) ? keyWidth * 0.58 : keyWidth, height: max(0.5, rowHeight - 1))),
                               with: .color(style.notes.color(note).color))
        }
        gutterContext.fill(rows.keyLines, with: .color(tokens.gridStrong.color))
        // C labels: fewer (never smaller) when rows get thin; middle C on an accent pill.
        let stride = OctaveLabels.stride(octaveExtent: rowHeight * 12, labelExtent: OctaveLabels.defaultLabelExtent * labelSize / 11)
        for key in viewport.visibleKeys where OctaveLabels.isLabelled(key, stride: stride) {
            let y = viewport.rowTop(key) + rowHeight / 2
            guard y - labelSize * 0.65 >= gutter.minY, y + labelSize * 0.65 <= gutter.maxY else { continue }
            let isMiddleC = key == PianoKeys.middleC
            if isMiddleC {
                let pillWidth = (labelSize * 2.2).rounded()
                var pill = Path()
                WaterfallDesign.addRoundedRect(&pill, CGRect(x: gutter.maxX - pillWidth - 2, y: y - labelSize * 0.68, width: pillWidth, height: labelSize * 1.36), radius: 4)
                gutterContext.fill(pill, with: .color(tokens.accent.color))
            }
            let label = Text(PianoKeys.name(key))
                .font(.system(size: labelSize, weight: isMiddleC ? .bold : .semibold))
                .foregroundStyle(isMiddleC ? tokens.accentInk.color : tokens.keyLabel.color)
            gutterContext.draw(label, at: CGPoint(x: gutter.maxX - 4, y: y + 0.5), anchor: .trailing)
        }

        // 88-key locator at the gutter's outer edge: one row per semitone, the window framed.
        let locatorTop = gutter.minY + 4
        let locatorHeight = max(1, gutter.height - 8)
        let keyHeight = locatorHeight / 88
        func locatorY(_ key: Double) -> CGFloat { locatorTop + CGFloat(Double(PianoKeys.highest) + 0.5 - key) * keyHeight }
        let stripX = gutter.minX + 2.5
        context.fill(Path(CGRect(x: stripX, y: locatorTop, width: 5, height: locatorHeight)), with: .color(tokens.whiteKey.color))
        var black = Path()
        for key in PianoKeys.range where PianoKeys.isBlack(key) {
            black.addRect(CGRect(x: stripX, y: locatorY(Double(key) + 0.5), width: 3.2, height: keyHeight))
        }
        context.fill(black, with: .color(tokens.blackKey.color))
        for note in sounding {
            context.fill(Path(CGRect(x: stripX, y: locatorY(Double(note.key) + 0.5), width: 5, height: max(1, keyHeight))),
                         with: .color(style.notes.color(note).color))
        }
        context.fill(Path(CGRect(x: stripX - 1, y: locatorY(Double(PianoKeys.middleC) + 0.5), width: 7, height: max(1.2, keyHeight))),
                     with: .color(tokens.accent.color))
        var frame = Path()
        WaterfallDesign.addRoundedRect(&frame, CGRect(x: stripX - 1.5, y: locatorY(viewport.pitch.top), width: 8,
                                                      height: CGFloat(viewport.pitch.rows) * keyHeight), radius: 2)
        context.stroke(frame, with: .color(tokens.accent.color), lineWidth: 1.2)
        context.fill(Path(CGRect(x: gutter.maxX - 0.5, y: gutter.minY, width: 0.5, height: gutter.height)), with: .color(tokens.gridStrong.color))
    }

    private func drawLanes(in context: inout GraphicsContext, layout: EditorLayout, viewport: EditorViewport, model: RollModel,
                           style: EditorStyle, labelSize: CGFloat) {
        let tokens = style.tokens
        let velocity = layout.velocity
        let pedal = layout.pedal
        let labelColumn = CGRect(x: layout.gutter.minX, y: velocity.minY, width: layout.gutter.width, height: velocity.height + pedal.height)
        context.fill(Path(CGRect(x: 0, y: velocity.minY, width: layout.size.width, height: 0.6)), with: .color(tokens.gridStrong.color))
        context.fill(Path(CGRect(x: 0, y: pedal.minY, width: layout.size.width, height: 0.5)), with: .color(tokens.gridStrong.color))
        context.fill(Path(CGRect(x: 0, y: pedal.maxY, width: layout.size.width, height: 0.5)), with: .color(tokens.grid.color))
        let labelFont = Font.system(size: min(labelSize, 13), weight: .semibold)
        context.draw(Text("Vel").font(labelFont).foregroundStyle(tokens.text.color), at: CGPoint(x: labelColumn.midX, y: velocity.midY))
        context.draw(Text("Ped").font(labelFont).foregroundStyle(tokens.text.color), at: CGPoint(x: labelColumn.midX, y: pedal.midY))

        let base = layout.stemBase
        let scale = layout.stemScale
        var lanes = context
        lanes.clip(to: Path(CGRect(x: velocity.minX, y: velocity.minY, width: velocity.width, height: velocity.height + pedal.height)))
        lanes.fill(Path(CGRect(x: velocity.minX, y: base - 64 * scale, width: velocity.width, height: 0.5)), with: .color(tokens.grid.color))
        lanes.fill(Path(CGRect(x: velocity.minX, y: base, width: velocity.width, height: 0.5)), with: .color(tokens.grid.color))
        let times = viewport.visibleTimes
        let selectedIndex = selection?.index
        model.forEachNote(from: times.lowerBound, to: times.upperBound) { index, note in
            let x = viewport.x(note.onset) + 0.75
            guard x >= velocity.minX - 4, x <= velocity.maxX + 4 else { return }
            let isSelected = index == selectedIndex
            let color = isSelected ? tokens.textStrong.color : style.notes.color(note).color
            let height = CGFloat(note.velocity) * scale
            let stemWidth: CGFloat = isSelected ? 2 : 1.3
            lanes.fill(Path(CGRect(x: x - stemWidth / 2, y: base - height, width: stemWidth, height: height)), with: .color(color))
            let radius: CGFloat = isSelected ? 3.4 : 2.2
            lanes.fill(Path(ellipseIn: CGRect(x: x - radius, y: base - height - radius, width: radius * 2, height: radius * 2)), with: .color(color))
        }
        let pedals = model.pedals
        var index = max(0, model.pedalIndex(at: times.lowerBound) ?? 0)
        let position = viewport.position
        while index < pedals.count, pedals[index].onset < times.upperBound {
            let press = pedals[index]
            index += 1
            guard press.offset >= times.lowerBound else { continue }
            let x0 = viewport.x(press.onset)
            var bar = Path()
            WaterfallDesign.addRoundedRect(&bar, CGRect(x: x0, y: pedal.minY + 6, width: max(2, viewport.x(press.offset) - x0 - 1), height: pedal.height - 12), radius: 3)
            let isDown = press.onset <= position && position < press.offset
            lanes.fill(bar, with: .color(isDown ? tokens.accent.color : tokens.pedal.color))
        }
    }

    /// The ruler: seconds ticks, labelled with the seconds, or with the score's bar numbers (and
    /// a tick at each bar) when the roll draws the bars, so the numbers never cover notes.
    private func drawRuler(in context: inout GraphicsContext, layout: EditorLayout, viewport: EditorViewport, grid: EditorTimeGrid,
                           style: EditorStyle, frame: RollFrame) {
        let tokens = style.tokens
        let ruler = layout.ruler
        context.fill(Path(CGRect(x: 0, y: ruler.minY, width: layout.size.width, height: ruler.height)), with: .color(tokens.gutter.color))
        context.fill(Path(CGRect(x: 0, y: ruler.maxY - 0.5, width: layout.size.width, height: 0.5)), with: .color(tokens.gridStrong.color))
        var rulerContext = context
        rulerContext.clip(to: Path(ruler))
        let times = viewport.visibleTimes
        let bars = frame.bars.flatMap { $0.isEmpty ? nil : $0 }
        // Bar numbers first: the seconds fade out as they fade in, and stay when no bar number is
        // in view (zoomed into a long bar, or past the last bar).
        let barLabels = bars.map { drawBarNumbers($0, in: rulerContext, ruler: ruler, frame: frame, viewport: viewport, style: style) } ?? 0
        var secondsLabels = rulerContext
        secondsLabels.opacity = barLabels == 0 ? 1 : 1 - frame.barsOpacity
        var majors = Path()
        var minors = Path()
        let font = Font.system(size: min(frame.labelSize, 13), weight: .medium, design: .monospaced)
        var tick = Int(((times.lowerBound - 2) / grid.minor).rounded(.up))
        let lastTick = Int((times.upperBound / grid.minor).rounded(.down))
        while tick <= lastTick {
            let time = Double(tick) * grid.minor
            let x = viewport.x(time)
            if tick % grid.ratio == 0 {
                majors.addRect(CGRect(x: x, y: ruler.maxY - 7, width: 0.8, height: 7))
                if time >= 0, secondsLabels.opacity > 0 {
                    secondsLabels.draw(Text(grid.label(time)).font(font).foregroundStyle(tokens.text.color),
                                       at: CGPoint(x: x + 3, y: ruler.minY + 3), anchor: .topLeading)
                }
            } else {
                minors.addRect(CGRect(x: x, y: ruler.maxY - 4, width: 0.5, height: 4))
            }
            tick += 1
        }
        if barLabels > 0 {
            // Beside bar numbers the seconds ticks step back to the grid colour.
            rulerContext.fill(majors, with: .color(tokens.gridStrong.color))
        } else {
            rulerContext.fill(majors, with: .color(tokens.text.color))
        }
        rulerContext.fill(minors, with: .color(tokens.gridStrong.color))
    }

    /// Bar numbers in the ruler, each beside a tick at its bar line; thinned out when bars are
    /// close. Returns how many numbers it drew.
    private func drawBarNumbers(_ bars: ScoreBars, in context: GraphicsContext, ruler: CGRect, frame: RollFrame, viewport: EditorViewport,
                                style: EditorStyle) -> Int {
        let times = viewport.visibleTimes
        let first = bars.firstIndex(endingAfter: times.lowerBound)
        guard first < bars.bars.count else { return 0 }
        var drawn = 0
        var labels = context
        labels.opacity = frame.barsOpacity
        let fontSize = min(max(9, frame.labelSize), 13)
        let stride = RollBarLines.numberStride(barSpacing: CGFloat(RollBarLines.typicalBarLength(bars, near: first)) * viewport.pixelsPerSecond,
                                           minimumSpacing: fontSize * 3.2)
        var ticks = Path()
        bars.forEachBar(from: times.lowerBound - 1, to: times.upperBound) { index, bar in
            // A time signature change is always labelled, however close the bars.
            let signature = bars.showsTimeSignature(at: index)
            guard !bar.isPickup else { return }
            let x = viewport.x(bar.start)
            let numbered = bars.numbered && (signature || RollBarLines.isNumbered(bar, stride: stride))
            ticks.addRect(CGRect(x: x - 0.5, y: numbered ? ruler.minY + 3 : ruler.maxY - 9, width: 1,
                                 height: numbered ? ruler.height - 3 : 9))
            guard numbered else { return }
            labels.draw(RollBarLines.label(bar, showsTimeSignature: signature, size: fontSize)
                .foregroundStyle(style.barNumber), at: CGPoint(x: x + 3, y: ruler.minY + 3), anchor: .topLeading)
            if x + 3 >= ruler.minX, x + 3 < ruler.maxX { drawn += 1 }
        }
        labels.fill(ticks, with: .color(style.barNumber))
        return drawn
    }

    private func drawOverview(in context: inout GraphicsContext, layout: EditorLayout, viewport: EditorViewport, model: RollModel,
                              style: EditorStyle, palette: RollPalette) {
        let tokens = style.tokens
        let rect = layout.overview
        var background = Path()
        WaterfallDesign.addRoundedRect(&background, rect, radius: 6)
        context.fill(background, with: .color(tokens.gutter.color))
        context.stroke(background, with: .color(tokens.grid.color), lineWidth: 0.5)
        let scale = context.environment.displayScale
        let key = OverviewKey(generation: loadedGeneration, size: rect.size, isDark: style.isDark, scale: scale)
        if overviewImage?.key != key {
            overviewImage = Self.renderOverview(model: model, size: rect.size, scale: scale, style: style).map { (key, $0) }
        }
        if let image = overviewImage?.image {
            context.draw(Image(decorative: image, scale: scale), in: rect)
        }
        let overview = EditorOverview(rect: rect, duration: model.duration)
        var frame = Path()
        WaterfallDesign.addRoundedRect(&frame, overview.viewport(viewport.visibleTimes), radius: 3)
        context.fill(frame, with: .color(tokens.viewport.color))
        context.stroke(frame, with: .color(tokens.textStrong.color), lineWidth: 1)
        let x = overview.x(viewport.position)
        context.fill(Path(CGRect(x: x - 0.5, y: rect.minY + 2, width: 1, height: rect.height - 4)), with: .color(tokens.accent.color))
    }

    /// The overview's notes, drawn once per piece, size and appearance into an image.
    private static func renderOverview(model: RollModel, size: CGSize, scale: CGFloat, style: EditorStyle) -> CGImage? {
        guard size.width > 2 * EditorOverview.inset, size.height > 9, model.duration > 0, let keys = model.keyRange else { return nil }
        let format = UIGraphicsImageRendererFormat()
        format.scale = scale
        format.opaque = false
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        let overview = EditorOverview(rect: CGRect(origin: .zero, size: size), duration: model.duration)
        let span = CGFloat(max(1, keys.upperBound - keys.lowerBound + 1))
        let image = renderer.image { rendererContext in
            let cg = rendererContext.cgContext
            for note in model.notes {
                let color = style.notes.color(note)
                cg.setFillColor(red: color.red, green: color.green, blue: color.blue, alpha: color.opacity)
                let x = overview.x(note.onset)
                let width = max(1, overview.x(note.offset) - x)
                let y = 4 + CGFloat(keys.upperBound - note.key) / span * (size.height - 9)
                cg.fill(CGRect(x: x, y: y, width: width, height: 1.3))
            }
        }
        return image.cgImage
    }

    private func drawSelectionChip(in context: inout GraphicsContext, selection: EditorSelection, viewport: EditorViewport,
                                   style: EditorStyle, labelSize: CGFloat) {
        let tokens = style.tokens
        let note = selection.note
        let title = Text(selection.title).font(.system(size: labelSize + 2, weight: .bold)).foregroundStyle(tokens.textStrong.color)
        let details = Text(verbatim: "  " + selection.details).font(.system(size: labelSize + 1, weight: .medium)).foregroundStyle(tokens.text.color)
        let text = Text("\(title)\(details)")
        let resolved = context.resolve(text)
        let textSize = resolved.measure(in: CGSize(width: viewport.roll.width - 40, height: 100))
        let swatch: CGFloat = 8
        let chipSize = CGSize(width: textSize.width + swatch + 26, height: max(28, textSize.height + 10))
        let chip = EditorSelectionChip.frame(size: chipSize, noteRect: viewport.noteRect(note), roll: viewport.roll,
                                             rowHeight: viewport.rowHeight)
        var shape = Path()
        WaterfallDesign.addRoundedRect(&shape, chip, radius: chipSize.height / 2)
        var shadowed = context
        shadowed.addFilter(.shadow(color: style.shadow, radius: 6, y: 2))
        shadowed.fill(shape, with: .color(tokens.gutter.color))
        context.stroke(shape, with: .color(tokens.gridStrong.color), lineWidth: 0.5)
        context.fill(Path(ellipseIn: CGRect(x: chip.minX + 11, y: chip.midY - swatch / 2, width: swatch, height: swatch)),
                     with: .color(style.notes.color(note).color))
        context.draw(resolved, at: CGPoint(x: chip.minX + 11 + swatch + 7, y: chip.midY), anchor: .leading)
    }

    // MARK: Selection

    var selectedNoteIndex: Int? { selection?.index }

    func selectNote(at index: Int) {
        select(index)
    }

    /// Selects the note at `index` (nil clears).
    func select(_ index: Int?) {
        let model = playback.model
        if let index, model.notes.indices.contains(index) {
            selection = EditorSelection(index: index, note: model.notes[index])
        } else {
            selection = nil
        }
        gate.request()
    }

    // MARK: Gestures

    func beginDrag(at point: CGPoint) -> RollDragHandler? {
        guard let layout, viewport != nil else { return nil }
        if layout.overview.insetBy(dx: 0, dy: -6).contains(point) {
            return overviewDrag(from: point)
        }
        if point.y >= layout.ruler.minY, point.y < layout.ruler.maxY, point.x >= layout.gutter.minX {
            // Tap the ruler to jump there; drag it to scrub. (Loops on the ruler come later.)
            return scrubDrag(from: point) { [weak self] location in
                guard let self, let viewport = self.viewport else { return }
                self.playback.seek(to: viewport.time(atX: location.x))
            }
        }
        if layout.gutter.contains(point) {
            return pitchDrag(from: point)
        }
        if layout.roll.contains(point) {
            return rollDrag(from: point)
        }
        if layout.velocity.contains(point) {
            return scrubDrag(from: point) { [weak self] location in
                self?.selectStem(near: location)
            }
        }
        if layout.pedal.contains(point) {
            return scrubDrag(from: point, onTap: nil)
        }
        return nil
    }

    /// Sideways scrubs (flick to coast), up/down pans pitch; a tap selects the note under it.
    private func rollDrag(from point: CGPoint) -> RollDragHandler {
        final class DragState {
            var axis: KeyboardGeometry.Axis?
            var last: CGPoint
            init(_ start: CGPoint) { last = start }
        }
        let state = DragState(point)
        isInteracting = true
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self, let viewport = self.viewport else { return }
                if state.axis == nil, hypot(location.x - point.x, location.y - point.y) > 6 {
                    state.axis = abs(location.x - point.x) >= abs(location.y - point.y) ? .horizontal : .vertical
                    if state.axis == .horizontal { self.playback.beginScrub() }
                }
                switch state.axis {
                case .horizontal:
                    self.playback.scrub(by: -Double((location.x - state.last.x) / viewport.pixelsPerSecond))
                case .vertical:
                    self.panPitch(by: Double((location.y - state.last.y) / viewport.rowHeight))
                case nil:
                    break
                }
                state.last = location
            },
            ended: { [weak self] location, velocity in
                guard let self else { return }
                self.isInteracting = false
                switch state.axis {
                case .horizontal:
                    self.playback.endScrub(velocity: -Double(velocity.dx / self.pixelsPerSecond))
                case .vertical:
                    break
                case nil:
                    guard let viewport = self.viewport else { return }
                    self.select(viewport.hitNote(at: location, in: self.playback.model, selected: self.selection?.index))
                }
            },
            cancelled: { [weak self] in
                guard let self else { return }
                self.isInteracting = false
                if state.axis == .horizontal { self.playback.endScrub() }
            }
        )
    }

    /// The gutter: drag up/down to pan pitch.
    private func pitchDrag(from point: CGPoint) -> RollDragHandler {
        final class DragState {
            var moved = false
            var last: CGPoint
            init(_ start: CGPoint) { last = start }
        }
        let state = DragState(point)
        isInteracting = true
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self, let viewport = self.viewport else { return }
                if !state.moved, abs(location.y - point.y) > 5 { state.moved = true }
                if state.moved { self.panPitch(by: Double((location.y - state.last.y) / viewport.rowHeight)) }
                state.last = location
            },
            ended: { [weak self] _, _ in self?.isInteracting = false },
            cancelled: { [weak self] in self?.isInteracting = false }
        )
    }

    /// Scrubs with the finger (dragging left moves forward), with a coast after a flick.
    private func scrubDrag(from point: CGPoint, onTap: (@MainActor (CGPoint) -> Void)?) -> RollDragHandler {
        final class DragState {
            var started = false
            var last: CGPoint
            init(_ start: CGPoint) { last = start }
        }
        let state = DragState(point)
        isInteracting = true
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self else { return }
                if !state.started, hypot(location.x - point.x, location.y - point.y) > 6 {
                    state.started = true
                    self.playback.beginScrub()
                }
                if state.started {
                    self.playback.scrub(by: -Double((location.x - state.last.x) / self.pixelsPerSecond))
                }
                state.last = location
            },
            ended: { [weak self] location, velocity in
                guard let self else { return }
                self.isInteracting = false
                if state.started {
                    self.playback.endScrub(velocity: -Double(velocity.dx / self.pixelsPerSecond))
                } else {
                    onTap?(location)
                }
            },
            cancelled: { [weak self] in
                guard let self else { return }
                self.isInteracting = false
                if state.started { self.playback.endScrub() }
            }
        )
    }

    /// The overview: the viewport follows the finger (see `EditorOverview.grabOffset`). The jump
    /// waits until the touch is a tap or has moved, so the first finger of a pinch that starts here
    /// does not seek; a cancelled drag puts the position back. The mapping follows the current
    /// layout, so a resize or rotation mid-drag keeps the finger and the music together.
    private func overviewDrag(from point: CGPoint) -> RollDragHandler? {
        guard let layout, let viewport else { return nil }
        let duration = playback.duration
        let startRect = layout.overview
        let offset = EditorOverview.grabOffset(touchTime: EditorOverview(rect: startRect, duration: duration).time(atX: point.x),
                                               visible: viewport.visibleTimes, position: playback.position)
        let origin = playback.position
        final class DragState { var started = false }
        let state = DragState()
        isInteracting = true
        let target: @MainActor (CGFloat) -> Double = { [weak self] x in
            EditorOverview(rect: self?.layout?.overview ?? startRect, duration: duration).time(atX: x) + offset
        }
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self else { return }
                if !state.started, hypot(location.x - point.x, location.y - point.y) > 4 {
                    state.started = true
                    self.playback.beginScrub()
                }
                if state.started { self.playback.scrub(to: target(location.x)) }
            },
            ended: { [weak self] location, _ in
                guard let self else { return }
                self.isInteracting = false
                if state.started {
                    self.playback.scrub(to: target(location.x))
                    self.playback.endScrub()
                } else {
                    self.playback.seek(to: target(location.x))
                }
            },
            cancelled: { [weak self] in
                guard let self else { return }
                self.isInteracting = false
                if state.started {
                    self.playback.scrub(to: origin)
                    self.playback.endScrub()
                }
            }
        )
    }

    /// A tap in the velocity lane selects the note whose stem tip is nearest (see `EditorLayout.hitStem`).
    private func selectStem(near point: CGPoint) {
        guard let viewport, let layout else { return }
        if let best = layout.hitStem(at: point, in: playback.model, viewport: viewport, selected: selection?.index) {
            select(best)
        }
    }

    private func panPitch(by rows: Double) {
        let current = pitch ?? EditorPitchWindow.fitted(to: playback.model.keyRange)
        pitch = current.panned(by: rows)
    }

    func beginPinch(_ pinch: RollPinch) {
        guard let layout else { return }
        isInteracting = true
        let anchor = Double((pinch.anchor.y - layout.roll.minY) / layout.roll.height)
        pinchStart = (pixelsPerSecond, pitch ?? EditorPitchWindow.fitted(to: playback.model.keyRange), anchor)
    }

    func pinch(_ pinch: RollPinch) {
        guard let pinchStart else { return }
        switch pinch.axis {
        case .vertical:
            // Fingers apart vertically: fewer, taller rows around the pinch.
            let scale = max(pinch.scaleY, 0.01)
            pitch = pinchStart.pitch.zoomed(rows: pinchStart.pitch.rows / Double(scale), anchor: pinchStart.anchor)
        case .horizontal, .both:
            pixelsPerSecond = min(max(pinchStart.pixelsPerSecond * pinch.axisScale, EditorViewport.minimumPixelsPerSecond),
                                  EditorViewport.maximumPixelsPerSecond)
        }
    }

    func endPinch() {
        pinchStart = nil
        isInteracting = false
        gate.request()
    }
}
