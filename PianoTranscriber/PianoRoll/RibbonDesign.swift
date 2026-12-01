//
//  RibbonDesign.swift
//  PianoTranscriber
//
//  C · Ribbon: each note drawn as its sound. A stroke as thick as the attack, thinning along the
//  string's (pitch-dependent) decay, with a hairline tail while the pedal sustains it; pedal
//  presses as a soft wash with a pedal line at the bottom; a "now" line (played strokes bright,
//  ringing ones glowing, upcoming muted); a slim keyboard gutter with C labels, middle C and an
//  88-key locator; and a strip on top with the loudness of the whole piece, its score dynamics
//  and pedal marks. Ported from design/piano-roll-prototypes.html.
//
//  Gestures: drag sideways scrubs (flick to coast), pinch zooms time, tap a stroke to see its pitch
//  and dynamic, drag the top strip to jump. (Looping a phrase comes later.)
//

import SwiftUI

// MARK: - Pure geometry

/// The shape of one stroke. Time-independent, so a note's path is built once per zoom level.
enum RibbonStroke {
    /// Full stroke thickness at the attack, from the velocity (1.4 … 12.4 pt).
    static func thickness(velocity: Int) -> CGFloat {
        let x = min(max((Double(velocity) - 10) / 117, 0), 1)
        return CGFloat(1.4 + 11 * pow(x, 1.25))
    }

    /// The stroke's relative half-thickness `elapsed` seconds after the attack: a string's
    /// exponential decay (`RollModel.decayTime`) down to a 22 % floor while the key is held.
    static func envelope(elapsed: Double, key: Int) -> Double {
        0.22 + 0.78 * exp(-max(0, elapsed) / RollModel.decayTime(key: key))
    }

    /// Points along the stroke's top edge, relative to the attack: `x` in points from the onset,
    /// `y` the half-thickness. At least 2, at most 24 segments, about one per 8 pt.
    static func outline(duration: Double, key: Int, halfThickness: CGFloat, pixelsPerSecond: CGFloat) -> [CGPoint] {
        let length = max(1, CGFloat(duration) * pixelsPerSecond)
        let steps = min(24, max(2, Int((length / 8).rounded(.up))))
        return (0...steps).map { step in
            let x = length * CGFloat(step) / CGFloat(steps)
            return CGPoint(x: x, y: halfThickness * CGFloat(envelope(elapsed: Double(x / pixelsPerSecond), key: key)))
        }
    }

    /// The stroke (decaying band plus a round attack) with the attack at the origin.
    static func path(duration: Double, key: Int, halfThickness: CGFloat, pixelsPerSecond: CGFloat) -> Path {
        let points = outline(duration: duration, key: key, halfThickness: halfThickness, pixelsPerSecond: pixelsPerSecond)
        var path = Path()
        path.move(to: CGPoint(x: 0, y: -halfThickness))
        for point in points.dropFirst() { path.addLine(to: CGPoint(x: point.x, y: -point.y)) }
        for point in points.reversed() { path.addLine(to: CGPoint(x: point.x, y: point.y)) }
        path.closeSubpath()
        path.addEllipse(in: CGRect(x: -halfThickness, y: -halfThickness, width: 2 * halfThickness, height: 2 * halfThickness))
        return path
    }
}

/// The top strip: the whole piece across `rect`, 14 pt in from each end.
struct RibbonStrip: Equatable, Sendable {
    static let inset: CGFloat = 14

    var rect: CGRect
    var duration: Double

    private var usableWidth: CGFloat { max(1, rect.width - 2 * Self.inset) }
    /// The contour's baseline and the height of its upper half.
    var middle: CGFloat { rect.minY + rect.height * 0.42 }
    var amplitude: CGFloat { rect.height * 0.28 }

    func x(_ time: Double) -> CGFloat {
        rect.minX + Self.inset + (duration > 0 ? CGFloat(time / duration) : 0) * usableWidth
    }

    func time(atX x: CGFloat) -> Double {
        min(max(Double((x - rect.minX - Self.inset) / usableWidth) * duration, 0), duration)
    }

    /// The loudness contour: above the baseline at full height, mirrored below at 62 %, sampled
    /// every 1.5 pt (each sample the loudest bin it covers).
    func contour(_ loudness: RollLoudness) -> Path {
        var top: [CGPoint] = []
        let step: CGFloat = 1.5
        var x = rect.minX + Self.inset
        let end = rect.maxX - Self.inset + 0.01
        let secondsPerStep = Double(step / usableWidth) * duration
        while x <= end {
            let start = time(atX: x)
            top.append(CGPoint(x: x, y: CGFloat(loudness.maximum(from: start, to: start + secondsPerStep))))
            x += step
        }
        var path = Path()
        path.move(to: CGPoint(x: rect.minX + Self.inset, y: middle))
        for point in top { path.addLine(to: CGPoint(x: point.x, y: middle - point.y * amplitude - 0.75)) }
        for point in top.reversed() { path.addLine(to: CGPoint(x: point.x, y: middle + point.y * amplitude * 0.62 + 0.75)) }
        path.closeSubpath()
        return path
    }
}

/// Where everything sits (canvas coordinates). Essentials stay inside the unobstructed rect.
struct RibbonLayout: Equatable, Sendable {
    static let stripHeight: CGFloat = 60
    static let gutterWidth: CGFloat = 26
    static let nowFraction: CGFloat = 0.4
    /// Room above the highest stroke, and below the lowest for the dynamics and the pedal line.
    static let topPadding: CGFloat = 14
    static let bottomPadding: CGFloat = 40
    /// Semitones get at most this tall (a narrow piece is not blown up).
    static let maximumSemitone: CGFloat = 18

    var size: CGSize
    var content: CGRect
    var strip: CGRect
    var gutter: CGRect
    var roll: CGRect
    var nowX: CGFloat
    /// Pitch range, in semitones (fractional), drawn top to bottom from `highKey`.
    var lowKey: Double
    var highKey: Double
    var semitone: CGFloat

    init(size: CGSize, insets: EdgeInsets, keyRange: ClosedRange<Int>?) {
        self.size = size
        content = CGRect(x: insets.leading, y: insets.top, width: max(1, size.width - insets.leading - insets.trailing),
                         height: max(1, size.height - insets.top - insets.bottom))
        strip = CGRect(x: content.minX, y: content.minY + 4, width: content.width, height: Self.stripHeight)
        let rollX = content.minX + Self.gutterWidth
        roll = CGRect(x: rollX, y: strip.maxY + 2, width: max(1, size.width - rollX), height: max(1, content.maxY - strip.maxY - 2))
        gutter = CGRect(x: content.minX, y: roll.minY, width: Self.gutterWidth, height: roll.height)
        nowX = (rollX + (content.maxX - rollX) * Self.nowFraction).rounded()
        let keys = keyRange ?? 48...72
        var low = Double(keys.lowerBound) - 2
        var high = Double(keys.upperBound) + 2
        let available = max(1, roll.height - Self.topPadding - Self.bottomPadding)
        let minimumSpan = Double(available / Self.maximumSemitone)
        if high - low < minimumSpan {
            let center = (low + high) / 2
            low = center - minimumSpan / 2
            high = center + minimumSpan / 2
        }
        lowKey = low
        highKey = high
        semitone = available / CGFloat(high - low)
    }

    /// Centre line of `key`'s strokes.
    func y(_ key: Int) -> CGFloat { roll.minY + Self.topPadding + CGFloat(highKey - Double(key)) * semitone }

    /// Keys whose rows are inside the pitch range.
    var keys: ClosedRange<Int> {
        let low = max(PianoKeys.lowest, Int(lowKey.rounded(.up)))
        let high = min(PianoKeys.highest, Int(highKey.rounded(.down)))
        return low...max(low, high)
    }

    func x(_ time: Double, position: Double, pixelsPerSecond: CGFloat) -> CGFloat {
        nowX + CGFloat(time - position) * pixelsPerSecond
    }

    func time(atX x: CGFloat, position: Double, pixelsPerSecond: CGFloat) -> Double {
        position + Double((x - nowX) / pixelsPerSecond)
    }

    /// The stroke under a tap: horizontally within its attack circle … the end of its drawn tail
    /// (the pedal-held release, +3 pt), and nearest by pitch within its half-thickness (at least 7 pt).
    func hitStroke(at point: CGPoint, in model: RollModel, position: Double, pixelsPerSecond: CGFloat) -> Int? {
        guard roll.contains(point) else { return nil }
        var best: Int?
        var bestDistance = CGFloat.greatestFiniteMagnitude
        let start = time(atX: point.x - 7, position: position, pixelsPerSecond: pixelsPerSecond)
        let end = time(atX: point.x + 10, position: position, pixelsPerSecond: pixelsPerSecond)
        model.forEachRingingNote(from: start, to: end) { index, note in
            let x0 = x(note.onset, position: position, pixelsPerSecond: pixelsPerSecond)
            // As drawn: the tail extends to the release only where the pedal really holds the string.
            let tailEnd = note.release > note.offset + 0.05 ? note.release : note.offset
            let x1 = max(x0 + 4, x(tailEnd, position: position, pixelsPerSecond: pixelsPerSecond))
            let half = RibbonStroke.thickness(velocity: note.velocity) / 2
            guard point.x >= x0 - half - 3, point.x <= x1 + 3 else { return }
            let distance = abs(point.y - y(note.key))
            if distance <= max(half, 7), distance < bestDistance {
                bestDistance = distance
                best = index
            }
        }
        return best
    }
}

// MARK: - Style

struct RibbonStyle: Sendable {
    let tokens: RollPalette.Ribbon
    let isDark: Bool
    let notes: HandRamps
    /// The dot on the now line (brighter in dark).
    let nowDots: HandRamps
    let background: Gradient
    /// The played part of the loudness contour: treble hand above the baseline, bass below.
    let contour: Gradient
    let pedalFadeIn: Gradient
    let pedalFadeOut: Gradient

    static let light = RibbonStyle(palette: .light)
    static let dark = RibbonStyle(palette: .dark)

    init(palette: RollPalette) {
        let tokens = palette.ribbon
        self.tokens = tokens
        isDark = palette.isDark
        notes = tokens.hands
        nowDots = isDark ? tokens.hands.mixed(with: .white, amount: 0.25) : tokens.hands
        background = Gradient(colors: [tokens.background.color, tokens.background2.color])
        contour = Gradient(stops: [
            .init(color: tokens.hands.right[120].color, location: 0),
            .init(color: tokens.hands.right[70].color, location: 0.5),
            .init(color: tokens.hands.left[60].color, location: 0.62),
            .init(color: tokens.hands.left[110].color, location: 1),
        ])
        let pedal = tokens.pedal
        pedalFadeIn = Gradient(colors: [pedal.withOpacity(pedal.opacity * 0.3).color, pedal.color])
        pedalFadeOut = Gradient(colors: [pedal.color, pedal.withOpacity(pedal.opacity * 0.2).color])
    }

    static func resolve(_ palette: RollPalette) -> RibbonStyle { palette.isDark ? dark : light }
}

// MARK: - Design

@MainActor
@Observable
final class RibbonDesign: RollDesign {
    let id = RollDesignID.ribbon
    private var isInteracting = false
    @ObservationIgnored private let gate = RollAnimationGate()

    @ObservationIgnored private let playback: RollPlayback
    @ObservationIgnored private var pixelsPerSecond: CGFloat = 70
    @ObservationIgnored private(set) var layout: RibbonLayout?
    @ObservationIgnored private var loadedGeneration = -1
    @ObservationIgnored private var pinchStart: CGFloat?
    @ObservationIgnored private var tip: (note: RollNote, start: TimeInterval)?
    // Stroke paths of the notes on screen, built once per note and zoom (see `RibbonStroke`).
    // Two dictionaries swapped every frame keep only what is visible, without reallocating.
    @ObservationIgnored private var strokes: [Int: Path] = [:]
    @ObservationIgnored private var previousStrokes: [Int: Path] = [:]
    @ObservationIgnored private var glows: [Int: Path] = [:]
    @ObservationIgnored private var previousGlows: [Int: Path] = [:]
    @ObservationIgnored private var strokeZoom: CGFloat = 0
    // Per-frame scratch.
    @ObservationIgnored private var visible: [Int] = []
    @ObservationIgnored private var lit = [RollNote?](repeating: nil, count: 128)
    @ObservationIgnored private var sounding: [RollNote] = []
    // The top strip's time-independent drawing.
    @ObservationIgnored private var stripCache: StripCache?
    @ObservationIgnored private var gutterCache: (layout: RibbonLayout, white: Path, black: Path, lines: Path)?

    private struct StripCache {
        var generation: Int
        var rect: CGRect
        var contour: Path
        var pedalMarks: Path
        /// Dynamics thinned to at least 34 pt apart, without repeats.
        var labels: [(x: CGFloat, time: Double, marking: String)]
    }

    static let minimumPixelsPerSecond: CGFloat = 20
    static let maximumPixelsPerSecond: CGFloat = 420
    static let tipDuration: TimeInterval = 1.8

    init(playback: RollPlayback) {
        self.playback = playback
        visible.reserveCapacity(256)
        sounding.reserveCapacity(64)
    }

    var needsAnimationFrames: Bool { gate.isRunning || isInteracting }
    var transportMiddle: RollTransportMiddle { .dynamic }
    var accessorySections: [RollAccessorySection] { [] }

    func chromeStyle(in palette: RollPalette) -> RollChromeStyle {
        RollChromeStyle(accent: palette.ribbon.accent, accentInk: palette.ribbon.accentInk, densityRamp: palette.ribbon.hands.right)
    }

    var accessibilitySummary: String? {
        let model = playback.model
        let position = playback.displayPosition
        var parts: [String] = []
        if let dynamic = model.dynamic(at: position) {
            parts.append(String(localized: "Dynamic \(dynamic.spokenName)"))
        }
        if model.pedalDown(at: position) != nil {
            parts.append(String(localized: "Pedal down"))
        }
        return parts.isEmpty ? nil : parts.joined(separator: ". ")
    }

    // MARK: Drawing

    func draw(in context: inout GraphicsContext, frame: RollFrame) {
        let model = playback.model
        if playback.loadGeneration != loadedGeneration {
            loadedGeneration = playback.loadGeneration
            strokes.removeAll()
            previousStrokes.removeAll()
            glows.removeAll()
            previousGlows.removeAll()
            tip = nil
            stripCache = nil
        }
        let style = RibbonStyle.resolve(frame.palette)
        let tokens = style.tokens
        let layout = RibbonLayout(size: frame.size, insets: frame.occupiedInsets, keyRange: model.keyRange)
        self.layout = layout
        let size = frame.size
        let position = frame.position
        let pps = pixelsPerSecond
        let roll = layout.roll
        let nowX = layout.nowX
        let reduceMotion = frame.reduceMotion
        func x(_ time: Double) -> CGFloat { layout.x(time, position: position, pixelsPerSecond: pps) }
        let startTime = layout.time(atX: roll.minX, position: position, pixelsPerSecond: pps)
        let endTime = layout.time(atX: roll.maxX, position: position, pixelsPerSecond: pps)

        context.fill(Path(CGRect(origin: .zero, size: size)),
                     with: .linearGradient(style.background, startPoint: .zero, endPoint: CGPoint(x: 0, y: size.height)))

        // Black-key rows, octave lines and middle C.
        var rows = Path()
        var octaves = Path()
        var middleC: CGRect?
        for key in layout.keys {
            let y = layout.y(key) - layout.semitone / 2
            if PianoKeys.isBlack(key) { rows.addRect(CGRect(x: roll.minX, y: y, width: roll.width, height: layout.semitone)) }
            if PianoKeys.isC(key) {
                let line = CGRect(x: roll.minX, y: y + layout.semitone - 0.5, width: roll.width, height: key == PianoKeys.middleC ? 1 : 0.6)
                if key == PianoKeys.middleC { middleC = line } else { octaves.addRect(line) }
            }
        }
        context.fill(rows, with: .color(tokens.blackKeyRow.color))
        context.fill(octaves, with: .color(tokens.octaveLine.color))
        if let middleC {
            var accent = context
            accent.opacity = 0.45
            accent.fill(Path(middleC), with: .color(tokens.accent.color))
        }

        // Resonance wash per pedal press, and the pedal line along the bottom.
        let pedals = model.pedals
        let washTop = roll.minY + RibbonLayout.topPadding - 8
        let washHeight = roll.height - RibbonLayout.topPadding - RibbonLayout.bottomPadding + 14
        let base = roll.maxY - 10
        var pedalLine = Path()
        pedalLine.move(to: CGPoint(x: roll.minX, y: base))
        var pedalIndex = max(0, model.pedalIndex(at: startTime) ?? 0)
        while pedalIndex < pedals.count, pedals[pedalIndex].onset < endTime {
            let press = pedals[pedalIndex]
            pedalIndex += 1
            guard press.offset >= startTime else { continue }
            let a = x(press.onset)
            let b = x(press.offset)
            let x0 = max(roll.minX, a)
            let x1 = min(size.width, b)
            if x1 > x0 {
                let fade = min((x1 - x0) / 2, 12)
                context.fill(Path(CGRect(x: x0, y: washTop, width: fade, height: washHeight)),
                             with: .linearGradient(style.pedalFadeIn, startPoint: CGPoint(x: x0, y: 0), endPoint: CGPoint(x: x0 + fade, y: 0)))
                context.fill(Path(CGRect(x: x0 + fade, y: washTop, width: max(0, x1 - x0 - 2 * fade), height: washHeight)),
                             with: .color(tokens.pedal.color))
                context.fill(Path(CGRect(x: x1 - fade, y: washTop, width: fade, height: washHeight)),
                             with: .linearGradient(style.pedalFadeOut, startPoint: CGPoint(x: x1 - fade, y: 0), endPoint: CGPoint(x: x1, y: 0)))
            }
            pedalLine.addLine(to: CGPoint(x: a, y: base))
            pedalLine.addLine(to: CGPoint(x: a + 3, y: base - 6))
            pedalLine.addLine(to: CGPoint(x: max(a + 3, b - 3), y: base - 6))
            pedalLine.addLine(to: CGPoint(x: b, y: base))
        }
        pedalLine.addLine(to: CGPoint(x: size.width, y: base))
        var lineContext = context
        lineContext.clip(to: Path(roll))
        lineContext.stroke(pedalLine, with: .color(tokens.pedalLine.color), lineWidth: 1.4)

        // Score dynamics along the bottom.
        let dynamicFont = Font.system(size: 15, weight: .bold, design: .serif).italic()
        let firstMark = model.firstDynamicIndex(atOrAfter: layout.time(atX: roll.minX - 20, position: position, pixelsPerSecond: pps))
        for mark in model.dynamics[firstMark...] {
            let markX = x(mark.time)
            if markX > size.width { break }
            var markContext = lineContext
            markContext.opacity = mark.time <= position ? 0.75 : 0.35
            markContext.draw(Text(verbatim: mark.dynamic.marking).font(dynamicFont).foregroundStyle(tokens.ink.color),
                             at: CGPoint(x: markX, y: roll.maxY - 20), anchor: .bottomLeading)
        }

        // Strokes: upcoming muted, played full, ringing strings glowing. Paths are cached per
        // note and zoom; held notes are collected before any cull for the gutter and locator.
        if strokeZoom != pps {
            strokeZoom = pps
            strokes.removeAll(keepingCapacity: true)
            glows.removeAll(keepingCapacity: true)
        }
        swap(&strokes, &previousStrokes)
        strokes.removeAll(keepingCapacity: true)
        swap(&glows, &previousGlows)
        glows.removeAll(keepingCapacity: true)
        visible.removeAll(keepingCapacity: true)
        sounding.removeAll(keepingCapacity: true)
        for key in 0..<128 { lit[key] = nil }
        model.forEachRingingNote(from: startTime, to: endTime) { index, note in
            visible.append(index)
        }
        model.forEachNote(from: position, to: position.nextUp) { _, note in
            if note.onset <= position {
                sounding.append(note)
                lit[note.key] = note
            }
        }
        var past = context
        past.clip(to: Path(CGRect(x: roll.minX, y: 0, width: max(0, nowX - roll.minX), height: size.height)))
        var future = context
        future.clip(to: Path(CGRect(x: nowX, y: 0, width: max(0, size.width - nowX), height: size.height)))
        future.opacity = style.isDark ? 0.42 : 0.5
        for index in visible {
            let note = model.notes[index]
            let path = strokePath(index: index, note: note)
            let startX = x(note.onset)
            let y = layout.y(note.key)
            let half = RibbonStroke.thickness(velocity: note.velocity) / 2
            let tailEnd = note.release > note.offset + 0.05 ? x(note.release) : x(note.offset)
            let color = style.notes.color(note).color
            if startX - half < nowX {
                Self.fill(&past, path, at: CGPoint(x: startX, y: y), with: color)
            }
            if tailEnd > nowX {
                Self.fill(&future, path, at: CGPoint(x: startX, y: y), with: color)
            }
            if note.release > note.offset + 0.05 {
                // The hairline tail while the pedal holds the string.
                let width = max(0.7, 2 * half * 0.22 * CGFloat(exp(-note.duration / RollModel.decayTime(key: note.key))))
                let tail = Path(CGRect(x: x(note.offset), y: y - width / 2, width: max(0, tailEnd - x(note.offset)), height: width))
                if x(note.offset) < nowX {
                    past.opacity = 0.35
                    past.fill(tail, with: .color(color))
                    past.opacity = 1
                }
                if tailEnd > nowX {
                    let opacity = future.opacity
                    future.opacity = opacity * 0.35
                    future.fill(tail, with: .color(color))
                    future.opacity = opacity
                }
            }
        }

        // Ringing strings glow behind the now line.
        var glow = past
        if style.isDark { glow.blendMode = .plusLighter }
        let glowStrength = style.isDark ? 0.22 : 0.14
        for index in visible {
            let note = model.notes[index]
            guard note.onset <= position, position < note.release else { continue }
            let energy = exp(-(position - note.onset) / RollModel.decayTime(key: note.key))
            glow.opacity = glowStrength * energy * (0.4 + 0.6 * Double(note.velocity) / 127)
            Self.fill(&glow, glowPath(index: index, note: note), at: CGPoint(x: x(note.onset), y: layout.y(note.key)),
                      with: style.notes.color(note).color)
        }

        // The now line and a dot per ringing string.
        var nowContext = context
        nowContext.opacity = 0.5
        nowContext.fill(Path(CGRect(x: nowX - 0.5, y: roll.minY, width: 1, height: roll.height - RibbonLayout.bottomPadding + 8)),
                        with: .color(tokens.now.color))
        for index in visible {
            let note = model.notes[index]
            guard note.onset <= position, position < note.release else { continue }
            let energy = exp(-(position - note.onset) / RollModel.decayTime(key: note.key))
            let half = RibbonStroke.thickness(velocity: note.velocity) / 2
            let keyDown = position < note.offset
            let radius = max(1.6, half * CGFloat(0.35 + 0.65 * energy) * (keyDown ? 1 : 0.65))
            let y = layout.y(note.key)
            context.fill(Path(ellipseIn: CGRect(x: nowX - radius, y: y - radius, width: 2 * radius, height: 2 * radius)),
                         with: .color(style.nowDots.color(note).color))
            if !reduceMotion {
                let ring = radius + 2 + 5 * CGFloat(1 - energy)
                var ringContext = context
                ringContext.opacity = 0.5 * energy
                ringContext.stroke(Path(ellipseIn: CGRect(x: nowX - ring, y: y - ring, width: 2 * ring, height: 2 * ring)),
                                   with: .color(style.notes.color(note).color), lineWidth: 1)
            }
        }

        drawGutter(in: &context, layout: layout, style: style, labelSize: frame.labelSize)
        drawStrip(in: &context, layout: layout, model: model, position: position, style: style)
        let tipVisible = drawTip(in: &context, layout: layout, position: position, style: style, time: frame.time, reduceMotion: reduceMotion)
        gate.publish(tipVisible)
    }

    private func strokePath(index: Int, note: RollNote) -> Path {
        if let path = previousStrokes[index] {
            strokes[index] = path
            return path
        }
        let path = RibbonStroke.path(duration: note.duration, key: note.key,
                                     halfThickness: RibbonStroke.thickness(velocity: note.velocity) / 2, pixelsPerSecond: pixelsPerSecond)
        strokes[index] = path
        return path
    }

    private func glowPath(index: Int, note: RollNote) -> Path {
        if let path = previousGlows[index] ?? glows[index] {
            glows[index] = path
            return path
        }
        let path = RibbonStroke.path(duration: note.duration, key: note.key,
                                     halfThickness: RibbonStroke.thickness(velocity: note.velocity) * 1.1 + 3, pixelsPerSecond: pixelsPerSecond)
        glows[index] = path
        return path
    }

    /// Fills a cached path at `origin` without copying it (translate, fill, translate back).
    private static func fill(_ context: inout GraphicsContext, _ path: Path, at origin: CGPoint, with color: Color) {
        context.translateBy(x: origin.x, y: origin.y)
        context.fill(path, with: .color(color))
        context.translateBy(x: -origin.x, y: -origin.y)
    }

    private func drawGutter(in context: inout GraphicsContext, layout: RibbonLayout, style: RibbonStyle, labelSize: CGFloat) {
        let tokens = style.tokens
        let gutter = layout.gutter
        context.fill(Path(CGRect(x: 0, y: gutter.minY, width: gutter.maxX, height: layout.size.height - gutter.minY)),
                     with: .color(tokens.background2.color))
        let keyX = gutter.minX + 9
        let keyWidth = gutter.maxX - keyX
        let semitone = layout.semitone
        let keys = layout.keys
        if gutterCache?.layout != layout {
            var black = Path()
            var lines = Path()
            for key in keys {
                let y = layout.y(key) - semitone / 2
                if PianoKeys.isBlack(key) { black.addRect(CGRect(x: keyX, y: y + 0.3, width: keyWidth * 0.6, height: max(0.3, semitone - 0.6))) }
                if key % 12 == 0 || key % 12 == 5 { lines.addRect(CGRect(x: keyX, y: y + semitone - 0.5, width: keyWidth, height: 0.5)) }
            }
            let white = Path(CGRect(x: keyX, y: layout.y(keys.upperBound) - semitone / 2, width: keyWidth,
                                    height: CGFloat(keys.upperBound - keys.lowerBound + 1) * semitone))
            gutterCache = (layout, white, black, lines)
        }
        if let gutterCache {
            context.fill(gutterCache.white, with: .color(tokens.whiteKey.color))
            context.fill(gutterCache.black, with: .color(tokens.blackKey.color))
        }
        for key in keys {
            guard let note = lit[key] else { continue }
            let y = layout.y(key) - semitone / 2
            context.fill(Path(CGRect(x: keyX, y: y, width: PianoKeys.isBlack(key) ? keyWidth * 0.6 : keyWidth, height: semitone)),
                         with: .color(style.notes.color(note).color))
        }
        if let gutterCache { context.fill(gutterCache.lines, with: .color(tokens.octaveLine.color)) }

        // 88-key locator at the outer edge, framing the piece's range; held keys marked.
        let locatorTop = gutter.minY + 8
        let locatorHeight = max(1, gutter.height - 16)
        let keyHeight = locatorHeight / 88
        func locatorY(_ key: Double) -> CGFloat { locatorTop + CGFloat(Double(PianoKeys.highest) + 0.5 - key) * keyHeight }
        let stripX = gutter.minX + 2.5
        context.fill(Path(CGRect(x: stripX, y: locatorTop, width: 4, height: locatorHeight)), with: .color(tokens.whiteKey.color))
        var black = Path()
        for key in PianoKeys.range where PianoKeys.isBlack(key) {
            black.addRect(CGRect(x: stripX, y: locatorY(Double(key) + 0.5), width: 2.6, height: keyHeight))
        }
        context.fill(black, with: .color(tokens.blackKey.color))
        for note in sounding {
            context.fill(Path(CGRect(x: stripX, y: locatorY(Double(note.key) + 0.5), width: 4, height: max(1, keyHeight))),
                         with: .color(style.notes.color(note).color))
        }
        context.fill(Path(CGRect(x: stripX - 1, y: locatorY(Double(PianoKeys.middleC) + 0.5), width: 6, height: max(1.2, keyHeight))),
                     with: .color(tokens.accent.color))
        var frame = Path()
        WaterfallDesign.addRoundedRect(&frame, CGRect(x: stripX - 1.5, y: locatorY(Double(keys.upperBound) + 0.5) - 1, width: 7,
                                                      height: CGFloat(keys.upperBound - keys.lowerBound + 1) * keyHeight + 2), radius: 2)
        context.stroke(frame, with: .color(tokens.accent.color), lineWidth: 1.2)

        // C labels just right of the gutter; middle C in the accent.
        let stride = OctaveLabels.stride(octaveExtent: semitone * 12, labelExtent: OctaveLabels.defaultLabelExtent * labelSize / 11)
        for key in keys where OctaveLabels.isLabelled(key, stride: stride) {
            let isMiddleC = key == PianoKeys.middleC
            var labelContext = context
            labelContext.opacity = isMiddleC ? 1 : 0.5
            labelContext.draw(Text(PianoKeys.name(key))
                                .font(.system(size: labelSize, weight: isMiddleC ? .bold : .semibold))
                                .foregroundStyle(isMiddleC ? tokens.accent.color : tokens.ink.color),
                              at: CGPoint(x: gutter.maxX + 4, y: layout.y(key)), anchor: .leading)
        }
    }

    private func drawStrip(in context: inout GraphicsContext, layout: RibbonLayout, model: RollModel, position: Double, style: RibbonStyle) {
        let tokens = style.tokens
        let strip = RibbonStrip(rect: layout.strip, duration: model.duration)
        if stripCache?.generation != loadedGeneration || stripCache?.rect != layout.strip {
            var pedalMarks = Path()
            for press in model.pedals {
                let x0 = strip.x(press.onset)
                pedalMarks.addRect(CGRect(x: x0, y: strip.middle + strip.amplitude * 0.62 + 5, width: max(0.7, strip.x(press.offset) - x0 - 0.6), height: 1.5))
            }
            var labels: [(x: CGFloat, time: Double, marking: String)] = []
            var lastX = -CGFloat.greatestFiniteMagnitude
            var lastMarking = ""
            for mark in model.dynamics {
                let markX = strip.x(mark.time)
                let marking = mark.dynamic.marking
                guard markX - lastX >= 34, marking != lastMarking else { continue }
                labels.append((min(max(markX, layout.strip.minX + 10), layout.strip.maxX - 10), mark.time, marking))
                lastX = markX
                lastMarking = marking
            }
            stripCache = StripCache(generation: loadedGeneration, rect: layout.strip, contour: strip.contour(model.loudness),
                                    pedalMarks: pedalMarks, labels: labels)
        }
        guard let cache = stripCache else { return }
        let rect = layout.strip
        context.fill(Path(CGRect(x: rect.minX + 6, y: rect.maxY + 1, width: rect.width - 12, height: 0.5)), with: .color(tokens.octaveLine.color))
        context.fill(cache.contour, with: .color(tokens.contourDim.color))
        let nowX = strip.x(position)
        var played = context
        played.clip(to: Path(CGRect(x: rect.minX, y: rect.minY, width: max(0, nowX - rect.minX), height: rect.height)))
        played.fill(cache.contour, with: .linearGradient(style.contour, startPoint: CGPoint(x: 0, y: strip.middle - strip.amplitude),
                                                         endPoint: CGPoint(x: 0, y: strip.middle + strip.amplitude * 0.62)))
        context.fill(cache.pedalMarks, with: .color(tokens.pedalLine.color))
        let font = Font.system(size: 12, weight: .bold, design: .serif).italic()
        for label in cache.labels {
            var labelContext = context
            labelContext.opacity = label.time <= position ? 0.8 : 0.4
            labelContext.draw(Text(verbatim: label.marking).font(font).foregroundStyle(tokens.ink.color),
                              at: CGPoint(x: label.x, y: rect.maxY - 3), anchor: .bottom)
        }
        context.fill(Path(CGRect(x: nowX - 0.75, y: rect.minY + 3, width: 1.5, height: rect.height - 20)), with: .color(tokens.now.color))
        context.fill(Path(ellipseIn: CGRect(x: nowX - 3.5, y: strip.middle - 3.5, width: 7, height: 7)), with: .color(tokens.now.color))
    }

    /// The label of a tapped stroke, fading after `tipDuration`. Returns whether it is showing.
    private func drawTip(in context: inout GraphicsContext, layout: RibbonLayout, position: Double, style: RibbonStyle,
                         time: TimeInterval, reduceMotion: Bool) -> Bool {
        guard let tip else { return false }
        let age = time - tip.start
        guard age <= Self.tipDuration else {
            self.tip = nil
            return false
        }
        let tokens = style.tokens
        let note = tip.note
        let text = "\(PianoKeys.name(note.key)) · \(RollDynamic(velocity: note.velocity).marking) · vel \(note.velocity)"
        let resolved = context.resolve(Text(verbatim: text).font(.system(size: 12, weight: .semibold)).foregroundStyle(tokens.ink.color))
        let textSize = resolved.measure(in: CGSize(width: 300, height: 40))
        let width = textSize.width + 16
        let roll = layout.roll
        let noteX = layout.x(note.onset, position: position, pixelsPerSecond: pixelsPerSecond)
        let origin = CGPoint(x: min(max(noteX - width / 2, roll.minX + 4), roll.maxX - width - 4),
                             y: min(max(layout.y(note.key) - 32, roll.minY + 6), roll.maxY - 60))
        var tipContext = context
        tipContext.opacity = reduceMotion ? 1 : min(max((Self.tipDuration - age) / 0.3, 0), 1)
        var shape = Path()
        WaterfallDesign.addRoundedRect(&shape, CGRect(x: origin.x, y: origin.y, width: width, height: 22), radius: 11)
        tipContext.fill(shape, with: .color(tokens.labelBackground.color))
        tipContext.stroke(shape, with: .color(style.notes.color(note).color), lineWidth: 1)
        tipContext.draw(resolved, at: CGPoint(x: origin.x + 8, y: origin.y + 11), anchor: .leading)
        return true
    }

    // MARK: Gestures

    func beginDrag(at point: CGPoint) -> RollDragHandler? {
        guard let layout else { return nil }
        if layout.strip.insetBy(dx: 0, dy: -4).contains(point) {
            return stripDrag(from: point, layout: layout)
        }
        guard point.y >= layout.roll.minY, point.y <= layout.roll.maxY else { return nil }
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
                    self.tapStroke(at: location)
                }
            },
            cancelled: { [weak self] in
                guard let self else { return }
                self.isInteracting = false
                if state.started { self.playback.endScrub() }
            }
        )
    }

    /// The top strip: touch to jump, drag to scrub through the whole piece. The jump waits until
    /// the touch is a tap or has moved, so the first finger of a pinch that starts here does not
    /// seek; a cancelled drag puts the position back. The mapping follows the current layout.
    private func stripDrag(from point: CGPoint, layout: RibbonLayout) -> RollDragHandler {
        let duration = playback.duration
        let startRect = layout.strip
        let origin = playback.position
        final class DragState { var started = false }
        let state = DragState()
        isInteracting = true
        let target: @MainActor (CGFloat) -> Double = { [weak self] x in
            RibbonStrip(rect: self?.layout?.strip ?? startRect, duration: duration).time(atX: x)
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

    private func tapStroke(at point: CGPoint) {
        guard let layout else { return }
        let model = playback.model
        guard let index = layout.hitStroke(at: point, in: model, position: playback.position, pixelsPerSecond: pixelsPerSecond) else { return }
        let note = model.notes[index]
        tip = (note, Date.timeIntervalSinceReferenceDate)
        gate.request()
    }

    func beginPinch(_ pinch: RollPinch) {
        isInteracting = true
        pinchStart = pixelsPerSecond
    }

    func pinch(_ pinch: RollPinch) {
        guard let pinchStart else { return }
        pixelsPerSecond = min(max(pinchStart * pinch.axisScale, Self.minimumPixelsPerSecond), Self.maximumPixelsPerSecond)
    }

    func endPinch() {
        pinchStart = nil
        isInteracting = false
        gate.request()
    }
}
