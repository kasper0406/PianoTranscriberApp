//
//  WaterfallDesign.swift
//  PianoTranscriber
//
//  A · Waterfall: notes fall onto a real keyboard (bass left, treble right). Velocity is
//  brightness, two related hues hint at the hands, keys depress and glow, an impact bloom marks
//  each attack, the pedal lights the bar above the keys, and the keyboard zooms to the passage
//  with an 88-key locator below it. Ported from design/piano-roll-prototypes.html.
//
//  Layout: keys sit as low as the bottom allows, with the locator as a hairline strip under
//  them; in landscape the keys and lanes run edge to edge, with dimmed context keys in the
//  side margins around the fitted, interactive range.
//
//  Gestures: drag up/down scrubs (flick to coast), drag sideways pans the register, pinch zooms
//  the key range, drag the locator to move.
//

import SwiftUI

/// The Waterfall's colours and gradients for one appearance, derived once from `RollPalette`.
struct WaterfallStyle: Sendable {
    let tokens: RollPalette.Waterfall
    let isDark: Bool
    let notes: HandRamps
    /// Notes whose key is down: darker (light) or brighter (dark).
    let soundingNotes: HandRamps
    /// Per hand and velocity: the glow above a held key.
    let glow: [[Gradient]]
    /// Per hand and velocity: the impact bloom (scaled by the context's opacity as it fades).
    let bloom: [[Gradient]]
    let background: Gradient
    let whiteKey: Gradient
    let blackKey: Gradient
    let pedalHaze: Gradient
    /// The score's bar lines, beat lines and bar numbers: faint, under the notes.
    let barLine: Color
    let beatLine: Color
    let barNumber: Color

    static let light = WaterfallStyle(palette: .light)
    static let dark = WaterfallStyle(palette: .dark)

    init(palette: RollPalette) {
        let tokens = palette.waterfall
        let dark = palette.isDark
        self.tokens = tokens
        isDark = dark
        notes = tokens.hands
        soundingNotes = tokens.hands.mixed(with: dark ? .white : .black, amount: dark ? 0.3 : 0.12)
        let glowAlpha = dark ? 0.4 : 0.28
        let ramps = [tokens.hands.left, tokens.hands.right]
        glow = ramps.map { ramp in
            (0..<128).map { velocity in
                let color = ramp[velocity]
                return Gradient(colors: [color.withOpacity(0).color, color.withOpacity(glowAlpha * Double(velocity) / 127).color])
            }
        }
        bloom = ramps.map { ramp in
            (0..<128).map { velocity in
                let color = ramp[velocity]
                return Gradient(stops: [
                    .init(color: color.mixed(with: .white, amount: dark ? 0.55 : 0.2).color, location: 0),
                    .init(color: color.withOpacity(0.55).color, location: 0.45),
                    .init(color: color.withOpacity(0).color, location: 1),
                ])
            }
        }
        background = Gradient(colors: [tokens.background.color, tokens.background2.color])
        whiteKey = Gradient(colors: [tokens.whiteKey.color, tokens.whiteKey2.color])
        blackKey = Gradient(colors: [tokens.blackKey.color, tokens.blackKey2.color])
        pedalHaze = Gradient(colors: [tokens.pedal.withOpacity(0).color, tokens.pedal.withOpacity(dark ? 0.22 : 0.16).color])
        barLine = tokens.octaveLine.withOpacity(0.2).color
        beatLine = tokens.secondLine.withOpacity(tokens.secondLine.opacity * 1.6).color
        barNumber = tokens.octaveLine.withOpacity(dark ? 0.8 : 0.75).color
    }

    static func resolve(_ palette: RollPalette) -> WaterfallStyle {
        palette.isDark ? dark : light
    }
}

/// Where everything sits in the last frame drawn (used for hit testing).
struct WaterfallLayout: Equatable {
    /// Height of the 88-key locator: a hairline strip just under the keys.
    static let locatorHeight: CGFloat = 4
    /// Its height while it is being dragged (it grows up over the keys' bottom edge).
    static let expandedLocatorHeight: CGFloat = 16
    /// Between the keys and the locator.
    static let locatorGap: CGFloat = 3
    /// Between the locator and floating bottom chrome (the transport capsule).
    static let chromeSpacing: CGFloat = 8
    /// A bottom inset taller than this holds floating chrome (the transport capsule); a shorter
    /// one is just the home indicator, which the locator may sit in.
    static let chromeInsetThreshold: CGFloat = 44

    var size: CGSize
    /// Inside the side safe areas: the fitted, interactive key range.
    var content: CGRect
    /// Where falling notes meet the keys.
    var top: CGFloat
    var keyboardHeight: CGFloat
    var keyboardBottom: CGFloat
    /// The locator strip at rest.
    var locator: KeyLocator
    /// Where a touch moves the locator (the strip and the keys' bottom edge above it).
    var locatorTouchArea: CGRect
    /// The fitted range across `content`; keys continue beyond it into the side margins.
    var keyboard: KeyboardGeometry
    var pixelsPerSecond: CGFloat

    /// Seconds of upcoming music on screen.
    var lookahead: Double { Double(top / pixelsPerSecond) }

    init(size: CGSize, insets: EdgeInsets, labelSize: CGFloat, visibleRange: ClosedRange<Double>) {
        self.size = size
        content = CGRect(x: insets.leading, y: 0, width: max(1, size.width - insets.leading - insets.trailing), height: size.height)
        let available = max(0, size.height - insets.top - insets.bottom)
        keyboardHeight = max(min(max(available * 0.14, 62), 92).rounded(), (labelSize * 2 + 36).rounded())
        keyboardBottom = Self.keyboardBottom(height: size.height, bottomInset: insets.bottom)
        // The notes fall from the very top, also behind the top chrome. Portrait shows ~4.5 s at
        // 150 pt/s; a short landscape fall slows the notes a little so a couple of seconds stay
        // visible below the top chrome.
        top = max(insets.top + 40, keyboardBottom - keyboardHeight)
        keyboardHeight = keyboardBottom - top
        pixelsPerSecond = min(max((top - insets.top) / 3, 90), 150)
        let stripY = keyboardBottom + Self.locatorGap
        locator = KeyLocator(axis: .horizontal,
                             rect: CGRect(x: content.minX + 14, y: stripY, width: max(1, content.width - 28), height: Self.locatorHeight))
        locatorTouchArea = CGRect(x: content.minX, y: keyboardBottom - 12, width: content.width,
                                  height: min(size.height, stripY + Self.locatorHeight + 14) - (keyboardBottom - 12))
        keyboard = KeyboardGeometry(axis: .horizontal, visibleRange: visibleRange, origin: content.minX, length: content.width)
    }

    /// The keys sit as low as the bottom allows: above floating chrome with the locator and
    /// normal spacing between, or right on the home indicator with the locator inside its inset.
    static func keyboardBottom(height: CGFloat, bottomInset: CGFloat) -> CGFloat {
        let locatorBand = locatorGap + locatorHeight
        if bottomInset > chromeInsetThreshold {
            return height - bottomInset - locatorBand - chromeSpacing
        }
        if bottomInset >= locatorBand + 4 {
            return height - bottomInset
        }
        return height - locatorBand - 4
    }

    /// The keys drawn across the whole width: the fitted range plus context keys in the side
    /// margins (clamped to the 88 keys).
    var drawnKeys: ClosedRange<Int> {
        let left = max(0, keyboard.whiteCoordinate(at: 0))
        let right = min(Double(PianoKeys.whiteKeyCount), keyboard.whiteCoordinate(at: size.width))
        return KeyboardGeometry(axis: .horizontal, visibleRange: left...max(left + 0.01, right), origin: 0, length: size.width).visibleKeys
    }

    /// The narrowest passage fit: about 27 pt per white key at most, so a wide (landscape)
    /// screen shows more keys rather than giant ones.
    static func minimumSpan(contentWidth: CGFloat) -> Double {
        max(15, Double(contentWidth / 27))
    }
}

@MainActor
@Observable
final class WaterfallDesign: RollDesign {
    let id = RollDesignID.waterfall
    /// The key range mode shown in the ••• menu (`manual` after a pinch or pan).
    private(set) var rangeMode: KeyRangeMode = .passage
    private var isAnimating = true
    private var isInteracting = false

    @ObservationIgnored private let playback: RollPlayback
    @ObservationIgnored private var fitter = KeyRangeFitter()
    @ObservationIgnored private(set) var layout: WaterfallLayout?
    @ObservationIgnored private var lastFrameTime: TimeInterval?
    @ObservationIgnored private var lastSize: CGSize = .zero
    @ObservationIgnored private var loadedGeneration = -1
    @ObservationIgnored private var pinchStart: (range: ClosedRange<Double>, fraction: Double)?
    @ObservationIgnored private var pendingAnimating: Bool?
    /// The locator is being dragged; it grows to `expandedLocatorHeight` meanwhile.
    @ObservationIgnored private var isDraggingLocator = false
    /// 0 at rest … 1 fully expanded.
    @ObservationIgnored private var locatorExpansion = 0.0
    // Per-frame scratch, reused so drawing does not allocate.
    @ObservationIgnored private var keyDepth = [Double](repeating: 0, count: 128)
    @ObservationIgnored private var keyVelocity = [Int](repeating: 0, count: 128)
    @ObservationIgnored private var keyHand = [RollHand](repeating: .right, count: 128)
    @ObservationIgnored private var sounding: [RollNote] = []
    @ObservationIgnored private var locatorPaths: (rect: CGRect, white: Path, black: Path)?


    init(playback: RollPlayback) {
        self.playback = playback
        sounding.reserveCapacity(64)
    }

    var needsAnimationFrames: Bool { isAnimating || isInteracting }
    var transportMiddle: RollTransportMiddle { .scrubber }

    func chromeStyle(in palette: RollPalette) -> RollChromeStyle {
        RollChromeStyle(accent: palette.waterfall.accent, accentInk: palette.waterfall.accentInk,
                        densityRamp: palette.waterfall.hands.right)
    }

    var accessorySections: [RollAccessorySection] {
        [RollAccessorySection(
            id: "keys",
            title: "Keys",
            options: [
                .init(id: KeyRangeMode.passage.rawValue, title: "Passage"),
                .init(id: KeyRangeMode.piece.rawValue, title: "Whole Piece"),
                .init(id: KeyRangeMode.all.rawValue, title: "All 88"),
            ],
            selectedID: rangeMode == .manual ? nil : rangeMode.rawValue,
            select: { [weak self] id in self?.setRangeMode(KeyRangeMode(rawValue: id) ?? .passage) }
        )]
    }

    var accessibilitySummary: String? {
        let range = fitter.visibleRange
        let first = Int(range.lowerBound.rounded(.up))
        let last = Int(range.upperBound.rounded(.down)) - 1
        guard first <= last, PianoKeys.whiteKeys.indices.contains(first), PianoKeys.whiteKeys.indices.contains(last) else { return nil }
        return String(localized: "Keys \(PianoKeys.name(PianoKeys.whiteKeys[first])) to \(PianoKeys.name(PianoKeys.whiteKeys[last]))")
    }

    func setRangeMode(_ mode: KeyRangeMode) {
        fitter.setMode(mode)
        rangeMode = mode
        requestAnimation()
    }

    // MARK: - Drawing

    func draw(in context: inout GraphicsContext, frame: RollFrame) {
        let model = playback.model
        if playback.loadGeneration != loadedGeneration {
            loadedGeneration = playback.loadGeneration
            fitter.reset()
        }
        let style = WaterfallStyle.resolve(frame.palette)
        let tokens = style.tokens
        let position = frame.position
        let reduceMotion = frame.reduceMotion
        let deltaTime = lastFrameTime.map { min(0.1, max(0, frame.time - $0)) } ?? 0
        lastFrameTime = frame.time
        if frame.size != lastSize {
            // Rotation / resize: fit to the new width at once rather than waiting out the shrink delay.
            lastSize = frame.size
            fitter.retarget()
        }

        let width = frame.size.width
        let height = frame.size.height
        let content = frame.contentRect
        // The fit needs the lookahead, which depends only on the vertical metrics.
        let provisional = WaterfallLayout(size: frame.size, insets: frame.occupiedInsets, labelSize: frame.labelSize,
                                          visibleRange: fitter.visibleRange)
        fitter.update(position: position, deltaTime: deltaTime, lookahead: provisional.lookahead, model: model,
                      minimumSpan: WaterfallLayout.minimumSpan(contentWidth: content.width), reduceMotion: reduceMotion)
        var current = provisional
        current.keyboard = KeyboardGeometry(axis: .horizontal, visibleRange: fitter.visibleRange, origin: content.minX, length: content.width)
        layout = current
        let top = current.top
        let keyboardHeight = current.keyboardHeight
        let keyboardBottom = current.keyboardBottom
        let pixelsPerSecond = current.pixelsPerSecond
        let keyboard = current.keyboard
        let keyWidth = keyboard.whiteKeyExtent
        // Keys, lanes and notes run edge to edge; the side margins (notch / Dynamic Island in
        // landscape) show context keys, dimmed, around the fitted range.
        let drawnKeys = current.drawnKeys
        let topTime = position + current.lookahead
        func y(_ time: Double) -> CGFloat { top - CGFloat(time - position) * pixelsPerSecond }

        // Background, black-key lanes, octave lines and one line per second, behind the notes.
        context.fill(Path(CGRect(x: 0, y: 0, width: width, height: top)),
                     with: .linearGradient(style.background, startPoint: .zero, endPoint: CGPoint(x: 0, y: top)))
        // Below the keys the roll's own background continues to the bottom edge.
        context.fill(Path(CGRect(x: 0, y: keyboardBottom, width: width, height: max(0, height - keyboardBottom))),
                     with: .color(tokens.background2.color))
        var lanes = Path()
        var octaves = Path()
        var middleCLine: CGFloat?
        for key in drawnKeys {
            if PianoKeys.isBlack(key) {
                let laneWidth = keyWidth * 0.6
                lanes.addRect(CGRect(x: keyboard.center(of: key) - laneWidth / 2, y: 0, width: laneWidth, height: top))
            } else if PianoKeys.isC(key) {
                let x = keyboard.position(ofWhiteCoordinate: PianoKeys.whiteCenter(key) - 0.5)
                if key == PianoKeys.middleC {
                    middleCLine = x
                } else {
                    octaves.addRect(CGRect(x: x - 0.25, y: 0, width: 0.5, height: top))
                }
            }
        }
        context.fill(lanes, with: .color(tokens.blackKeyLane.color))
        context.fill(octaves, with: .color(tokens.octaveLine.color))
        if let middleCLine {
            var accentContext = context
            accentContext.opacity = 0.4
            accentContext.fill(Path(CGRect(x: middleCLine - 0.5, y: 0, width: 1, height: top)), with: .color(tokens.accent.color))
        }
        if let bars = frame.bars, !bars.isEmpty {
            // The score's bars replace the one-per-second lines.
            drawBars(bars, in: &context, frame: frame, current: current, topTime: topTime, style: style)
        } else {
            var seconds = Path()
            var second = position.rounded(.up)
            while second < topTime {
                seconds.addRect(CGRect(x: 0, y: y(second), width: width, height: 0.5))
                second += 1
            }
            context.fill(seconds, with: .color(tokens.secondLine.color))
        }

        // Upcoming pedal presses run down both edges of the fitted range.
        let pedals = model.pedals
        var rails = Path()
        var pedalIndex = model.pedalIndex(at: position) ?? 0
        while pedalIndex < pedals.count, pedals[pedalIndex].onset < topTime {
            let pedal = pedals[pedalIndex]
            pedalIndex += 1
            guard pedal.offset > position else { continue }
            let y0 = y(max(pedal.onset, position))
            let y1 = max(0, y(pedal.offset))
            let railHeight = max(1.5, y0 - y1 - 2)
            Self.addRoundedRect(&rails, CGRect(x: content.minX + 2.5, y: y1 + 1, width: 3, height: railHeight), radius: 1.5)
            Self.addRoundedRect(&rails, CGRect(x: content.maxX - 5.5, y: y1 + 1, width: 3, height: railHeight), radius: 1.5)
        }
        var railContext = context
        railContext.opacity = 0.8
        railContext.fill(rails, with: .color(tokens.pedal.color))

        // Notes that end at the key release: a faint, narrow tail above the note while the pedal
        // keeps the string sounding (up to `RollNote.release`), so a pedalled passage reads as
        // held rather than as a row of short notes.
        if model.noteEnd == .keyRelease {
            var tails = context
            tails.opacity = Self.pedalTailOpacity
            model.forEachRingingNote(from: position, to: topTime) { _, note in
                guard note.isHeldByPedal, note.release > position else { return }
                let center = keyboard.center(of: note.key)
                let noteWidth = max(3, (PianoKeys.isBlack(note.key) ? keyWidth * 0.6 : keyWidth * 0.86) - 1)
                guard center + noteWidth >= 0, center - noteWidth <= width else { return }
                let tailWidth = max(1.5, noteWidth * 0.3)
                let bottom = y(max(note.offset, position))
                let tailTop = y(note.release)
                tails.fill(Path(CGRect(x: center - tailWidth / 2, y: tailTop, width: tailWidth, height: max(0, bottom - tailTop))),
                           with: .color(style.notes.color(note).color))
            }
        }

        // Notes. Held notes are collected before the horizontal cull, so a key held off screen
        // still shows on the locator.
        for key in 0..<128 { keyDepth[key] = 0 }
        sounding.removeAll(keepingCapacity: true)
        model.forEachNote(from: position, to: topTime) { _, note in
            let isDown = note.onset <= position
            if isDown {
                sounding.append(note)
                let depth = reduceMotion ? 1 : min(max((position - note.onset) / 0.035, 0), 1)
                if depth >= keyDepth[note.key] {
                    keyDepth[note.key] = depth
                    keyVelocity[note.key] = note.velocity
                    keyHand[note.key] = note.hand
                }
            }
            let isBlack = PianoKeys.isBlack(note.key)
            let center = keyboard.center(of: note.key)
            let noteWidth = max(3, (isBlack ? keyWidth * 0.6 : keyWidth * 0.86) - 1)
            guard center + noteWidth >= 0, center - noteWidth <= width else { return }
            let bottom = y(max(note.onset, position))
            let noteTop = y(note.offset)
            var path = Path()
            Self.addRoundedRect(&path, CGRect(x: center - noteWidth / 2, y: noteTop, width: noteWidth, height: max(2.5, bottom - noteTop)),
                                radius: min(4, noteWidth * 0.35))
            context.fill(path, with: .color((isDown ? style.soundingNotes : style.notes).color(note).color))
        }

        // Pedal haze above the keys while the pedal is down.
        var pedalLevel = 0.0
        if let pedal = model.pedalDown(at: position) {
            pedalLevel = reduceMotion ? 1 : min(max((position - pedal.onset) / 0.05, 0), 1)
        } else if !reduceMotion, let index = model.pedalIndex(at: position) {
            pedalLevel = min(max(1 - (position - pedals[index].offset) / 0.25, 0), 1)
        }
        if pedalLevel > 0 {
            var hazeContext = context
            hazeContext.opacity = pedalLevel
            hazeContext.fill(Path(CGRect(x: 0, y: top - 80, width: width, height: 80)),
                             with: .linearGradient(style.pedalHaze, startPoint: CGPoint(x: 0, y: top - 80), endPoint: CGPoint(x: 0, y: top)))
        }

        // Glow above held keys, and the bloom of each attack (not with Reduce Motion).
        var glowContext = context
        if style.isDark { glowContext.blendMode = .plusLighter }
        for note in sounding {
            let velocityFraction = Double(note.velocity) / 127
            let center = keyboard.center(of: note.key)
            let glowWidth = max(3, PianoKeys.isBlack(note.key) ? keyWidth * 0.6 : keyWidth * 0.86)
            guard center + glowWidth >= 0, center - glowWidth <= width else { continue }
            let glowHeight = 22 + 44 * velocityFraction
            glowContext.fill(Path(CGRect(x: center - glowWidth * 0.9, y: top - glowHeight, width: glowWidth * 1.8, height: glowHeight)),
                             with: .linearGradient(style.glow[note.hand.rawValue][note.velocity],
                                                   startPoint: CGPoint(x: 0, y: top - glowHeight), endPoint: CGPoint(x: 0, y: top)))
        }
        if !reduceMotion {
            let first = model.firstIndex(onsetAtOrAfter: position - 0.6)
            let last = model.firstIndex(onsetAtOrAfter: position + 1e-4)
            if first < last {
                for index in first..<last {
                    let note = model.notes[index]
                    let age = (position - note.onset) / 0.5
                    guard age >= 0, age < 1 else { continue }
                    let center = keyboard.center(of: note.key)
                    guard center >= -40, center <= width + 40 else { continue }
                    let velocityFraction = Double(note.velocity) / 127
                    let eased = 1 - pow(1 - age, 3)
                    let radius = (12 + 40 * velocityFraction) * eased + 2
                    var bloomContext = glowContext
                    bloomContext.opacity = pow(1 - age, 2) * (0.35 + 0.65 * velocityFraction)
                    bloomContext.fill(Path(CGRect(x: center - radius, y: top - radius, width: radius * 2, height: radius * 2)),
                                      with: .radialGradient(style.bloom[note.hand.rawValue][note.velocity],
                                                            center: CGPoint(x: center, y: top), startRadius: 0, endRadius: radius))
                }
            }
        }

        // Pedal bar and the felt strip.
        let pedalBar = Path(CGRect(x: 0, y: top - 7, width: width, height: 3.5))
        context.fill(pedalBar, with: .color(tokens.pedalOff.color))
        if pedalLevel > 0 {
            var barContext = context
            barContext.opacity = pedalLevel
            barContext.fill(pedalBar, with: .color(tokens.pedal.color))
        }
        context.fill(Path(CGRect(x: 0, y: top - 2.5, width: width, height: 2.5)), with: .color(tokens.accent.color))

        // Keyboard: keys depress and take the colour of what they play.
        // The bed spans the piano only; past A0 / C8 the roll's background continues.
        let pianoLeft = max(0, keyboard.position(ofWhiteCoordinate: 0))
        let pianoRight = min(width, keyboard.position(ofWhiteCoordinate: Double(PianoKeys.whiteKeyCount)))
        context.fill(Path(CGRect(x: 0, y: top, width: width, height: keyboardHeight)), with: .color(tokens.background2.color))
        context.fill(Path(CGRect(x: pianoLeft, y: top, width: max(0, pianoRight - pianoLeft), height: keyboardHeight)),
                     with: .color(tokens.keyboardBed.color))
        drawKeys(in: &context, keyboard: keyboard, visibleKeys: drawnKeys, black: false, top: top,
                 keyboardHeight: keyboardHeight, style: style)
        drawKeys(in: &context, keyboard: keyboard, visibleKeys: drawnKeys, black: true, top: top,
                 keyboardHeight: keyboardHeight, style: style)

        // Dim the context keys and lanes in the side margins.
        if content.minX > 0.5 || content.maxX < width - 0.5 {
            let dim = tokens.background.withOpacity(style.isDark ? 0.5 : 0.45).color
            context.fill(Path(CGRect(x: 0, y: 0, width: content.minX, height: keyboardBottom)), with: .color(dim))
            context.fill(Path(CGRect(x: content.maxX, y: 0, width: width - content.maxX, height: keyboardBottom)), with: .color(dim))
        }

        // C labels: fewer (never smaller) when zoomed out; middle C in the accent with a dot.
        let labelExtent = OctaveLabels.defaultLabelExtent * frame.labelSize / 11
        for key in keyboard.labelledCs(labelExtent: labelExtent) {
            let center = keyboard.center(of: key)
            guard center >= content.minX + 12, center <= content.maxX - 12 else { continue }
            let isMiddleC = key == PianoKeys.middleC
            let label = Text(PianoKeys.name(key))
                .font(.system(size: frame.labelSize, weight: isMiddleC ? .bold : .semibold))
                .foregroundStyle(isMiddleC ? tokens.accent.color : tokens.keyLabel.color)
            context.draw(label, at: CGPoint(x: center, y: keyboardBottom - 5), anchor: .bottom)
            if isMiddleC {
                let dotY = keyboardBottom - 9 - frame.labelSize * 1.2
                context.fill(Path(ellipseIn: CGRect(x: center - 2.4, y: dotY - 2.4, width: 4.8, height: 4.8)), with: .color(tokens.accent.color))
            }
        }

        // The locator eases between its hairline and its expanded (dragged) height.
        let target = isDraggingLocator ? 1.0 : 0.0
        if reduceMotion {
            locatorExpansion = target
        } else {
            locatorExpansion += (target - locatorExpansion) * (1 - exp(-deltaTime / 0.08))
            if abs(locatorExpansion - target) < 0.01 { locatorExpansion = target }
        }
        drawLocator(in: &context, locator: current.locator, style: style)

        publishAnimating(!fitter.isSettled || locatorExpansion != target)
    }

    /// Bar lines across the lanes, lighter beat lines between them, and bar numbers at the left
    /// of the fitted range (thinned out when bars are close), all above the keys and under the
    /// notes. A time signature is written beside the number where it changes.
    private func drawBars(_ bars: ScoreBars, in context: inout GraphicsContext, frame: RollFrame, current: WaterfallLayout,
                          topTime: Double, style: WaterfallStyle) {
        let position = frame.position
        let top = current.top
        let pixelsPerSecond = current.pixelsPerSecond
        let width = frame.size.width
        func y(_ time: Double) -> CGFloat { top - CGFloat(time - position) * pixelsPerSecond }
        var barLines = Path()
        var beatLines = Path()
        var first: Int?
        bars.forEachBar(from: position, to: topTime) { index, bar in
            if first == nil { first = index }
            if !bar.isPickup, bar.start >= position, bar.start < topTime {
                barLines.addRect(CGRect(x: 0, y: y(bar.start) - 0.5, width: width, height: 1))
            }
            for beat in bar.beats where beat > position && beat < topTime && beat > bar.start + 1e-6 {
                beatLines.addRect(CGRect(x: 0, y: y(beat) - 0.25, width: width, height: 0.5))
            }
        }
        // The end of the last bar.
        if let last = bars.bars.last, last.end >= position, last.end < topTime {
            barLines.addRect(CGRect(x: 0, y: y(last.end) - 0.5, width: width, height: 1))
        }
        var lines = context
        lines.opacity = frame.barsOpacity
        lines.fill(beatLines, with: .color(style.beatLine))
        lines.fill(barLines, with: .color(style.barLine))

        guard let first, bars.numbered else { return }
        let fontSize = max(10, frame.labelSize)
        let stride = RollBarLines.numberStride(barSpacing: CGFloat(RollBarLines.typicalBarLength(bars, near: first)) * pixelsPerSecond,
                                           minimumSpacing: fontSize * 2.6)
        let x = frame.contentRect.minX + 12
        bars.forEachBar(from: position, to: topTime) { index, bar in
            // A time signature change is always labelled, however close the bars.
            let signature = bars.showsTimeSignature(at: index)
            guard !bar.isPickup, bar.start >= position, signature || RollBarLines.isNumbered(bar, stride: stride) else { return }
            let lineY = y(bar.start)
            // Not under the navigation bar's buttons.
            guard lineY - fontSize * 1.3 > frame.occupiedInsets.top else { return }
            lines.draw(RollBarLines.label(bar, showsTimeSignature: signature, size: fontSize)
                .foregroundStyle(style.barNumber), at: CGPoint(x: x, y: lineY - 2), anchor: .bottomLeading)
        }
    }

    private func drawKeys(in context: inout GraphicsContext, keyboard: KeyboardGeometry, visibleKeys: ClosedRange<Int>,
                          black: Bool, top: CGFloat, keyboardHeight: CGFloat, style: WaterfallStyle) {
        let keyWidth = keyboard.whiteKeyExtent
        func rect(_ key: Int) -> CGRect {
            let depth = CGFloat(keyDepth[key])
            if black {
                let blackWidth = keyWidth * KeyboardGeometry.blackKeyWidthRatio
                return CGRect(x: keyboard.center(of: key) - blackWidth / 2, y: top - 0.5 + depth * 1.2,
                              width: blackWidth, height: keyboardHeight * KeyboardGeometry.blackKeyLengthRatio - depth * 1.2)
            }
            let x = keyboard.position(ofWhiteCoordinate: PianoKeys.whiteCenter(key) - 0.5)
            return CGRect(x: x + 0.5, y: top + depth * 1.8, width: keyWidth - 1, height: keyboardHeight - 2 - depth * 1.8)
        }
        let radius = black ? min(2.5, keyWidth * KeyboardGeometry.blackKeyWidthRatio * 0.2) : min(3.5, keyWidth * 0.18)
        var keys = Path()
        for key in visibleKeys where PianoKeys.isBlack(key) == black {
            Self.addRoundedRect(&keys, rect(key), radius: radius)
        }
        let gradientEnd = top + (black ? keyboardHeight * KeyboardGeometry.blackKeyLengthRatio : keyboardHeight)
        context.fill(keys, with: .linearGradient(black ? style.blackKey : style.whiteKey,
                                                 startPoint: CGPoint(x: 0, y: top), endPoint: CGPoint(x: 0, y: gradientEnd)))
        for key in visibleKeys where PianoKeys.isBlack(key) == black && keyDepth[key] > 0 {
            var path = Path()
            Self.addRoundedRect(&path, rect(key), radius: radius)
            let velocityFraction = Double(keyVelocity[key]) / 127
            var litContext = context
            litContext.opacity = keyDepth[key] * (black ? 0.6 + 0.35 * velocityFraction : 0.35 + 0.45 * velocityFraction)
            litContext.fill(path, with: .color(style.notes[keyHand[key]][keyVelocity[key]].color))
        }
    }

    private func drawLocator(in context: inout GraphicsContext, locator: KeyLocator, style: WaterfallStyle) {
        let tokens = style.tokens
        let rest = locator.rect
        let height = rest.height + (WaterfallLayout.expandedLocatorHeight - rest.height) * locatorExpansion
        let strip = CGRect(x: rest.minX, y: rest.maxY - height, width: rest.width, height: height)
        let whiteWidth = locator.whiteKeyExtent
        if locatorExpansion > 0 {
            var shadowed = context
            shadowed.addFilter(.shadow(color: .black.opacity(0.25 * locatorExpansion), radius: 3, y: 1))
            var bed = Path()
            Self.addRoundedRect(&bed, strip.insetBy(dx: -2, dy: -2), radius: 3)
            shadowed.fill(bed, with: .color(tokens.locatorBed.color))
        } else {
            context.fill(Path(strip), with: .color(tokens.locatorBed.color))
        }
        if locatorPaths?.rect != strip {
            var white = Path()
            for index in 0..<PianoKeys.whiteKeyCount {
                white.addRect(CGRect(x: strip.minX + CGFloat(index) * whiteWidth + 0.25, y: strip.minY, width: max(0.1, whiteWidth - 0.5), height: strip.height))
            }
            var black = Path()
            for key in PianoKeys.range where PianoKeys.isBlack(key) {
                black.addRect(CGRect(x: locator.center(of: key) - whiteWidth * 0.3, y: strip.minY, width: whiteWidth * 0.6, height: strip.height * 0.625))
            }
            locatorPaths = (strip, white, black)
        }
        if let locatorPaths {
            context.fill(locatorPaths.white, with: .color(tokens.whiteKey.color))
            context.fill(locatorPaths.black, with: .color(tokens.blackKey.color))
        }
        for note in sounding {
            context.fill(Path(CGRect(x: locator.center(of: note.key) - whiteWidth * 0.45, y: strip.minY, width: whiteWidth * 0.9, height: strip.height)),
                         with: .color(style.notes.color(note).color))
        }
        let middleC = locator.center(of: PianoKeys.middleC)
        context.fill(Path(CGRect(x: middleC - whiteWidth / 2, y: strip.maxY + 1, width: whiteWidth, height: 1.5)), with: .color(tokens.accent.color))
        let window = locator.window(fitter.visibleRange)
        var frame = Path()
        Self.addRoundedRect(&frame, CGRect(x: window.minX, y: strip.minY - 1.5, width: window.width, height: strip.height + 3), radius: 2.5)
        context.stroke(frame, with: .color(tokens.accent.color), lineWidth: 1.5)
    }

    /// Opacity of the tail drawn while the pedal holds a released key (also used by the Editor).
    static let pedalTailOpacity = 0.4

    /// A rounded rectangle whose radius never exceeds half its sides (CoreGraphics requires it).
    static func addRoundedRect(_ path: inout Path, _ rect: CGRect, radius: CGFloat) {
        guard rect.width > 0, rect.height > 0 else { return }
        let r = max(0, min(radius, rect.width / 2, rect.height / 2))
        if r < 0.05 {
            path.addRect(rect)
        } else {
            path.addRoundedRect(in: rect, cornerSize: CGSize(width: r, height: r))
        }
    }

    // MARK: - Animation state

    /// Keeps the timeline running while the zoom eases or a tapped key glows. Published after the
    /// frame (never during drawing) to avoid mutating observed state mid-render.
    private func publishAnimating(_ animating: Bool) {
        guard animating != isAnimating || pendingAnimating != nil, pendingAnimating != animating else { return }
        pendingAnimating = animating
        Task { @MainActor [weak self] in
            guard let self, self.pendingAnimating == animating else { return }
            self.pendingAnimating = nil
            self.isAnimating = animating
        }
    }

    private func requestAnimation() {
        pendingAnimating = nil
        isAnimating = true
    }

    // MARK: - Gestures

    func beginDrag(at point: CGPoint) -> RollDragHandler? {
        guard let layout else { return nil }
        let onKeys = point.y >= layout.top && point.y < layout.keyboardBottom
            && point.x >= layout.content.minX && point.x <= layout.content.maxX
        if layout.locatorTouchArea.contains(point) {
            return locatorDrag(from: point, layout: layout, onKeys: onKeys)
        }
        if point.y >= layout.top {
            // Keys are not playable; below the keys is the band under the floating transport: nothing to touch there.
            return nil
        }

        // The falling notes: the first few points of movement pick an axis.
        final class DragState {
            var axis: KeyboardGeometry.Axis?
            var last: CGPoint
            init(_ start: CGPoint) { last = start }
        }
        let state = DragState(point)
        isInteracting = true
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self, let layout = self.layout else { return }
                if state.axis == nil, hypot(location.x - point.x, location.y - point.y) > 7 {
                    state.axis = abs(location.y - point.y) >= abs(location.x - point.x) ? .vertical : .horizontal
                    if state.axis == .vertical { self.playback.beginScrub() }
                }
                switch state.axis {
                case .vertical:
                    // Dragging down pulls the notes onto the keys: forward in time.
                    self.playback.scrub(by: Double((location.y - state.last.y) / layout.pixelsPerSecond))
                case .horizontal:
                    let shift = -Double((location.x - state.last.x) / layout.keyboard.whiteKeyExtent)
                    let range = self.fitter.visibleRange
                    self.setManualRange((range.lowerBound + shift)...(range.upperBound + shift))
                case nil:
                    break
                }
                state.last = location
            },
            ended: { [weak self] location, velocity in
                guard let self else { return }
                self.isInteracting = false
                switch state.axis {
                case .vertical:
                    let pixelsPerSecond = self.layout?.pixelsPerSecond ?? 150
                    self.playback.endScrub(velocity: Double(velocity.dy / pixelsPerSecond))
                case .horizontal:
                    break
                case nil:
                    break
                }
            },
            cancelled: { [weak self] in
                guard let self else { return }
                self.isInteracting = false
                if state.axis == .vertical { self.playback.endScrub() }
            }
        )
    }

    /// The locator strip and the keys' bottom edge above it: a sideways drag moves the window
    /// (the strip grows while dragged); a tap on the strip jumps there, a tap on a key plays it.
    private func locatorDrag(from point: CGPoint, layout: WaterfallLayout, onKeys: Bool) -> RollDragHandler {
        final class DragState { var isDragging = false }
        let state = DragState()
        isInteracting = true
        let follow: @MainActor (CGPoint) -> Void = { [weak self] location in
            guard let self, let layout = self.layout else { return }
            let span = self.fitter.span
            let center = layout.locator.whiteCoordinate(at: location)
            self.setManualRange((center - span / 2)...(center + span / 2))
        }
        let finish: @MainActor () -> Void = { [weak self] in
            guard let self else { return }
            self.isInteracting = false
            if self.isDraggingLocator {
                self.isDraggingLocator = false
                self.requestAnimation()
            }
        }
        return RollDragHandler(
            changed: { [weak self] location in
                guard let self else { return }
                if !state.isDragging, abs(location.x - point.x) > 6 {
                    state.isDragging = true
                    self.isDraggingLocator = true
                }
                if state.isDragging { follow(location) }
            },
            ended: { location, _ in
                if state.isDragging {
                    follow(location)
                } else if !onKeys {
                    follow(point)
                }
                finish()
            },
            cancelled: { finish() }
        )
    }

    func beginPinch(_ pinch: RollPinch) {
        guard let layout else { return }
        isInteracting = true
        let fraction = Double((pinch.anchor.x - layout.content.minX) / layout.content.width)
        pinchStart = (fitter.visibleRange, min(max(fraction, 0), 1))
    }

    func pinch(_ pinch: RollPinch) {
        // Keys run sideways: a vertical pinch has no horizontal spread to follow, so use the distance.
        let scale = pinch.axis == .horizontal ? pinch.scaleX : pinch.scale
        guard let pinchStart, scale > 0 else { return }
        let startSpan = pinchStart.range.upperBound - pinchStart.range.lowerBound
        let span = min(max(startSpan / Double(scale), KeyRangeFitter.minimumZoomSpan), Double(PianoKeys.whiteKeyCount))
        let anchor = pinchStart.range.lowerBound + pinchStart.fraction * startSpan
        let lower = anchor - pinchStart.fraction * span
        setManualRange(lower...(lower + span))
    }

    func endPinch() {
        pinchStart = nil
        isInteracting = false
    }

    private func setManualRange(_ range: ClosedRange<Double>) {
        fitter.setManual(range)
        if rangeMode != .manual { rangeMode = .manual }
    }
}
