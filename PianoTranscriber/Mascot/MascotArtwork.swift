//
//  MascotArtwork.swift
//  PianoTranscriber
//
//  The cat from the app icon, drawn with Core Graphics paths in the icon's 1024-unit space.
//  Geometry and colours are ported from design/icon/candidate-3-night-roll-{light,dark}-layer-
//  {mid,fg}.svg (the foreground without the icon's 30-unit downward shift), with the keyboard as
//  one octave: 7 equal white keys and 5 black keys in the 2 + 3 grouping.
//

import SwiftUI

/// How lit or present each part of the cat is. Animatable: every field interpolates.
struct MascotPose: VectorArithmetic, Equatable, Sendable {
    /// White keys lit from the left, 0...`MascotArtwork.whiteKeyCount`; fractional values light
    /// the next key partly.
    var litKeys: Double = 0
    /// The icon's two lit keys (rose and amber), 0...1.
    var accent: Double = 0
    /// Opacity of the sound wave at the left ear.
    var wave: Double = 0
    /// Height of the wave, 1 = the icon's.
    var waveAmplitude: Double = 1
    /// How far the wave reaches: 0 stops short of the ear as in the icon, 1 runs into it.
    var waveReach: Double = 0
    /// Opacity of the note bars at the right ear.
    var notes: Double = 0
    /// The done beat's flash of the keys, 0...1.
    var flash: Double = 0
    /// While thinking, the next key to light breathes softly (with the clock running), so the
    /// cat looks busy while the model's progress has not moved.
    var pulse: Double = 0

    static let zero = MascotPose(waveAmplitude: 0)

    static func + (lhs: Self, rhs: Self) -> Self {
        MascotPose(
            litKeys: lhs.litKeys + rhs.litKeys, accent: lhs.accent + rhs.accent, wave: lhs.wave + rhs.wave,
            waveAmplitude: lhs.waveAmplitude + rhs.waveAmplitude, waveReach: lhs.waveReach + rhs.waveReach,
            notes: lhs.notes + rhs.notes, flash: lhs.flash + rhs.flash, pulse: lhs.pulse + rhs.pulse
        )
    }

    static func - (lhs: Self, rhs: Self) -> Self {
        lhs + rhs.scaled(by: -1)
    }

    mutating func scale(by rhs: Double) {
        litKeys *= rhs
        accent *= rhs
        wave *= rhs
        waveAmplitude *= rhs
        waveReach *= rhs
        notes *= rhs
        flash *= rhs
        pulse *= rhs
    }

    var magnitudeSquared: Double {
        [litKeys, accent, wave, waveAmplitude, waveReach, notes, flash, pulse].reduce(0) { $0 + $1 * $1 }
    }
}

enum MascotArtwork {
    /// The part of the icon's 1024-unit canvas the cat and its wave and notes occupy (square).
    static let viewport = CGRect(x: 96, y: 92, width: 832, height: 832)

    static let whiteKeyCount = 7
    /// The white keys lit in the icon: D (rose) and G (amber), nearest to the earlier 8-key
    /// icon's lit keys.
    static let accentKeys: [Int: Palette.Accent] = [1: .rose, 4: .amber]
    /// Colour of each white key when progress lights it.
    static let progressColours: [Palette.Accent] = [.amber, .rose, .gold, .rose, .amber, .gold, .rose]

    // MARK: Palette

    struct Palette: Sendable {
        enum Accent: Sendable { case amber, rose, gold }

        var contour: Color
        var shadow: Color
        var fur: Gradient
        var innerEar: Color
        var nose: Color
        var ink: Color
        var highlightOpacity: Double
        var keyBed: Color
        var ivory: Gradient
        var amber: Gradient
        var rose: Gradient
        var gold: Gradient
        var waveColour: Color
        var noteColours: [Color]
        var waveWidth: CGFloat
        var glowWidth: CGFloat
        var glowOpacity: Double
        var glowRadius: CGFloat

        func gradient(_ accent: Accent) -> Gradient {
            switch accent {
            case .amber: amber
            case .rose: rose
            case .gold: gold
            }
        }

        /// The icon's light appearance (`-light-layer-*`).
        static let light = Palette(
            contour: Color(hex: 0x1B2246),
            shadow: Color(hex: 0x2A3470),
            fur: Gradient(stops: [.init(color: Color(hex: 0xCDD2DC), location: 0), .init(color: Color(hex: 0xB0B7C6), location: 0.6), .init(color: Color(hex: 0x8F98AB), location: 1)]),
            innerEar: Color(hex: 0xF0A6B6),
            nose: Color(hex: 0xEC8EA3),
            ink: Color(hex: 0x141A36),
            highlightOpacity: 0.45,
            keyBed: Color(hex: 0x5C6482),
            ivory: Gradient(colors: [Color(hex: 0xFFFDF8), Color(hex: 0xEBE4D4)]),
            amber: Gradient(colors: [Color(hex: 0xFFD58A), Color(hex: 0xE8860A)]),
            rose: Gradient(colors: [Color(hex: 0xFFB3C6), Color(hex: 0xD9396A)]),
            gold: Gradient(colors: [Color(hex: 0xFFE7A6), Color(hex: 0xF0AD16)]),
            waveColour: Color(hex: 0xE8860A),
            noteColours: [Color(hex: 0xD9396A), Color(hex: 0xE8860A), Color(hex: 0xF0AD16)],
            waveWidth: 16,
            glowWidth: 24,
            glowOpacity: 0.28,
            glowRadius: 14
        )

        /// The icon's dark appearance (`-dark-layer-*`).
        static let dark = Palette(
            contour: Color(hex: 0x060816),
            shadow: Color(hex: 0x000000),
            fur: Gradient(stops: [.init(color: Color(hex: 0xD9DDE6), location: 0), .init(color: Color(hex: 0xBFC5D2), location: 0.6), .init(color: Color(hex: 0x9EA6B8), location: 1)]),
            innerEar: Color(hex: 0xF0AEBB),
            nose: Color(hex: 0xEE9AAC),
            ink: Color(hex: 0x141A36),
            highlightOpacity: 0.40,
            keyBed: Color(hex: 0x6F7690),
            ivory: Gradient(colors: [Color(hex: 0xFFFDF7), Color(hex: 0xE9E2D2)]),
            amber: Gradient(colors: [Color(hex: 0xFFE2A3), Color(hex: 0xF5A623)]),
            rose: Gradient(colors: [Color(hex: 0xFFC0CF), Color(hex: 0xE0567A)]),
            gold: Gradient(colors: [Color(hex: 0xFFF0C8), Color(hex: 0xFFD27A)]),
            waveColour: Color(hex: 0xF5A623),
            noteColours: [Color(hex: 0xE0567A), Color(hex: 0xF5A623), Color(hex: 0xFFD27A)],
            waveWidth: 13,
            glowWidth: 22,
            glowOpacity: 0.5,
            glowRadius: 16
        )

        static func forScheme(_ scheme: ColorScheme) -> Palette {
            scheme == .dark ? dark : light
        }
    }

    // MARK: Geometry

    private static let mirror = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: 1024, ty: 0)

    private static func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: y) }

    private static func mirrored(_ half: Path) -> Path {
        var path = half
        path.addPath(half.applying(mirror))
        return path
    }

    static let ears: Path = mirrored(Path { path in
        path.move(to: p(576, 262))
        path.addCurve(to: p(662, 124), control1: p(606, 198), control2: p(638, 148))
        path.addQuadCurve(to: p(684, 128), control: p(676, 110))
        path.addCurve(to: p(724, 324), control1: p(702, 182), control2: p(720, 248))
        path.closeSubpath()
    })

    static let innerEars: Path = mirrored(Path { path in
        path.move(to: p(604, 256))
        path.addCurve(to: p(666, 150), control1: p(624, 214), control2: p(646, 172))
        path.addQuadCurve(to: p(680, 153), control: p(675, 141))
        path.addCurve(to: p(706, 290), control1: p(692, 192), control2: p(702, 236))
        path.addCurve(to: p(604, 256), control1: p(672, 268), control2: p(638, 256))
        path.closeSubpath()
    })

    static let body = Path { path in
        path.move(to: p(512, 236))
        path.addCurve(to: p(728, 330), control1: p(624, 236), control2: p(704, 262))
        path.addCurve(to: p(682, 480), control1: p(746, 384), control2: p(734, 442))
        path.addCurve(to: p(730, 556), control1: p(660, 498), control2: p(660, 548))
        path.addLine(to: p(788, 558))
        path.addQuadCurve(to: p(844, 616), control: p(844, 560))
        path.addLine(to: p(844, 818))
        path.addQuadCurve(to: p(812, 850), control: p(844, 850))
        path.addLine(to: p(212, 850))
        path.addQuadCurve(to: p(180, 818), control: p(180, 850))
        path.addLine(to: p(180, 616))
        path.addQuadCurve(to: p(236, 558), control: p(180, 560))
        path.addLine(to: p(294, 556))
        path.addCurve(to: p(342, 480), control1: p(364, 548), control2: p(364, 498))
        path.addCurve(to: p(296, 330), control1: p(290, 442), control2: p(278, 384))
        path.addCurve(to: p(512, 236), control1: p(320, 262), control2: p(400, 236))
        path.closeSubpath()
    }

    static let whiskers: Path = mirrored(Path { path in
        path.move(to: p(636, 394))
        path.addQuadCurve(to: p(722, 372), control: p(682, 380))
        path.move(to: p(640, 414))
        path.addQuadCurve(to: p(724, 410), control: p(684, 410))
    })

    static let eyes: Path = mirrored(Path { path in
        path.move(to: p(562, 356))
        path.addQuadCurve(to: p(634, 356), control: p(598, 316))
    })

    static let mouth = Path { path in
        path.move(to: p(426, 440))
        path.addCurve(to: p(512, 454), control1: p(444, 472), control2: p(490, 478))
        path.addCurve(to: p(598, 440), control1: p(534, 478), control2: p(580, 472))
        path.move(to: p(426, 440))
        path.addQuadCurve(to: p(418, 420), control: p(416, 432))
        path.move(to: p(598, 440))
        path.addQuadCurve(to: p(606, 420), control: p(608, 432))
        path.move(to: p(512, 432))
        path.addLine(to: p(512, 452))
    }

    static let nose = Path { path in
        path.move(to: p(484, 404))
        path.addCurve(to: p(540, 404), control1: p(484, 390), control2: p(540, 390))
        path.addCurve(to: p(512, 434), control1: p(540, 415), control2: p(522, 428))
        path.addCurve(to: p(484, 404), control1: p(502, 428), control2: p(484, 415))
        path.closeSubpath()
    }

    static let keyBed = bottomRoundedRect(CGRect(x: 206, y: 592, width: 612, height: 234), radius: 18)

    /// White keys: the icon's key span (215...809, 6-unit gaps), split into 7 equal keys.
    static let whiteKeyRects: [CGRect] = {
        let gap: CGFloat = 6
        let width = (594 - gap * CGFloat(whiteKeyCount - 1)) / CGFloat(whiteKeyCount)
        return (0..<whiteKeyCount).map { CGRect(x: 215 + CGFloat($0) * (width + gap), y: 598, width: width, height: 222) }
    }()

    static let whiteKeys: [Path] = whiteKeyRects.map { bottomRoundedRect($0, radius: 12) }

    /// Black keys straddle the gaps after white keys C, D, F, G and A.
    static let blackKeys: [Path] = {
        // As in the icon: 49.7 units wide, centred on the gap.
        let width: CGFloat = 49.7
        return [0, 1, 3, 4, 5].map { index in
            let centre = whiteKeyRects[index].maxX + 3
            return bottomRoundedRect(CGRect(x: centre - width / 2, y: 597, width: width, height: 133.2), radius: 8.4)
        }
    }()

    private static func bottomRoundedRect(_ rect: CGRect, radius: CGFloat) -> Path {
        Path { path in
            path.move(to: p(rect.minX, rect.minY))
            path.addLine(to: p(rect.maxX, rect.minY))
            path.addLine(to: p(rect.maxX, rect.maxY - radius))
            path.addQuadCurve(to: p(rect.maxX - radius, rect.maxY), control: p(rect.maxX, rect.maxY))
            path.addLine(to: p(rect.minX + radius, rect.maxY))
            path.addQuadCurve(to: p(rect.minX, rect.maxY - radius), control: p(rect.minX, rect.maxY))
            path.closeSubpath()
        }
    }

    /// The icon's wave: `M 118 236 c 12 -38 24 -38 34 0 s 22 38 34 0 s 22 -34 32 0 s 20 30 30 0`.
    static let iconWave = Path { path in
        path.move(to: p(118, 236))
        path.addCurve(to: p(152, 236), control1: p(130, 198), control2: p(142, 198))
        path.addCurve(to: p(186, 236), control1: p(162, 274), control2: p(174, 274))
        path.addCurve(to: p(218, 236), control1: p(198, 198), control2: p(208, 202))
        path.addCurve(to: p(248, 236), control1: p(228, 270), control2: p(238, 266))
    }

    /// The icon's note bars: origin x, lane y and width, top to bottom.
    static let noteBars: [(x: CGFloat, y: CGFloat, width: CGFloat)] = [(724, 175, 92), (764, 217, 132), (738, 259, 70)]

    // MARK: Drawing

    /// Draws the cat filling `size` (aspect fit, centred). `time` is the animation clock in
    /// seconds; nil draws the still pose (the icon's wave and note bars).
    static func draw(_ pose: MascotPose, time: TimeInterval?, palette: Palette, in context: GraphicsContext, size: CGSize) {
        var context = context
        let scale = min(size.width, size.height) / viewport.width
        context.translateBy(x: (size.width - viewport.width * scale) / 2, y: (size.height - viewport.height * scale) / 2)
        context.scaleBy(x: scale, y: scale)
        context.translateBy(x: -viewport.minX, y: -viewport.minY)

        // Shadow.
        context.drawLayer { layer in
            layer.addFilter(.blur(radius: 16 * scale))
            layer.opacity = 0.35
            layer.fill(Path(ellipseIn: CGRect(x: 182, y: 830, width: 660, height: 52)), with: .color(palette.shadow))
        }

        drawWave(pose, time: time, palette: palette, in: context, scale: scale)
        drawNotes(pose, time: time, palette: palette, in: context, scale: scale)

        // Cat: one contour around ears and body, then fills that cover its inner half.
        let contour = StrokeStyle(lineWidth: 16, lineJoin: .round)
        context.stroke(ears, with: .color(palette.contour), style: contour)
        context.stroke(body, with: .color(palette.contour), style: contour)
        context.fill(ears, with: .linearGradient(palette.fur, startPoint: p(0, 110), endPoint: p(0, 324)))
        context.fill(innerEars, with: .color(palette.innerEar))
        context.fill(body, with: .linearGradient(palette.fur, startPoint: p(0, 236), endPoint: p(0, 850)))
        context.drawLayer { layer in
            layer.addFilter(.blur(radius: 18 * scale))
            layer.opacity = palette.highlightOpacity
            layer.fill(Path(ellipseIn: CGRect(x: 362, y: 256, width: 300, height: 88)), with: .color(.white))
        }

        // Face.
        context.stroke(whiskers, with: .color(.white.opacity(0.85)), style: StrokeStyle(lineWidth: 7, lineCap: .round))
        context.stroke(eyes, with: .color(palette.ink), style: StrokeStyle(lineWidth: 15, lineCap: .round))
        context.stroke(mouth, with: .color(palette.ink), style: StrokeStyle(lineWidth: 13, lineCap: .round, lineJoin: .round))
        context.fill(nose, with: .color(palette.nose))
        context.stroke(nose, with: .color(palette.ink), style: StrokeStyle(lineWidth: 6, lineJoin: .round))

        drawKeys(pose, time: time, palette: palette, in: context)
    }

    private static func drawKeys(_ pose: MascotPose, time: TimeInterval?, palette: Palette, in context: GraphicsContext) {
        context.fill(keyBed, with: .color(palette.keyBed))
        let keyTop = p(0, 598)
        let keyBottom = p(0, 820)
        for index in 0..<whiteKeyCount {
            let key = whiteKeys[index]
            context.fill(key, with: .linearGradient(palette.ivory, startPoint: keyTop, endPoint: keyBottom))
            let progressLight = min(max(pose.litKeys - Double(index), 0), 1)
            let accentLight = accentKeys[index] == nil ? 0 : min(max(pose.accent, 0), 1)
            if progressLight > 0 {
                var lit = context
                lit.opacity = progressLight
                lit.fill(key, with: .linearGradient(palette.gradient(progressColours[index]), startPoint: keyTop, endPoint: keyBottom))
            }
            if accentLight > 0, let accent = accentKeys[index] {
                var lit = context
                lit.opacity = accentLight
                lit.fill(key, with: .linearGradient(palette.gradient(accent), startPoint: keyTop, endPoint: keyBottom))
            }
            if let time, pose.pulse > 0.001, index == Int(pose.litKeys.rounded(.down)), progressLight < 1 {
                let breath = 0.5 + 0.5 * sin(2 * .pi * time / 1.4)
                var next = context
                next.opacity = min(pose.pulse, 1) * (0.1 + 0.25 * breath) * (1 - progressLight)
                next.fill(key, with: .linearGradient(palette.gradient(progressColours[index]), startPoint: keyTop, endPoint: keyBottom))
            }
            if pose.flash > 0 {
                var flash = context
                flash.opacity = min(pose.flash, 1) * 0.6
                flash.fill(key, with: .color(.white))
            }
        }
        for key in blackKeys {
            context.fill(key, with: .color(palette.ink))
        }
    }

    /// The wave runs into the left ear (behind it: the cat is drawn on top). Still, it is the
    /// icon's; moving, a sine with the same wavelength whose crests travel towards the ear.
    private static func drawWave(_ pose: MascotPose, time: TimeInterval?, palette: Palette, in context: GraphicsContext, scale: CGFloat) {
        guard pose.wave > 0.001 else { return }
        let path: Path
        if let time {
            path = travellingWave(time: time, amplitude: pose.waveAmplitude, reach: pose.waveReach)
        } else {
            path = iconWave.applying(
                CGAffineTransform(translationX: 0, y: 236).scaledBy(x: 1, y: max(pose.waveAmplitude, 0)).translatedBy(x: 0, y: -236)
            )
        }
        var context = context
        context.opacity = min(pose.wave, 1)
        let shading: GraphicsContext.Shading
        if time != nil {
            // New crests fade in at the far end.
            shading = .linearGradient(
                Gradient(stops: [.init(color: palette.waveColour.opacity(0), location: 0), .init(color: palette.waveColour, location: 0.3)]),
                startPoint: p(110, 0), endPoint: p(250, 0)
            )
        } else {
            shading = .color(palette.waveColour)
        }
        context.drawLayer { glow in
            glow.addFilter(.blur(radius: palette.glowRadius * scale))
            glow.opacity = palette.glowOpacity
            glow.stroke(path, with: shading, style: StrokeStyle(lineWidth: palette.glowWidth, lineCap: .round, lineJoin: .round))
        }
        context.stroke(path, with: shading, style: StrokeStyle(lineWidth: palette.waveWidth, lineCap: .round, lineJoin: .round))
    }

    /// Crests move right at `cyclesPerSecond`; the height tapers towards the ear like the icon's.
    static func travellingWave(time: TimeInterval, amplitude: Double, reach: Double, cyclesPerSecond: Double = 1.2) -> Path {
        let start: CGFloat = 118
        let end = 248 + 84 * CGFloat(min(max(reach, 0), 1))
        let wavelength: Double = 66
        let phase = (time * cyclesPerSecond).truncatingRemainder(dividingBy: 1)
        return Path { path in
            var x = start
            var first = true
            while x <= end {
                let along = Double((x - start) / (332 - start))
                let envelope = 1 - 0.45 * along
                let y = 236 - 28.5 * amplitude * envelope * sin(2 * .pi * (Double(x - start) / wavelength - phase))
                if first {
                    path.move(to: p(x, y))
                    first = false
                } else {
                    path.addLine(to: p(x, y))
                }
                x += 3
            }
        }
    }

    /// Note bars come out of the right ear (from behind it) and drift right, fading; still, they
    /// sit where the icon has them.
    private static func drawNotes(_ pose: MascotPose, time: TimeInterval?, palette: Palette, in context: GraphicsContext, scale: CGFloat) {
        guard pose.notes > 0.001 else { return }
        var bars: [(rect: CGRect, colour: Color, opacity: Double)] = []
        for (index, bar) in noteBars.enumerated() {
            let colour = palette.noteColours[index]
            if let time {
                let progress = (time * 0.55 + Double(index) * 0.37).truncatingRemainder(dividingBy: 1)
                let startX = 700 - bar.width
                let endX = 924 - bar.width
                let x = startX + (endX - startX) * CGFloat(progress)
                let fade = progress > 0.6 ? (1 - progress) / 0.4 : 1
                bars.append((CGRect(x: x, y: bar.y, width: bar.width, height: 22), colour, fade))
            } else {
                bars.append((CGRect(x: bar.x, y: bar.y, width: bar.width, height: 22), colour, 1))
            }
        }
        var context = context
        context.opacity = min(pose.notes, 1)
        context.drawLayer { glow in
            glow.addFilter(.blur(radius: palette.glowRadius * scale))
            glow.opacity = palette.glowOpacity
            for bar in bars {
                glow.fill(Path(roundedRect: bar.rect, cornerRadius: 11), with: .color(bar.colour.opacity(bar.opacity)))
            }
        }
        for bar in bars {
            context.fill(Path(roundedRect: bar.rect, cornerRadius: 11), with: .color(bar.colour.opacity(bar.opacity)))
        }
    }
}

private extension Color {
    init(hex: UInt32) {
        self = RollColor(hex: hex).color
    }
}
