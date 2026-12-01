//
//  RollPalette.swift
//  PianoTranscriber
//
//  Colour tokens of the three approved piano roll designs (Waterfall, Editor, Ribbon) in light
//  and dark, ported from design/piano-roll-prototypes.html, plus the velocity ramps derived
//  from them. One type so every design draws from the same, reviewed palette.
//

import SwiftUI

/// An sRGB colour with its SwiftUI `Color` built once (colours are used every frame).
struct RollColor: Sendable {
    /// Components in 0…1.
    let red: Double
    let green: Double
    let blue: Double
    let opacity: Double
    let color: Color

    init(red: Double, green: Double, blue: Double, opacity: Double = 1) {
        self.red = red
        self.green = green
        self.blue = blue
        self.opacity = opacity
        color = Color(.sRGB, red: red, green: green, blue: blue, opacity: opacity)
    }

    /// `0xRRGGBB`.
    init(hex: UInt32, opacity: Double = 1) {
        self.init(red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255, opacity: opacity)
    }

    /// CSS-style `rgba(r, g, b, a)` with 0…255 components.
    static func rgba(_ r: Double, _ g: Double, _ b: Double, _ a: Double) -> RollColor {
        RollColor(red: r / 255, green: g / 255, blue: b / 255, opacity: a)
    }

    static func hex(_ value: UInt32) -> RollColor { RollColor(hex: value) }

    /// Linear interpolation towards `other` in sRGB, as the prototype's `mix()`.
    func mixed(with other: RollColor, amount t: Double) -> RollColor {
        func lerp(_ a: Double, _ b: Double) -> Double { ((a + (b - a) * t) * 255).rounded() / 255 }
        return RollColor(red: lerp(red, other.red), green: lerp(green, other.green), blue: lerp(blue, other.blue), opacity: opacity)
    }

    func withOpacity(_ value: Double) -> RollColor {
        RollColor(red: red, green: green, blue: blue, opacity: value)
    }

    /// Relative luminance (WCAG).
    var luminance: Double {
        0.2126 * Self.linear(red) + 0.7152 * Self.linear(green) + 0.0722 * Self.linear(blue)
    }

    static let white = RollColor(hex: 0xFFFFFF)
    static let black = RollColor(hex: 0x000000)

    fileprivate static func linear(_ c: Double) -> Double {
        c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }

    fileprivate static func gamma(_ c: Double) -> Double {
        let v = c <= 0.0031308 ? 12.92 * c : 1.055 * pow(max(0, c), 1 / 2.4) - 0.055
        return (min(max(v, 0), 1) * 255).rounded() / 255
    }
}

/// 128 colours, one per MIDI velocity: quiet notes pale (light) or dim (dark), loud notes deep or bright.
///
/// Built like the prototype's `makeRamp`: four anchor colours interpolated in OKLab at
/// 0, 0.38, 0.70 and 1.0 of the velocity range 18…116 (velocities outside clamp to the ends).
struct VelocityRamp: Sendable {
    let colors: [RollColor]

    init(anchors: [UInt32]) {
        precondition(anchors.count == 4)
        let labs = anchors.map { Self.toOKLab(RollColor(hex: $0)) }
        let stops = [0, 0.38, 0.7, 1.0]
        colors = (0..<128).map { velocity in
            let x = min(max((Double(velocity) - 18) / (116 - 18), 0), 1)
            var segment = 0
            while segment < stops.count - 2, x > stops[segment + 1] { segment += 1 }
            let t = (x - stops[segment]) / (stops[segment + 1] - stops[segment])
            let a = labs[segment]
            let b = labs[segment + 1]
            return Self.fromOKLab((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t))
        }
    }

    private init(colors: [RollColor]) {
        self.colors = colors
    }

    subscript(velocity: Int) -> RollColor { colors[min(max(velocity, 0), 127)] }

    /// Every colour mixed towards `other` (e.g. the brighter "sounding" variant of a note).
    func mixed(with other: RollColor, amount: Double) -> VelocityRamp {
        VelocityRamp(colors: colors.map { $0.mixed(with: other, amount: amount) })
    }

    private static func toOKLab(_ c: RollColor) -> (Double, Double, Double) {
        let r = RollColor.linear(c.red), g = RollColor.linear(c.green), b = RollColor.linear(c.blue)
        let l = cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
        let m = cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
        let s = cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
        return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)
    }

    private static func fromOKLab(_ lab: (Double, Double, Double)) -> RollColor {
        let (L, a, b) = lab
        let l = pow(L + 0.3963377774 * a + 0.2158037573 * b, 3)
        let m = pow(L - 0.1055613458 * a - 0.0638541728 * b, 3)
        let s = pow(L - 0.0894841775 * a - 1.2914855480 * b, 3)
        return RollColor(red: RollColor.gamma(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                         green: RollColor.gamma(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                         blue: RollColor.gamma(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))
    }
}

/// One velocity ramp per hand. The two hues are related so the split (a heuristic) stays subtle.
struct HandRamps: Sendable {
    let left: VelocityRamp
    let right: VelocityRamp

    init(left: [UInt32], right: [UInt32]) {
        self.left = VelocityRamp(anchors: left)
        self.right = VelocityRamp(anchors: right)
    }

    init(left: VelocityRamp, right: VelocityRamp) {
        self.left = left
        self.right = right
    }

    subscript(hand: RollHand) -> VelocityRamp { hand == .left ? left : right }

    func color(_ note: RollNote) -> RollColor { self[note.hand][note.velocity] }

    func mixed(with other: RollColor, amount: Double) -> HandRamps {
        HandRamps(left: left.mixed(with: other, amount: amount), right: right.mixed(with: other, amount: amount))
    }
}

/// All roll colours for one appearance. Use `RollPalette.resolve(_:)`.
struct RollPalette: Sendable {
    /// A · Waterfall (accent: piano felt red; hands amber / rose).
    struct Waterfall: Sendable {
        let background, background2, blackKeyLane, octaveLine, secondLine: RollColor
        let pedal, pedalOff, keyboardBed, whiteKey, whiteKey2, blackKey, blackKey2, keyLabel, locatorBed: RollColor
        let accent, accentInk, loop: RollColor
        let hands: HandRamps
    }

    /// B · Editor (accent: signal orange; hands green / blue).
    struct Editor: Sendable {
        let background, gutter, octaveBand, blackKeyRow, grid, gridStrong, text, textStrong: RollColor
        let accent, accentInk, pedal, loop, viewport, whiteKey, blackKey, keyLabel: RollColor
        let hands: HandRamps
    }

    /// C · Ribbon (accent: violet; hands magenta / violet).
    struct Ribbon: Sendable {
        let background, background2, blackKeyRow, octaveLine, ink, now, pedal, pedalLine, contourDim: RollColor
        let accent, accentInk, labelBackground, loop, whiteKey, blackKey: RollColor
        let hands: HandRamps
    }

    /// The iOS system colours the prototype's chrome used (scrubber thumb, separators, fills).
    struct Chrome: Sendable {
        let background, label, secondaryLabel, separator, fill, thumb, shadow: RollColor
    }

    let isDark: Bool
    let waterfall: Waterfall
    let editor: Editor
    let ribbon: Ribbon
    let chrome: Chrome

    static func resolve(_ colorScheme: ColorScheme) -> RollPalette {
        colorScheme == .dark ? dark : light
    }

    static let light = RollPalette(
        isDark: false,
        waterfall: Waterfall(
            background: .hex(0xEEF1F5), background2: .hex(0xDFE4EB), blackKeyLane: .rgba(28, 40, 70, 0.05),
            octaveLine: .rgba(28, 40, 70, 0.16), secondLine: .rgba(28, 40, 70, 0.06),
            pedal: .hex(0x56657F), pedalOff: .rgba(28, 40, 70, 0.09), keyboardBed: .hex(0x2A2C31),
            whiteKey: .hex(0xFDFDFE), whiteKey2: .hex(0xE1E4EA), blackKey: .hex(0x24272D), blackKey2: .hex(0x454952),
            keyLabel: .rgba(28, 34, 52, 0.62), locatorBed: .hex(0xD3D8E0),
            accent: .hex(0xA52A36), accentInk: .hex(0xFFFFFF), loop: .rgba(165, 42, 54, 0.16),
            hands: HandRamps(left: [0xF4C8C6, 0xDF7F7C, 0xBD4045, 0x86101F], right: [0xE7D1B0, 0xC7943C, 0x94680F, 0x5F4106])),
        editor: Editor(
            background: .hex(0xFFFFFF), gutter: .hex(0xF5F6F7), octaveBand: .rgba(10, 40, 60, 0.025),
            blackKeyRow: .rgba(10, 40, 60, 0.045), grid: .rgba(0, 0, 0, 0.05), gridStrong: .rgba(0, 0, 0, 0.15),
            text: .rgba(20, 30, 35, 0.56), textStrong: .hex(0x1A2226), accent: .hex(0xD9480F), accentInk: .hex(0xFFFFFF),
            pedal: .rgba(26, 34, 38, 0.38), loop: .rgba(217, 72, 15, 0.11), viewport: .rgba(20, 30, 35, 0.07),
            whiteKey: .hex(0xFFFFFF), blackKey: .hex(0x2B3034), keyLabel: .rgba(20, 30, 35, 0.62),
            hands: HandRamps(left: [0xB5DAF1, 0x45AADE, 0x077BAB, 0x004E6F], right: [0xB7DFCC, 0x46B68C, 0x038660, 0x0A553D])),
        ribbon: Ribbon(
            background: .hex(0xF5F3F8), background2: .hex(0xE8E4F0), blackKeyRow: .rgba(60, 40, 120, 0.04),
            octaveLine: .rgba(42, 35, 64, 0.14), ink: .hex(0x2A2340), now: .hex(0x2A2340), pedal: .rgba(42, 35, 64, 0.06),
            pedalLine: .rgba(42, 35, 64, 0.42), contourDim: .rgba(42, 35, 64, 0.16), accent: .hex(0x5B3FD0),
            accentInk: .hex(0xFFFFFF), labelBackground: .rgba(255, 255, 255, 0.95), loop: .rgba(91, 63, 208, 0.14),
            whiteKey: .hex(0xFFFFFF), blackKey: .hex(0x2E2A3E),
            hands: HandRamps(left: [0xD0D0F5, 0x9793E6, 0x6B5FCA, 0x443493], right: [0xECC8DF, 0xD080B6, 0xAB448E, 0x781860])),
        chrome: Chrome(
            background: .hex(0xFFFFFF), label: .hex(0x0B0B0F), secondaryLabel: .rgba(60, 60, 67, 0.64),
            separator: .rgba(60, 60, 67, 0.2), fill: .rgba(118, 118, 128, 0.13), thumb: .hex(0xFFFFFF),
            shadow: .rgba(0, 0, 0, 0.12))
    )

    static let dark = RollPalette(
        isDark: true,
        waterfall: Waterfall(
            background: .hex(0x06080D), background2: .hex(0x101726), blackKeyLane: .rgba(150, 175, 230, 0.045),
            octaveLine: .rgba(150, 175, 230, 0.15), secondLine: .rgba(150, 175, 230, 0.055),
            pedal: .hex(0xC5D3F0), pedalOff: .rgba(150, 175, 230, 0.1), keyboardBed: .hex(0x000000),
            whiteKey: .hex(0xECEDF1), whiteKey2: .hex(0xB3B7C1), blackKey: .hex(0x0B0C10), blackKey2: .hex(0x2E313A),
            keyLabel: .rgba(20, 24, 36, 0.66), locatorBed: .hex(0x23262E),
            accent: .hex(0xE8646F), accentInk: .hex(0x1A0A0C), loop: .rgba(232, 100, 111, 0.22),
            hands: HandRamps(left: [0x5D2D2C, 0xBF5354, 0xFD9693, 0xFFE4E2], right: [0x513807, 0xA17003, 0xEFA810, 0xFEE8C6])),
        editor: Editor(
            background: .hex(0x0D0F10), gutter: .hex(0x16191A), octaveBand: .rgba(200, 240, 255, 0.02),
            blackKeyRow: .rgba(200, 240, 255, 0.04), grid: .rgba(255, 255, 255, 0.045), gridStrong: .rgba(255, 255, 255, 0.14),
            text: .rgba(225, 235, 235, 0.58), textStrong: .hex(0xE9EFEE), accent: .hex(0xFF922B), accentInk: .hex(0x1C0E02),
            pedal: .rgba(233, 239, 238, 0.4), loop: .rgba(255, 146, 43, 0.14), viewport: .rgba(233, 239, 238, 0.08),
            whiteKey: .hex(0xD5DADB), blackKey: .hex(0x1B1F21), keyLabel: .rgba(20, 30, 35, 0.66),
            hands: HandRamps(left: [0x0B425C, 0x0E84B7, 0x55C4FE, 0xD9EFFD], right: [0x0B4834, 0x0A9068, 0x1BD79E, 0xB9FDDE])),
        ribbon: Ribbon(
            background: .hex(0x0B0A12), background2: .hex(0x161328), blackKeyRow: .rgba(200, 190, 255, 0.04),
            octaveLine: .rgba(233, 230, 247, 0.13), ink: .hex(0xE9E6F7), now: .hex(0xF2EFFF), pedal: .rgba(233, 230, 247, 0.05),
            pedalLine: .rgba(233, 230, 247, 0.42), contourDim: .rgba(233, 230, 247, 0.16), accent: .hex(0xA891FF),
            accentInk: .hex(0x120E24), labelBackground: .rgba(26, 22, 42, 0.95), loop: .rgba(168, 145, 255, 0.18),
            whiteKey: .hex(0xD9D6E6), blackKey: .hex(0x100E1A),
            hands: HandRamps(left: [0x3A3760, 0x736BC9, 0xB0ADFE, 0xE9E9FC], right: [0x552D49, 0xAF5594, 0xFA8CD7, 0xFFE1F4])),
        chrome: Chrome(
            background: .hex(0x000000), label: .hex(0xF5F5F7), secondaryLabel: .rgba(235, 235, 245, 0.64),
            separator: .rgba(84, 84, 88, 0.6), fill: .rgba(118, 118, 128, 0.3), thumb: .hex(0xFFFFFF),
            shadow: .rgba(0, 0, 0, 0.4))
    )
}
