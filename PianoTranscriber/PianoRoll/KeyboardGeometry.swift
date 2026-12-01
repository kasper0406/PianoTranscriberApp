//
//  KeyboardGeometry.swift
//  PianoTranscriber
//
//  Keyboard layout shared by every piano roll design: which keys are black, where each key sits
//  on a real keyboard, octave (C) labelling, and the 88-key locator. Pure value types, no drawing.
//

import CoreGraphics
import Foundation

/// Facts about the 88-key piano (MIDI 21 A0 … 108 C8).
///
/// Positions are in *white-key units*: A0 spans `0..<1`, B0 `1..<2`, …, C8 `51..<52`. A black key
/// is centred slightly off the boundary between its white neighbours, as on a real keyboard.
enum PianoKeys {
    static let lowest = 21
    static let highest = 108
    static let range = lowest...highest
    static let middleC = 60
    static let whiteKeyCount = 52

    private static let blackPitchClasses: Set<Int> = [1, 3, 6, 8, 10]
    private static let names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

    static func isBlack(_ key: Int) -> Bool {
        blackPitchClasses.contains(((key % 12) + 12) % 12)
    }

    static func isC(_ key: Int) -> Bool { key % 12 == 0 }

    /// `C4`, `F♯3`, `B♭5`: pitch-class name plus octave (middle C is C4).
    static func name(_ key: Int) -> String {
        let pitchClass = ((key % 12) + 12) % 12
        let octave = Int((Double(key) / 12).rounded(.down)) - 1
        return names[pitchClass] + String(octave)
    }

    /// Centre of every MIDI key 0…127 in white-key units (keys outside the piano are clamped to its ends).
    static let whiteCenters: [Double] = {
        let blackOffsets: [Int: Double] = [1: -0.1, 3: 0.1, 6: -0.12, 8: 0, 10: 0.12]
        var centers = [Double](repeating: 0, count: 128)
        var white = 0.0
        for key in lowest...highest {
            if let offset = blackOffsets[key % 12] {
                centers[key] = white + offset
            } else {
                centers[key] = white + 0.5
                white += 1
            }
        }
        for key in 0..<lowest { centers[key] = centers[lowest] }
        for key in (highest + 1)..<128 { centers[key] = centers[highest] }
        return centers
    }()

    static func whiteCenter(_ key: Int) -> Double {
        whiteCenters[min(max(key, 0), 127)]
    }

    /// Half the width of a key in white-key units, for span calculations.
    static func halfWidth(_ key: Int) -> Double { isBlack(key) ? 0.4 : 0.5 }

    /// The white-key interval covered by keys `low...high` (both edges included).
    static func span(of keys: ClosedRange<Int>) -> ClosedRange<Double> {
        (whiteCenter(keys.lowerBound) - halfWidth(keys.lowerBound))...(whiteCenter(keys.upperBound) + halfWidth(keys.upperBound))
    }

    /// White-key index (0…51) of a white key.
    static func whiteIndex(_ key: Int) -> Int { Int(whiteCenter(key).rounded(.down)) }

    /// The 52 white keys, bass to treble (`whiteKeys[whiteIndex(k)] == k`).
    static let whiteKeys: [Int] = range.filter { !isBlack($0) }
}

/// Lays out a run of piano keys along one axis of the view.
///
/// `horizontal`: bass on the left (Waterfall). `vertical`: treble at the top (Editor, Ribbon
/// gutters). The visible range is in white-key units and may be fractional (zooming/panning).
struct KeyboardGeometry: Equatable, Sendable {
    enum Axis: Sendable { case horizontal, vertical }

    /// Width of a black key relative to a white key.
    static let blackKeyWidthRatio = 0.58
    /// Length of a black key relative to a white key.
    static let blackKeyLengthRatio = 0.63

    var axis: Axis
    /// Visible white-key interval (e.g. `0...52` for all 88 keys).
    var visibleRange: ClosedRange<Double>
    /// Start of the keyboard along its axis, in points.
    var origin: CGFloat
    /// Length of the keyboard along its axis, in points.
    var length: CGFloat

    init(axis: Axis = .horizontal, visibleRange: ClosedRange<Double>, origin: CGFloat = 0, length: CGFloat) {
        self.axis = axis
        let span = max(visibleRange.upperBound - visibleRange.lowerBound, 0.01)
        self.visibleRange = visibleRange.lowerBound...(visibleRange.lowerBound + span)
        self.origin = origin
        self.length = length
    }

    var span: Double { visibleRange.upperBound - visibleRange.lowerBound }

    /// Size of one white key along the axis, in points.
    var whiteKeyExtent: CGFloat { length / CGFloat(span) }

    /// Size of one octave along the axis, in points.
    var octaveExtent: CGFloat { whiteKeyExtent * 7 }

    /// Point along the axis of a white-key coordinate.
    func position(ofWhiteCoordinate w: Double) -> CGFloat {
        switch axis {
        case .horizontal: origin + CGFloat(w - visibleRange.lowerBound) * whiteKeyExtent
        case .vertical: origin + CGFloat(visibleRange.upperBound - w) * whiteKeyExtent
        }
    }

    /// White-key coordinate at a point along the axis.
    func whiteCoordinate(at position: CGFloat) -> Double {
        let offset = Double((position - origin) / whiteKeyExtent)
        switch axis {
        case .horizontal: return visibleRange.lowerBound + offset
        case .vertical: return visibleRange.upperBound - offset
        }
    }

    /// Centre of a key along the axis.
    func center(of key: Int) -> CGFloat { position(ofWhiteCoordinate: PianoKeys.whiteCenter(key)) }

    /// Extent of a key along the axis (`width` for black keys uses `blackKeyWidthRatio`).
    func keyExtent(_ key: Int) -> CGFloat {
        PianoKeys.isBlack(key) ? whiteKeyExtent * Self.blackKeyWidthRatio : whiteKeyExtent
    }

    /// The key's rectangle. `depthStart`/`depth` describe the keyboard across the axis (for a
    /// horizontal keyboard: its top and height). Black keys are `blackKeyLengthRatio` as long.
    func keyRect(_ key: Int, depthStart: CGFloat, depth: CGFloat) -> CGRect {
        let extent = keyExtent(key)
        let start = center(of: key) - extent / 2
        let keyDepth = PianoKeys.isBlack(key) ? depth * Self.blackKeyLengthRatio : depth
        switch axis {
        case .horizontal:
            return CGRect(x: start, y: depthStart, width: extent, height: keyDepth)
        case .vertical:
            return CGRect(x: depthStart, y: start, width: keyDepth, height: extent)
        }
    }

    /// Piano keys at least partly inside the visible range.
    var visibleKeys: ClosedRange<Int> {
        var low = PianoKeys.lowest
        while low < PianoKeys.highest, PianoKeys.whiteCenter(low) + PianoKeys.halfWidth(low) <= visibleRange.lowerBound { low += 1 }
        var high = PianoKeys.highest
        while high > low, PianoKeys.whiteCenter(high) - PianoKeys.halfWidth(high) >= visibleRange.upperBound { high -= 1 }
        return low...high
    }

    /// The key under a point: black keys win within their length, otherwise the white key.
    /// `along` is the coordinate on the keyboard axis; `across` the coordinate across it,
    /// measured from the keys' attached end (`0` = where black keys start).
    func key(along: CGFloat, across: CGFloat, depth: CGFloat) -> Int? {
        if across >= 0, across < depth * Self.blackKeyLengthRatio {
            for key in visibleKeys where PianoKeys.isBlack(key) {
                if abs(along - center(of: key)) <= keyExtent(key) / 2 { return key }
            }
        }
        let w = whiteCoordinate(at: along)
        guard w >= 0, w < Double(PianoKeys.whiteKeyCount) else { return nil }
        return PianoKeys.whiteKeys[Int(w.rounded(.down))]
    }

    /// The Cs to label in the visible range. See `OctaveLabels`.
    func labelledCs(labelExtent: CGFloat) -> [Int] {
        OctaveLabels.labelledCs(in: visibleKeys, octaveExtent: octaveExtent, labelExtent: labelExtent)
    }
}

/// Octave labelling: every C gets a label while there is room; when octaves get too small the
/// labels thin out (every 2nd, 3rd … C) instead of shrinking. Middle C is always labelled.
enum OctaveLabels {
    /// Room one label needs along the keyboard axis at the default text size, in points.
    static let defaultLabelExtent: CGFloat = 26

    /// Label every `stride`-th C.
    static func stride(octaveExtent: CGFloat, labelExtent: CGFloat = defaultLabelExtent) -> Int {
        guard octaveExtent > 0 else { return Int.max }
        return max(1, Int((labelExtent / octaveExtent).rounded(.up)))
    }

    /// Whether C `key` is labelled at `stride` (the strides are aligned on middle C).
    static func isLabelled(_ key: Int, stride: Int) -> Bool {
        guard PianoKeys.isC(key) else { return false }
        if key == PianoKeys.middleC { return true }
        guard stride > 0, stride < Int.max else { return false }
        return (key / 12 - PianoKeys.middleC / 12) % stride == 0
    }

    static func labelledCs(in keys: ClosedRange<Int>, octaveExtent: CGFloat, labelExtent: CGFloat = defaultLabelExtent) -> [Int] {
        let stride = stride(octaveExtent: octaveExtent, labelExtent: labelExtent)
        return keys.filter { isLabelled($0, stride: stride) }
    }
}

/// The 88-key overview strip: the whole keyboard in a small rectangle, with the visible window.
struct KeyLocator: Equatable, Sendable {
    var axis: KeyboardGeometry.Axis
    /// The strip's rectangle in view coordinates.
    var rect: CGRect

    private var keyboard: KeyboardGeometry {
        switch axis {
        case .horizontal:
            KeyboardGeometry(axis: .horizontal, visibleRange: 0...Double(PianoKeys.whiteKeyCount), origin: rect.minX, length: rect.width)
        case .vertical:
            KeyboardGeometry(axis: .vertical, visibleRange: 0...Double(PianoKeys.whiteKeyCount), origin: rect.minY, length: rect.height)
        }
    }

    var whiteKeyExtent: CGFloat { keyboard.whiteKeyExtent }

    func center(of key: Int) -> CGFloat { keyboard.center(of: key) }

    /// Rectangle of a key inside the strip (black keys are shorter, as on the keyboard).
    func keyRect(_ key: Int) -> CGRect {
        switch axis {
        case .horizontal: keyboard.keyRect(key, depthStart: rect.minY, depth: rect.height)
        case .vertical: keyboard.keyRect(key, depthStart: rect.minX, depth: rect.width)
        }
    }

    /// The frame marking a visible white-key window.
    func window(_ range: ClosedRange<Double>) -> CGRect {
        let a = keyboard.position(ofWhiteCoordinate: range.lowerBound)
        let b = keyboard.position(ofWhiteCoordinate: range.upperBound)
        switch axis {
        case .horizontal: return CGRect(x: min(a, b), y: rect.minY, width: abs(b - a), height: rect.height)
        case .vertical: return CGRect(x: rect.minX, y: min(a, b), width: rect.width, height: abs(b - a))
        }
    }

    /// White-key coordinate under a point along the strip.
    func whiteCoordinate(at point: CGPoint) -> Double {
        keyboard.whiteCoordinate(at: axis == .horizontal ? point.x : point.y)
    }
}
