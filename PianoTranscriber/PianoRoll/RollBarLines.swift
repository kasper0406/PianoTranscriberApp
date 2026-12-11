//
//  RollBarLines.swift
//  PianoTranscriber
//
//  How the roll designs draw the printed score's bars (`ScoreBars`): which bars carry a number
//  at the current zoom, and the number's label.
//

import SwiftUI

enum RollBarLines {
    /// A bar's number, with its time signature after it where that changes ("23  3/4").
    static func label(_ bar: ScoreBar, showsTimeSignature: Bool, size: CGFloat) -> Text {
        let number = Text(verbatim: "\(bar.printedNumber)").font(.system(size: size, weight: .semibold).monospacedDigit())
        guard showsTimeSignature else { return number }
        let signature = Text(verbatim: bar.timeSignatureLabel).font(.system(size: size * 0.9, weight: .regular))
        return Text("\(number)  \(signature)")
    }

    /// How many bars apart numbered bars are: every bar, or every 2nd, 4th, 8th … bar (numbers
    /// divisible by it, and bar 1) when bars are drawn closer than `minimumSpacing` points.
    static func numberStride(barSpacing: CGFloat, minimumSpacing: CGFloat) -> Int {
        guard barSpacing > 0, barSpacing.isFinite else { return 1024 }
        var stride = 1
        while CGFloat(stride) * barSpacing < minimumSpacing, stride < 1024 { stride *= 2 }
        return stride
    }

    static func isNumbered(_ bar: ScoreBar, stride: Int) -> Bool {
        !bar.isPickup && (bar.printedNumber == 1 || bar.printedNumber % stride == 0)
    }

    /// The median length in seconds of the (up to 9) full bars around bar `index`, so one short
    /// or long bar does not change which bars are numbered. Allocation-free.
    static func typicalBarLength(_ bars: ScoreBars, near index: Int) -> Double {
        let all = bars.bars
        guard !all.isEmpty else { return 0 }
        let center = min(max(0, index), all.count - 1)
        let lo = max(0, center - 4)
        let hi = min(all.count, lo + 9)
        var lengths: (Double, Double, Double, Double, Double, Double, Double, Double, Double) = (0, 0, 0, 0, 0, 0, 0, 0, 0)
        var count = 0
        withUnsafeMutableBytes(of: &lengths) { raw in
            let buffer = raw.bindMemory(to: Double.self)
            for i in lo..<hi where !all[i].isPickup {
                buffer[count] = all[i].end - all[i].start
                count += 1
            }
            // Insertion sort of at most 9 values.
            if count > 1 {
                for i in 1..<count {
                    let value = buffer[i]
                    var j = i - 1
                    while j >= 0, buffer[j] > value {
                        buffer[j + 1] = buffer[j]
                        j -= 1
                    }
                    buffer[j + 1] = value
                }
            }
        }
        guard count > 0 else { return all[center].end - all[center].start }
        return withUnsafeBytes(of: &lengths) { $0.bindMemory(to: Double.self)[count / 2] }
    }
}
