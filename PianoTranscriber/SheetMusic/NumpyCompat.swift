//
//  NumpyCompat.swift
//  PianoTranscriber
//
//  Reductions that reproduce numpy's floating-point summation order, so the Swift port of the
//  scorer's Python glue gives bit-identical features and scores.
//

import Foundation

/// numpy's pairwise summation (`pairwise_sum` in `loops_utils.h`), used by `np.sum`/`np.mean`
/// when reducing along a contiguous axis. Accumulates in `T`.
@inline(__always)
func numpyPairwiseSum<T: BinaryFloatingPoint>(_ a: UnsafeBufferPointer<T>, _ start: Int, _ n: Int, stride: Int = 1) -> T {
    if n < 8 {
        var res: T = -0.0
        for i in 0..<n { res += a[start + i * stride] }
        return res
    } else if n <= 128 {
        var r0 = a[start], r1 = a[start + stride], r2 = a[start + 2 * stride], r3 = a[start + 3 * stride]
        var r4 = a[start + 4 * stride], r5 = a[start + 5 * stride], r6 = a[start + 6 * stride], r7 = a[start + 7 * stride]
        var i = 8
        let blockEnd = n - n % 8
        while i < blockEnd {
            let b = start + i * stride
            r0 += a[b]; r1 += a[b + stride]; r2 += a[b + 2 * stride]; r3 += a[b + 3 * stride]
            r4 += a[b + 4 * stride]; r5 += a[b + 5 * stride]; r6 += a[b + 6 * stride]; r7 += a[b + 7 * stride]
            i += 8
        }
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n {
            res += a[start + i * stride]
            i += 1
        }
        return res
    } else {
        var n2 = n / 2
        n2 -= n2 % 8
        return numpyPairwiseSum(a, start, n2, stride: stride) + numpyPairwiseSum(a, start + n2 * stride, n - n2, stride: stride)
    }
}

func numpyPairwiseSum<T: BinaryFloatingPoint>(_ values: [T]) -> T {
    values.withUnsafeBufferPointer { numpyPairwiseSum($0, 0, $0.count) }
}

/// `np.mean` of a contiguous float array (pairwise sum, then one division).
func numpyMean<T: BinaryFloatingPoint>(_ values: [T]) -> T {
    numpyPairwiseSum(values) / T(values.count)
}

/// `_seq_mean_f64(values)` of midi-to-score's voice decoder: an explicit left-to-right float64 sum
/// (not Python 3.12's compensated `sum`), then one division.
func sequentialMean(_ values: [Double]) -> Double {
    var acc = 0.0
    for v in values { acc += v }
    return acc / Double(values.count)
}

/// Python 3.12's built-in `sum` of Python floats (start 0): the first value as is, then Neumaier's
/// compensated summation of the rest, the compensation added at the end when it is finite and
/// non-zero (CPython `builtin_sum_impl`). Not a sequential sum: `sum([1/12, 1/4, 1/2])` is
/// 0.8333333333333334, sequential addition gives 0.8333333333333333.
func pythonSum(_ values: [Double]) -> Double {
    guard var total = values.first else { return 0 }
    total = 0 + total   // `0 + x`: the int start, as Python adds it
    var c = 0.0
    for x in values.dropFirst() {
        let t = total + x
        if abs(total) >= abs(x) {
            c += (total - t) + x
        } else {
            c += (x - t) + total
        }
        total = t
    }
    if c != 0 && c.isFinite { total += c }
    return total
}

/// `_VOICE_TIE_EPS`: the tie-break epsilon of the voice decoder's lane symmetry breaking and pitch-EMA
/// penalties (v0.4.2).
let voiceTieEps = 1e-12

/// `np.clip(x, lo, hi)` of a value (and Python's `min(max(x, lo), hi)`): `x` itself when it is not
/// outside the bounds, so a -0.0 at a +0.0 bound stays -0.0 (numpy 2.x, every size and dtype); NaN
/// propagates.
@inline(__always)
func numpyClip<T: FloatingPoint>(_ x: T, _ lo: T, _ hi: T) -> T {
    x < lo ? lo : (x > hi ? hi : x)
}

/// Python's `x ** 2` on a float or a numpy float64 scalar: C `pow(x, 2.0)`, which Darwin's libm does not
/// always round as `x * x` (about 1 value in 750 differs in the last bit). numpy arrays square exactly
/// (`array ** 2` is `np.square`), so this is only for scalar `** 2`. Kept from the optimiser, which
/// would turn `pow(x, 2)` into `x * x`.
@_optimize(none)
func pyPow(_ x: Double, _ y: Double) -> Double { Foundation.pow(x, y) }

/// `x ** 2` for a Python float (see `pyPow`).
func pySquare(_ x: Double) -> Double { pyPow(x, 2) }

/// `np.median` of a float64 array.
func numpyMedian(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    let n = sorted.count
    if n % 2 == 1 { return sorted[n / 2] }
    return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
}

/// `np.hanning(m).astype(np.float32)`.
func numpyHanning(_ m: Int) -> [Float] {
    if m < 1 { return [] }
    if m == 1 { return [1] }
    let mm = Double(m)
    return (0..<m).map { k in
        let n = (1.0 - mm) + 2.0 * Double(k)
        return Float(0.5 + 0.5 * cos(Double.pi * n / (mm - 1)))
    }
}

/// Row-major float32 matrix (numpy `float32` 2-D array).
struct FloatMatrix: Sendable, Equatable {
    let rows: Int
    let cols: Int
    var values: [Float]

    init(rows: Int, cols: Int, repeating value: Float = 0) {
        self.rows = rows
        self.cols = cols
        values = Array(repeating: value, count: rows * cols)
    }

    init(rows: Int, cols: Int, values: [Float]) {
        precondition(values.count == rows * cols)
        self.rows = rows
        self.cols = cols
        self.values = values
    }

    subscript(r: Int, c: Int) -> Float {
        get { values[r * cols + c] }
        set { values[r * cols + c] = newValue }
    }

    /// `x[x == 0.0] = 0.0`: turns every IEEE-754 -0.0 into +0.0 (midi-to-score v0.4.2 does this at the
    /// end of the Model 1 frame, BeatMetre and Model 2 note-window feature encoders).
    mutating func canonicalizeZeros() {
        for i in values.indices where values[i] == 0 { values[i] = 0 }
    }
}

/// Stable sort (Swift's `sorted` is not guaranteed stable).
func stableSorted<T>(_ items: [T], by areInIncreasingOrder: (T, T) -> Bool) -> [T] {
    items.enumerated().sorted { a, b in
        if areInIncreasingOrder(a.element, b.element) { return true }
        if areInIncreasingOrder(b.element, a.element) { return false }
        return a.offset < b.offset
    }.map(\.element)
}
