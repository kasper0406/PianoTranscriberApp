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

/// `np.clip(x, lo, hi)` of a value (and Python's `min(max(x, lo), hi)`): `x` itself when it is not
/// outside the bounds, so a -0.0 at a +0.0 bound stays -0.0 (numpy 2.x, every size and dtype); NaN
/// propagates.
@inline(__always)
func numpyClip<T: FloatingPoint>(_ x: T, _ lo: T, _ hi: T) -> T {
    x < lo ? lo : (x > hi ? hi : x)
}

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

/// `np.argsort(v)` with numpy's default `quicksort` kind on a non-x86 build (`aquicksort_`: median-of-3
/// introsort, insertion sort below 16 elements), including its order among equal values. Limited to 32
/// values, where numpy's heapsort fallback cannot trigger. NaN-free input.
func numpyArgsortQuick(_ v: [Double]) -> [Int] {
    let n = v.count
    precondition(n <= 32, "numpyArgsortQuick: the heapsort fallback is not ported")
    var t = Array(0..<n)
    if n < 2 { return t }
    var stack: [(Int, Int)] = []
    var pl = 0, pr = n - 1
    while true {
        while pr - pl > 15 {
            let pm = pl + ((pr - pl) >> 1)
            if v[t[pm]] < v[t[pl]] { t.swapAt(pm, pl) }
            if v[t[pr]] < v[t[pm]] { t.swapAt(pr, pm) }
            if v[t[pm]] < v[t[pl]] { t.swapAt(pm, pl) }
            let vp = v[t[pm]]
            var pi = pl, pj = pr - 1
            t.swapAt(pm, pj)
            while true {
                repeat { pi += 1 } while v[t[pi]] < vp
                repeat { pj -= 1 } while vp < v[t[pj]]
                if pi >= pj { break }
                t.swapAt(pi, pj)
            }
            t.swapAt(pi, pr - 1)
            if pi - pl < pr - pi {
                stack.append((pi + 1, pr))
                pr = pi - 1
            } else {
                stack.append((pl, pi - 1))
                pl = pi + 1
            }
        }
        if pl < pr {
            for pi in (pl + 1)...pr {
                let vi = t[pi]
                let vpv = v[vi]
                var pj = pi
                while pj > pl && vpv < v[t[pj - 1]] {
                    t[pj] = t[pj - 1]
                    pj -= 1
                }
                t[pj] = vi
            }
        }
        guard let top = stack.popLast() else { break }
        (pl, pr) = top
    }
    return t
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
}

/// Stable sort (Swift's `sorted` is not guaranteed stable).
func stableSorted<T>(_ items: [T], by areInIncreasingOrder: (T, T) -> Bool) -> [T] {
    items.enumerated().sorted { a, b in
        if areInIncreasingOrder(a.element, b.element) { return true }
        if areInIncreasingOrder(b.element, a.element) { return false }
        return a.offset < b.offset
    }.map(\.element)
}
