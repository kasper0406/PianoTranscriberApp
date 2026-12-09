//
//  AudioLoader.swift
//  PianoTranscriber
//

import Accelerate
import AVFoundation
import Foundation

/// Audio prepared for the model: two channels at the model sample rate, plus the gain that
/// normalises the whole clip (applied when the model windows are filled).
struct PreparedAudio: Sendable {
    let left: [Float]
    /// `nil` when the source was mono or downmixed from more than two channels (right == left).
    let right: [Float]?
    let sampleRate: Double
    /// Whole-clip normalisation gain, see `AudioLoader.normalizationGain`.
    let gain: Double

    var sampleCount: Int { left.count }

    init(left: [Float], right: [Float]?, sampleRate: Double) {
        self.left = left
        self.right = right
        self.sampleRate = sampleRate
        self.gain = AudioLoader.normalizationGain(left: left, right: right ?? left)
    }

    /// Writes `count` normalised Float16 samples of `channel` (0 = left, 1 = right) starting at sample
    /// `start` to `destination` (element stride `stride`), zero-padding past the end of the audio.
    func writeWindow(channel: Int, start: Int, count: Int, to destination: UnsafeMutablePointer<Float16>, stride: Int) {
        let source = channel == 0 ? left : (right ?? left)
        let gain = self.gain
        source.withUnsafeBufferPointer { samples in
            let available = max(0, min(count, samples.count - start))
            for i in 0..<available {
                destination[i * stride] = Float16(Double(samples[start + i]) * gain)
            }
            for i in available..<count {
                destination[i * stride] = 0
            }
        }
    }
}

/// Decodes and resamples audio files into `PreparedAudio`, matching the reference preprocessing in
/// audio-to-midi `rust-plugins/src/python.rs` (`generate_raw_audio_using_ffmpeg_piped`,
/// `normalize_stereo_samples`) and `rust-plugins/src/distractor.rs` (`read_plain_wav`):
/// - mono is duplicated to both channels (0 dB, no pan law); microphone recordings are mono where
///   the device or microphone cannot record stereo,
/// - stereo is kept as left/right, in file order, also when one channel is silent (since v0.4.0
///   the model's front end runs on each channel separately, so left must stay channel 0),
/// - more than two channels are downmixed to the mean of all channels and duplicated,
/// - the whole clip is scaled to unit RMS over both channels unless its peak is <= 0.05.
enum AudioLoader {
    /// Frames read from the source file per conversion step; bounds the memory used at the source sample rate.
    static let chunkFrames: AVAudioFrameCount = 32_768
    /// Longest input accepted (20 minutes), for recordings and imports alike. Only checked before
    /// a transcription: transcriptions already in the library open, play and score whatever
    /// their length.
    static let maximumDuration: TimeInterval = 20 * 60

    static func load(url: URL, sampleRate targetSampleRate: Double, maximumDuration: TimeInterval = AudioLoader.maximumDuration) throws -> PreparedAudio {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw TranscriptionError.audioReadFailed(error)
        }
        let inputFormat = file.processingFormat
        let channelCount = Int(inputFormat.channelCount)
        guard channelCount > 0, file.length > 0 else {
            throw TranscriptionError.emptyAudio
        }
        // Preflight from the header, before anything is allocated for the samples.
        let duration = Double(file.length) / inputFormat.sampleRate
        guard duration <= maximumDuration else {
            throw TranscriptionError.audioTooLong(duration: duration, limit: maximumDuration)
        }

        // > 2 channels are downmixed to mono before any conversion (AVAudioFormat cannot describe a
        // > 2-channel converter output without a channel layout).
        let downmix = channelCount > 2
        guard let monoFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inputFormat.sampleRate, channels: 1, interleaved: false) else {
            throw TranscriptionError.resamplingFailed(nil)
        }
        let modelInputFormat = downmix ? monoFormat : inputFormat

        var left: [Float] = []
        var right: [Float] = []
        let expectedFrames = Int(ceil(Double(file.length) * targetSampleRate / inputFormat.sampleRate)) + 1024
        left.reserveCapacity(expectedFrames)
        if channelCount == 2 {
            right.reserveCapacity(expectedFrames)
        }

        let consume = { (buffer: AVAudioPCMBuffer) in
            appendChannels(of: buffer, left: &left, right: &right)
        }

        guard let readBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: chunkFrames),
              let downmixBuffer = downmix ? AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: chunkFrames) : readBuffer else {
            throw TranscriptionError.resamplingFailed(nil)
        }
        let nextInput = { () throws -> AVAudioPCMBuffer? in
            guard file.framePosition < file.length else { return nil }
            do {
                try file.read(into: readBuffer, frameCount: chunkFrames)
            } catch {
                throw TranscriptionError.audioReadFailed(error)
            }
            guard readBuffer.frameLength > 0 else { return nil }
            if downmix {
                downmixToMono(readBuffer, into: downmixBuffer)
                return downmixBuffer
            }
            return readBuffer
        }

        if inputFormat.sampleRate == targetSampleRate {
            while let buffer = try nextInput() {
                try Task.checkCancellation()
                consume(buffer)
            }
        } else {
            guard let outputFormat = AVAudioFormat(
                    commonFormat: .pcmFormatFloat32,
                    sampleRate: targetSampleRate,
                    channels: modelInputFormat.channelCount,
                    interleaved: false),
                  let converter = AVAudioConverter(from: modelInputFormat, to: outputFormat) else {
                throw TranscriptionError.resamplingFailed(nil)
            }
            // Windowed-sinc quality, comparable to the reference resampler (distractor.rs `resample_1d_rate`).
            converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
            try convert(using: converter, nextInput: nextInput, consume: consume)
        }

        return PreparedAudio(left: left, right: channelCount == 2 ? right : nil, sampleRate: targetSampleRate)
    }

    /// Streams buffers from `nextInput` (nil = end of input) through `converter`, handing each
    /// converted chunk to `consume`. Conversion errors are surfaced as `TranscriptionError.resamplingFailed`.
    static func convert(
        using converter: AVAudioConverter,
        nextInput: () throws -> AVAudioPCMBuffer?,
        consume: (AVAudioPCMBuffer) throws -> Void
    ) throws {
        let ratio = converter.outputFormat.sampleRate / converter.inputFormat.sampleRate
        let outputCapacity = AVAudioFrameCount(ceil(Double(chunkFrames) * ratio)) + 1024
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: outputCapacity) else {
            throw TranscriptionError.resamplingFailed(nil)
        }

        try withoutActuallyEscaping(nextInput) { nextInput in
            var inputEnded = false
            var inputError: Error?
            while true {
                try Task.checkCancellation()
                outputBuffer.frameLength = 0
                var conversionError: NSError?
                let status = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
                    if inputEnded {
                        outStatus.pointee = .endOfStream
                        return nil
                    }
                    do {
                        if let buffer = try nextInput() {
                            outStatus.pointee = .haveData
                            return buffer
                        }
                    } catch {
                        inputError = error
                    }
                    inputEnded = true
                    outStatus.pointee = .endOfStream
                    return nil
                }
                if let inputError {
                    throw inputError
                }
                if status == .error || conversionError != nil {
                    throw TranscriptionError.resamplingFailed(conversionError)
                }
                if outputBuffer.frameLength > 0 {
                    try consume(outputBuffer)
                }
                if status == .endOfStream || (inputEnded && outputBuffer.frameLength == 0) {
                    return
                }
            }
        }
    }

    private static func sanitized(_ value: Float) -> Float { value.isFinite ? value : 0 }

    /// Appends one chunk to the model channels: mono → left only, stereo → left/right.
    /// (More than two channels were already downmixed by `downmixToMono`.)
    /// Non-finite samples become 0, as in distractor.rs `read_plain_wav`.
    private static func appendChannels(of buffer: AVAudioPCMBuffer, left: inout [Float], right: inout [Float]) {
        guard let data = buffer.floatChannelData else { return }
        let frames = Int(buffer.frameLength)
        left.append(contentsOf: UnsafeBufferPointer(start: data[0], count: frames).lazy.map(sanitized))
        if buffer.format.channelCount == 2 {
            right.append(contentsOf: UnsafeBufferPointer(start: data[1], count: frames).lazy.map(sanitized))
        }
    }

    /// Writes the mean of all channels of `source` into the mono buffer `destination`
    /// (distractor.rs `read_plain_wav`), with non-finite samples counted as 0.
    /// Note: a plain mean, unlike ffmpeg's layout-aware downmix (e.g. LFE handling) in the reference.
    private static func downmixToMono(_ source: AVAudioPCMBuffer, into destination: AVAudioPCMBuffer) {
        guard let data = source.floatChannelData, let mono = destination.floatChannelData?[0] else { return }
        let channelCount = Int(source.format.channelCount)
        let frames = Int(min(source.frameLength, destination.frameCapacity))
        let scale = 1 / Float(channelCount)
        for frame in 0..<frames {
            var sum: Float = 0
            for channel in 0..<channelCount {
                sum += sanitized(data[channel][frame])
            }
            mono[frame] = sum * scale
        }
        destination.frameLength = AVAudioFrameCount(frames)
    }

    /// Whole-clip normalisation gain from `normalize_stereo_samples` (rust-plugins/src/python.rs):
    /// no change if the peak over both channels is <= 0.05 (or the clip is empty), otherwise
    /// `1 / sqrt(mean of squares over all samples of both channels)` so the clip has unit RMS.
    static func normalizationGain(left: [Float], right: [Float]) -> Double {
        let count = min(left.count, right.count)
        guard count > 0 else { return 1 }
        let peak = max(vDSP.maximumMagnitude(left), vDSP.maximumMagnitude(right))
        guard peak.isFinite, peak > 0.05 else { return 1 }

        // Accumulate in Double over Float chunks to keep precision on long clips.
        var sumOfSquares = 0.0
        let chunk = 4096
        left.withUnsafeBufferPointer { l in
            right.withUnsafeBufferPointer { r in
                var start = 0
                while start < count {
                    let n = min(chunk, count - start)
                    sumOfSquares += Double(vDSP.sumOfSquares(UnsafeBufferPointer(rebasing: l[start..<(start + n)])))
                    sumOfSquares += Double(vDSP.sumOfSquares(UnsafeBufferPointer(rebasing: r[start..<(start + n)])))
                    start += n
                }
            }
        }
        let variance = sumOfSquares / Double(2 * count)
        guard variance > 0, variance.isFinite else { return 1 }
        return (1 / variance).squareRoot()
    }
}
