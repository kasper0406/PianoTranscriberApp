//
//  Transcriber.swift
//  PianoTranscriber
//

import CoreML
import Foundation
import Observation

/// Runs the audio → model → decoder pipeline off the main thread.
actor TranscriptionEngine {
    /// Model sample rate (not stored in the CoreML package; contract of the audio-to-midi export).
    static let sampleRate = 16_000.0
    /// Identifies the bundled model (Phase 22, step 100k EMA export). Stored with every saved
    /// transcription so results can be found and re-transcribed after a model update.
    static let modelIdentifier = "phase22-100k"
    /// Overlap between consecutive 5 s windows.
    static let overlapSeconds = 0.5
    /// Windows per CoreML batch prediction; bounds input/output memory per step.
    static let batchSize = 8

    private let modelURL: URL?
    private let computeUnits: MLComputeUnits
    private var loadedModel: LoadedModel?

    init(modelURL: URL? = Bundle.main.url(forResource: "Audio2Midi", withExtension: "mlmodelc"),
         computeUnits: MLComputeUnits = .cpuAndNeuralEngine) {
        self.modelURL = modelURL
        self.computeUnits = computeUnits
    }

    func transcribe(
        _ audioFileUrl: URL,
        progress: @escaping @MainActor @Sendable (InferenceProgress) -> Void
    ) async throws -> Transcription {
        try MidiDecoder.checkAPIVersion()
        await progress(.loadingAudio)

        let model = try loadModelIfNeeded()
        let audio = try Self.loadAudio(audioFileUrl)
        try Task.checkCancellation()

        let layout = WindowLayout(
            windowSamples: model.windowSamples,
            overlapSamples: Int((Self.overlapSeconds * Self.sampleRate).rounded()),
            framesPerWindow: model.framesPerWindow,
            sampleRate: Self.sampleRate
        )
        let numWindows = layout.numberOfWindows(totalSamples: audio.sampleCount)
        var heads = ModelOutputHeads(numWindows: numWindows, framesPerWindow: model.framesPerWindow, pedalChannels: model.pedalChannels)

        await progress(.inferring(0))
        var window = 0
        while window < numWindows {
            try Task.checkCancellation()
            let batch = window..<min(numWindows, window + Self.batchSize)
            try autoreleasepool {
                try model.predict(windows: batch, audio: audio, layout: layout, into: &heads)
            }
            window = batch.upperBound
            await progress(.inferring(Double(window) / Double(numWindows)))
        }

        try Task.checkCancellation()
        await progress(.eventizing)
        let decoded = try MidiDecoder.decode(
            heads,
            overlap: layout.overlapDuration,
            secondsPerFrame: layout.secondsPerFrame,
            validFrames: layout.validFrames(validSamples: audio.sampleCount)
        )
        // Decoding is synchronous and not interruptible; honour a cancel that arrived meanwhile.
        try Task.checkCancellation()
        return Transcription(audioFileUrl: audioFileUrl, notes: decoded.notes, pedals: decoded.pedals)
    }

    /// `url` must be readable without security-scoped access: the library always transcribes
    /// its own copy of the audio inside the app container.
    private static func loadAudio(_ url: URL) throws -> PreparedAudio {
        let audio = try AudioLoader.load(url: url, sampleRate: sampleRate)
        guard audio.sampleCount > 0 else { throw TranscriptionError.emptyAudio }
        return audio
    }

    private func loadModelIfNeeded() throws -> LoadedModel {
        if let loadedModel {
            return loadedModel
        }
        guard let modelURL else { throw TranscriptionError.modelNotFound }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model: MLModel
        do {
            model = try MLModel(contentsOf: modelURL, configuration: configuration)
        } catch {
            throw TranscriptionError.incompatibleModel(error.localizedDescription)
        }
        let loaded = try LoadedModel(model)
        loadedModel = loaded
        return loaded
    }
}

/// A CoreML model validated against the expected contract, with shapes read from its description:
/// input `samples` (…, 2, windowSamples); outputs `onset`/`offset`/`frame`/`velocity` (…, frames, 88)
/// and `pedal` (…, frames, 3).
private struct LoadedModel {
    let model: MLModel
    let inputName: String
    let inputShape: [NSNumber]
    let inputDataType: MLMultiArrayDataType
    let windowSamples: Int
    let framesPerWindow: Int
    let pedalChannels: Int

    init(_ model: MLModel) throws {
        let description = model.modelDescription
        let inputs = description.inputDescriptionsByName
        guard let input = inputs["samples"] ?? (inputs.count == 1 ? inputs.values.first : nil),
              let inputConstraint = input.multiArrayConstraint else {
            throw TranscriptionError.incompatibleModel("expected a multi-array input named 'samples'")
        }
        let shape = inputConstraint.shape.map(\.intValue)
        guard shape.count >= 2, shape[shape.count - 2] == 2, shape.dropLast(2).allSatisfy({ $0 == 1 }),
              let windowSamples = shape.last, windowSamples > 0 else {
            throw TranscriptionError.incompatibleModel("unexpected input shape \(shape)")
        }
        guard inputConstraint.dataType == .float16 || inputConstraint.dataType == .float32 else {
            throw TranscriptionError.incompatibleModel("unsupported input data type")
        }

        var frames: Int?
        var pedalChannels = 0
        for head in ModelOutputHeads.Head.allCases {
            guard let output = description.outputDescriptionsByName[head.featureName],
                  let constraint = output.multiArrayConstraint else {
                throw TranscriptionError.incompatibleModel("missing output '\(head.featureName)'")
            }
            let outputShape = constraint.shape.map(\.intValue)
            guard outputShape.count >= 2, outputShape.dropLast(2).allSatisfy({ $0 == 1 }) else {
                throw TranscriptionError.incompatibleModel("unexpected shape \(outputShape) for '\(head.featureName)'")
            }
            let headFrames = outputShape[outputShape.count - 2]
            let channels = outputShape[outputShape.count - 1]
            if head == .pedal {
                pedalChannels = channels
            } else if channels != pianoKeyCount {
                throw TranscriptionError.incompatibleModel("'\(head.featureName)' has \(channels) channels, expected \(pianoKeyCount)")
            }
            if let frames, frames != headFrames {
                throw TranscriptionError.incompatibleModel("output heads disagree on frames per window")
            }
            frames = headFrames
        }
        guard let frames, frames > 0 else {
            throw TranscriptionError.incompatibleModel("no output frames")
        }

        self.model = model
        self.inputName = input.name
        self.inputShape = inputConstraint.shape
        self.inputDataType = inputConstraint.dataType
        self.windowSamples = windowSamples
        self.framesPerWindow = frames
        self.pedalChannels = pedalChannels
    }

    func predict(windows: Range<Int>, audio: PreparedAudio, layout: WindowLayout, into heads: inout ModelOutputHeads) throws {
        let inputs: [MLFeatureProvider] = try windows.map { index in
            let array = try MLMultiArray(shape: inputShape, dataType: inputDataType)
            fill(array, audio: audio, start: layout.windowStartSample(index))
            return try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: array)])
        }

        let outputs: MLBatchProvider
        do {
            outputs = try model.predictions(fromBatch: MLArrayBatchProvider(array: inputs))
        } catch {
            throw TranscriptionError.predictionFailed(error)
        }
        guard outputs.count == inputs.count else {
            throw TranscriptionError.incompatibleModel("batch prediction returned \(outputs.count) results for \(inputs.count) inputs")
        }

        for (offset, window) in windows.enumerated() {
            let features = outputs.features(at: offset)
            for head in ModelOutputHeads.Head.allCases {
                guard let array = features.featureValue(for: head.featureName)?.multiArrayValue else {
                    throw TranscriptionError.incompatibleModel("prediction is missing '\(head.featureName)'")
                }
                try store(array, head: head, window: window, into: &heads)
            }
        }
    }

    /// Writes the window's normalised samples into the input array through raw pointers.
    /// Uses the strides passed to `withUnsafeMutableBytes`: they describe the actual backing
    /// buffer, which can differ from `array.strides`.
    private func fill(_ array: MLMultiArray, audio: PreparedAudio, start: Int) {
        let count = windowSamples
        func channelAndSampleStride(_ strides: [Int]) -> (channel: Int, sample: Int) {
            (strides[strides.count - 2], strides[strides.count - 1])
        }
        switch array.dataType {
        case .float16:
            array.withUnsafeMutableBytes { raw, strides in
                let (channelStride, sampleStride) = channelAndSampleStride(strides)
                let base = raw.bindMemory(to: Float16.self).baseAddress!
                for channel in 0..<2 {
                    audio.writeWindow(channel: channel, start: start, count: count,
                                      to: base + channel * channelStride, stride: sampleStride)
                }
            }
        default:
            // Float32 input: stage through a Float16 buffer to keep identical rounding.
            var staging = [Float16](repeating: 0, count: count)
            array.withUnsafeMutableBytes { raw, strides in
                let (channelStride, sampleStride) = channelAndSampleStride(strides)
                let base = raw.bindMemory(to: Float32.self).baseAddress!
                for channel in 0..<2 {
                    staging.withUnsafeMutableBufferPointer { buffer in
                        audio.writeWindow(channel: channel, start: start, count: count, to: buffer.baseAddress!, stride: 1)
                    }
                    for i in 0..<count {
                        base[channel * channelStride + i * sampleStride] = Float32(staging[i])
                    }
                }
            }
        }
    }

    private func store(_ array: MLMultiArray, head: ModelOutputHeads.Head, window: Int, into heads: inout ModelOutputHeads) throws {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count >= 2,
              shape[shape.count - 2] == heads.framesPerWindow,
              shape[shape.count - 1] == heads.channels(of: head) else {
            throw TranscriptionError.incompatibleModel("'\(head.featureName)' returned shape \(shape)")
        }
        let frameStride = strides[strides.count - 2]
        let channelStride = strides[strides.count - 1]
        switch array.dataType {
        case .float16:
            array.withUnsafeBytes { raw in
                heads.store(raw.bindMemory(to: Float16.self), frameStride: frameStride, channelStride: channelStride, head: head, window: window)
            }
        case .float32:
            array.withUnsafeBytes { raw in
                heads.store(raw.bindMemory(to: Float32.self), frameStride: frameStride, channelStride: channelStride, head: head, window: window)
            }
        default:
            throw TranscriptionError.incompatibleModel("'\(head.featureName)' has an unsupported data type")
        }
    }
}

/// UI-facing state for a transcription run.
@MainActor
@Observable
final class TranscriptionController {
    private(set) var progress: InferenceProgress = .notRunning

    @ObservationIgnored private let engine = TranscriptionEngine()

    var isRunning: Bool {
        if case .notRunning = progress { return false }
        return true
    }

    /// Transcribes `url`. Cancel the calling task to abort; throws `CancellationError` in that case.
    func transcribe(_ url: URL) async throws -> Transcription {
        progress = .loadingAudio
        defer { progress = .notRunning }
        return try await engine.transcribe(url) { [weak self] newProgress in
            self?.progress = newProgress
        }
    }
}
