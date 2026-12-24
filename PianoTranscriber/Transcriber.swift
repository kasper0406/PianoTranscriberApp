//
//  Transcriber.swift
//  PianoTranscriber
//

import CoreML
import Foundation
import Observation
import os

/// Runs the audio → model → decoder pipeline off the main thread.
///
/// There is no CPU fallback: Core ML's CPU kernels compute the fp16 model wrongly (NaN after its
/// attention, wrong GEGLU outputs). iOS refuses the GPU to an app in the background, so model work
/// that fails there runs again once the app is back, keeping the windows already done; work that
/// fails in the foreground is tried once more, then fails the transcription.
actor TranscriptionEngine {
    /// Model sample rate (not stored in the CoreML package; contract of the audio-to-midi export).
    static let sampleRate = 16_000.0
    /// Identifies the bundled model (audio-to-midi v0.7.0, EMA). Stored with every saved
    /// transcription so results can be found and re-transcribed after a model update.
    static let modelIdentifier = "v0.7.0"
    /// Overlap between consecutive 5 s windows.
    static let overlapSeconds = 0.5
    /// Windows per CoreML batch prediction; bounds input/output memory per step.
    static let batchSize = 8

    /// The Neural Engine takes almost none of this model; the GPU is several times faster.
    /// In DEBUG builds `-PTComputeUnits cpuAndGPU|cpuAndNeuralEngine|all|cpuOnly` overrides it.
    static var defaultComputeUnits: MLComputeUnits {
        #if DEBUG
        if let override = parseComputeUnits(UserDefaults.standard.string(forKey: "PTComputeUnits")) {
            return override
        }
        #endif
        #if targetEnvironment(simulator)
        // The simulator's GPU path runs this model without an error but returns no notes, and
        // Core ML's CPU kernels compute its fp16 graph wrongly, so transcription fails in the
        // simulator (invalid values). Transcribe on a device.
        return .cpuOnly
        #else
        return .cpuAndGPU
        #endif
    }

    /// Parses a `-PTComputeUnits` value; nil for a missing or unknown one.
    static func parseComputeUnits(_ value: String?) -> MLComputeUnits? {
        switch value?.lowercased() {
        case "cpuandgpu": .cpuAndGPU
        case "cpuandneuralengine": .cpuAndNeuralEngine
        case "all": .all
        case "cpuonly": .cpuOnly
        default: nil
        }
    }

    static func describe(_ units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: "cpuOnly"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuAndNeuralEngine: "cpuAndNeuralEngine"
        case .all: "all"
        @unknown default: "unknown(\(units.rawValue))"
        }
    }

    /// Timing of one finished transcription.
    struct Timings: Equatable, Sendable {
        let computeUnits: MLComputeUnits
        let windows: Int
        let inferenceSeconds: Double
        var millisecondsPerWindow: Double { windows > 0 ? inferenceSeconds * 1000 / Double(windows) : 0 }
    }

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "Transcription")

    private let modelURL: URL?
    private let computeUnits: MLComputeUnits
    private var loadedModel: LoadedModel?
    /// Timings of the most recent successful transcription.
    private(set) var lastTimings: Timings?
    /// Runs the model on a batch of inputs, on the engine's compute units.
    typealias Prediction = @Sendable (_ units: MLComputeUnits, _ inputs: [MLFeatureProvider]) throws -> MLBatchProvider
    /// Test seam: replaces Core ML's prediction. A thrown error counts as a failed prediction.
    private let prediction: Prediction?
    /// Test seam: replaces Core ML's loading of the model. A thrown error counts as a failed load.
    typealias Load = @Sendable (URL, MLModelConfiguration) throws -> MLModel
    private let load: Load
    private let waitForForeground: @Sendable () async throws -> Bool

    /// `waitForForeground` returns once the app is in the foreground, and whether it had to wait.
    init(modelURL: URL? = Bundle.main.url(forResource: "Audio2Midi", withExtension: "mlmodelc"),
         computeUnits: MLComputeUnits = TranscriptionEngine.defaultComputeUnits,
         prediction: Prediction? = nil,
         load: @escaping Load = { try MLModel(contentsOf: $0, configuration: $1) },
         waitForForeground: @escaping @Sendable () async throws -> Bool = { try await AppForeground.wait() }) {
        self.modelURL = modelURL
        self.computeUnits = computeUnits
        self.prediction = prediction
        self.load = load
        self.waitForForeground = waitForForeground
    }

    func transcribe(
        _ audioFileUrl: URL,
        progress: @escaping @MainActor @Sendable (InferenceProgress) -> Void
    ) async throws -> Transcription {
        try MidiDecoder.checkAPIVersion()
        await progress(.loadingAudio)

        let model = try await loadModelIfNeeded()
        let audio = try Self.loadAudio(audioFileUrl)
        try Task.checkCancellation()

        let layout = WindowLayout(
            windowSamples: model.windowSamples,
            overlapSamples: Int((Self.overlapSeconds * Self.sampleRate).rounded()),
            framesPerWindow: model.framesPerWindow,
            sampleRate: Self.sampleRate
        )
        let numWindows = layout.numberOfWindows(totalSamples: audio.sampleCount)
        var heads = ModelOutputHeads(numWindows: numWindows, framesPerWindow: model.framesPerWindow)

        await progress(.inferring(0))
        var window = 0
        var inference = Duration.zero
        while window < numWindows {
            try Task.checkCancellation()
            let batch = window..<min(numWindows, window + Self.batchSize)
            inference += try await retryingInForeground {
                let started = ContinuousClock.now
                try autoreleasepool {
                    try runBatch(model, windows: batch, audio: audio, layout: layout, into: &heads)
                }
                return ContinuousClock.now - started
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

        let seconds = Double(inference.components.seconds) + Double(inference.components.attoseconds) / 1e18
        let timings = Timings(computeUnits: computeUnits, windows: numWindows, inferenceSeconds: seconds)
        lastTimings = timings
        Self.logger.info("Transcribed: computeUnits=\(Self.describe(timings.computeUnits), privacy: .public) windows=\(timings.windows) inferenceSeconds=\(timings.inferenceSeconds, format: .fixed(precision: 3)) msPerWindow=\(timings.millisecondsPerWindow, format: .fixed(precision: 1))")
        return Transcription(audioFileUrl: audioFileUrl, notes: decoded.notes, pedals: decoded.pedals)
    }

    /// Runs `work`, which uses the model. When it fails because of the model and the app is in the
    /// background, runs it again once the app is back, as often as that happens; when it fails in
    /// the foreground, once more (the app may have come back since it failed).
    private func retryingInForeground<Value>(_ work: () throws -> Value) async throws -> Value {
        var retried = false
        while true {
            do {
                return try work()
            } catch let error as TranscriptionError where error.isModelFailure {
                Self.logger.error("Model failed on \(Self.describe(self.computeUnits), privacy: .public): \(error.localizedDescription, privacy: .public)")
                try Task.checkCancellation()
                if try await waitForForeground() {
                    retried = false
                    continue
                }
                guard !retried else { throw error }
                retried = true
            }
        }
    }

    private func runBatch(_ model: LoadedModel, windows: Range<Int>,
                          audio: PreparedAudio, layout: WindowLayout, into heads: inout ModelOutputHeads) throws {
        try model.predict(windows: windows, audio: audio, layout: layout, into: &heads) { inputs in
            if let prediction { return try prediction(computeUnits, inputs) }
            return try model.model.predictions(fromBatch: MLArrayBatchProvider(array: inputs))
        }
    }

    /// `url` must be readable without security-scoped access: the library always transcribes
    /// its own copy of the audio inside the app container.
    private static func loadAudio(_ url: URL) throws -> PreparedAudio {
        let audio = try AudioLoader.load(url: url, sampleRate: sampleRate)
        guard audio.sampleCount > 0 else { throw TranscriptionError.emptyAudio }
        return audio
    }

    private func loadModelIfNeeded() async throws -> LoadedModel {
        if let loadedModel {
            return loadedModel
        }
        guard let modelURL else { throw TranscriptionError.modelNotFound }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        // Loading prepares the model for the GPU, and a recording that ends because the app went to
        // the background is handed over right then.
        let model = try await retryingInForeground {
            do {
                return try load(modelURL, configuration)
            } catch {
                throw TranscriptionError.modelLoadFailed(error)
            }
        }
        let loaded = try LoadedModel(model)
        loadedModel = loaded
        return loaded
    }
}

/// A CoreML model validated against the expected contract, with shapes read from its description:
/// input `samples` (…, 2, windowSamples), channel 0 left and channel 1 right (since v0.4.0 the model
/// processes them separately, so the order matters); outputs `onset`/`key_offset`/`key_frame`/`velocity`
/// (…, frames, 88) and `pedal` (…, frames, 3). The export (since v0.5.0) also has the acoustic `offset` and
/// `frame` heads, which the app does not read (see `ModelOutputHeads`).
private struct LoadedModel {
    let model: MLModel
    let inputName: String
    let inputShape: [NSNumber]
    let inputDataType: MLMultiArrayDataType
    let windowSamples: Int
    let framesPerWindow: Int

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
            let expectedChannels = ModelOutputHeads.channels(of: head)
            guard channels == expectedChannels else {
                throw TranscriptionError.incompatibleModel("'\(head.featureName)' has \(channels) channels, expected \(expectedChannels)")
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
    }

    func predict(windows: Range<Int>, audio: PreparedAudio, layout: WindowLayout, into heads: inout ModelOutputHeads,
                 running prediction: ([MLFeatureProvider]) throws -> MLBatchProvider) throws {
        let inputs: [MLFeatureProvider] = try windows.map { index in
            let array = try MLMultiArray(shape: inputShape, dataType: inputDataType)
            fill(array, audio: audio, start: layout.windowStartSample(index))
            return try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: array)])
        }

        let outputs: MLBatchProvider
        do {
            outputs = try prediction(inputs)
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
                if head == .velocity, TranscriptionEngine.isAllZero(array) {
                    throw TranscriptionError.predictionFailed(TranscriptionEngine.EmptyPredictionError())
                }
                try store(array, head: head, window: window, into: &heads)
                if heads.containsNonFinite(head: head, window: window) {
                    throw TranscriptionError.predictionFailed(TranscriptionEngine.NonFinitePredictionError(head: head.featureName))
                }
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
              shape[shape.count - 1] == ModelOutputHeads.channels(of: head) else {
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

extension TranscriptionEngine {
    /// A working model never outputs a velocity head of exact zeros (it is a sigmoid), but a
    /// compute unit that silently fails does: the simulator's GPU returns all-zero outputs
    /// without an error. Treated as a failed prediction.
    struct EmptyPredictionError: LocalizedError {
        var errorDescription: String? { "The model returned an empty prediction." }
    }

    /// Every head is a sigmoid, so NaN or infinity means the compute unit computed the model
    /// wrongly (Core ML's fp16 CPU kernels do, for this model). Treated as a failed prediction.
    struct NonFinitePredictionError: LocalizedError {
        let head: String
        var errorDescription: String? { "The model returned invalid values ('\(head)')." }
    }

    static func isAllZero(_ array: MLMultiArray) -> Bool {
        array.withUnsafeBytes { bytes in bytes.allSatisfy { $0 == 0 } }
    }
}
