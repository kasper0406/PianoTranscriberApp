//
//  Transcriber.swift
//  PianoTranscriber
//

import CoreML
import Foundation
import Observation
import os

/// Runs the audio → model → decoder pipeline off the main thread.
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
        // The simulator's GPU path runs this model without an error but returns no notes.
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
        let usedCPUFallback: Bool
        var millisecondsPerWindow: Double { windows > 0 ? inferenceSeconds * 1000 / Double(windows) : 0 }
    }

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "Transcription")

    private let modelURL: URL?
    private let computeUnits: MLComputeUnits
    private var loadedModel: LoadedModel?
    private var cpuFallbackModel: LoadedModel?
    /// Timings of the most recent successful transcription.
    private(set) var lastTimings: Timings?
    /// Test seam: called before each batch prediction with the compute units about to be used;
    /// a thrown error counts as a failed prediction.
    private let predictionHook: (@Sendable (MLComputeUnits) throws -> Void)?

    init(modelURL: URL? = Bundle.main.url(forResource: "Audio2Midi", withExtension: "mlmodelc"),
         computeUnits: MLComputeUnits = TranscriptionEngine.defaultComputeUnits,
         predictionHook: (@Sendable (MLComputeUnits) throws -> Void)? = nil) {
        self.modelURL = modelURL
        self.computeUnits = computeUnits
        self.predictionHook = predictionHook
    }

    func transcribe(
        _ audioFileUrl: URL,
        progress: @escaping @MainActor @Sendable (InferenceProgress) -> Void
    ) async throws -> Transcription {
        try MidiDecoder.checkAPIVersion()
        await progress(.loadingAudio)

        var model = try loadModelIfNeeded()
        var activeUnits = computeUnits
        var usedFallback = false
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
        var inference = Duration.zero
        while window < numWindows {
            try Task.checkCancellation()
            let batch = window..<min(numWindows, window + Self.batchSize)
            let started = ContinuousClock.now
            do {
                try autoreleasepool {
                    try runBatch(model, units: activeUnits, windows: batch, audio: audio, layout: layout, into: &heads)
                }
            } catch TranscriptionError.predictionFailed(let error) where activeUnits != .cpuOnly {
                // iOS can refuse GPU/ANE work in the background. Retry this window on the CPU and
                // stay there for the rest of this transcription. A failure on the CPU propagates.
                try Task.checkCancellation()
                Self.logger.warning("Prediction failed on \(Self.describe(activeUnits), privacy: .public) (\(error.localizedDescription, privacy: .public)); retrying on cpuOnly")
                model = try loadCPUFallbackModel()
                activeUnits = .cpuOnly
                usedFallback = true
                try autoreleasepool {
                    try runBatch(model, units: activeUnits, windows: batch, audio: audio, layout: layout, into: &heads)
                }
            }
            inference += ContinuousClock.now - started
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
        let timings = Timings(computeUnits: activeUnits, windows: numWindows, inferenceSeconds: seconds, usedCPUFallback: usedFallback)
        lastTimings = timings
        Self.logger.info("Transcribed: computeUnits=\(Self.describe(timings.computeUnits), privacy: .public) windows=\(timings.windows) inferenceSeconds=\(timings.inferenceSeconds, format: .fixed(precision: 3)) msPerWindow=\(timings.millisecondsPerWindow, format: .fixed(precision: 1)) cpuFallback=\(timings.usedCPUFallback)")
        return Transcription(audioFileUrl: audioFileUrl, notes: decoded.notes, pedals: decoded.pedals)
    }

    private func runBatch(_ model: LoadedModel, units: MLComputeUnits, windows: Range<Int>,
                          audio: PreparedAudio, layout: WindowLayout, into heads: inout ModelOutputHeads) throws {
        if let predictionHook {
            do { try predictionHook(units) } catch { throw TranscriptionError.predictionFailed(error) }
        }
        try model.predict(windows: windows, audio: audio, layout: layout, into: &heads)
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
        let loaded = try loadModel(computeUnits: computeUnits)
        loadedModel = loaded
        return loaded
    }

    /// Loaded lazily on the first GPU/ANE failure, then reused.
    private func loadCPUFallbackModel() throws -> LoadedModel {
        if let cpuFallbackModel {
            return cpuFallbackModel
        }
        let loaded = try loadModel(computeUnits: .cpuOnly)
        cpuFallbackModel = loaded
        return loaded
    }

    private func loadModel(computeUnits: MLComputeUnits) throws -> LoadedModel {
        guard let modelURL else { throw TranscriptionError.modelNotFound }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model: MLModel
        do {
            model = try MLModel(contentsOf: modelURL, configuration: configuration)
        } catch {
            throw TranscriptionError.incompatibleModel(error.localizedDescription)
        }
        return try LoadedModel(model)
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
                if head == .velocity, TranscriptionEngine.isAllZero(array) {
                    throw TranscriptionError.predictionFailed(TranscriptionEngine.EmptyPredictionError())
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

extension TranscriptionEngine {
    /// A working model never outputs a velocity head of exact zeros (it is a sigmoid), but a
    /// compute unit that silently fails does: the simulator's GPU returns all-zero outputs
    /// without an error. Treated as a failed prediction so the CPU fallback takes over.
    struct EmptyPredictionError: LocalizedError {
        var errorDescription: String? { "The model returned an empty prediction." }
    }

    static func isAllZero(_ array: MLMultiArray) -> Bool {
        array.withUnsafeBytes { bytes in bytes.allSatisfy { $0 == 0 } }
    }
}
