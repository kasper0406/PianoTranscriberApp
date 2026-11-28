//
//  ModelManager.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import Foundation
import CoreML
import AVFoundation
import Algorithms

enum Audio2MidiModelErrors: Error {
    case audioFormatTooManyChannels
    case resamplingFailed(Error?)
}

struct InferenceResult {
    let audioFileUrl: URL
    let events: [MidiEvent]
}

// TODO(knielsen): Make this nicer!
extension MLMultiArray {
    func prependDimension() throws -> MLMultiArray? {
        if self.shape.count != 2 {
            return nil
        }
        let oldShape = self.shape as [NSNumber]
        let newShape = [1, oldShape[0], oldShape[1]] as [NSNumber]

        let newArray = try MLMultiArray(shape: newShape, dataType: self.dataType)
        for i in 0..<oldShape[0].intValue {
            for j in 0..<oldShape[1].intValue {
                newArray[[0, i, j] as [NSNumber]] = self[[i, j] as [NSNumber]]
            }
        }

        return newArray
    }
}

class ModelManager: ObservableObject {
    @Published private(set) var inferenceStatus: InferenceProgress = InferenceProgress.notRunning
    // @Published var cancelRunningInferrence: Bool = false
    
    private var model: Audio2Midi?

    // TODO(knielsen): Export these constants in the CoreML model metadata
    private let channels = 2
    private let sampleRate = 8000.0 // Hz
    private let windowDuration = 2.0 // seconds
    private let windowOverlap = 0.20 // seconds
    
    private let audioEngine = AVAudioEngine()
    
    init() {
        do {
            let inferenceConfig = MLModelConfiguration()
            inferenceConfig.computeUnits = .cpuAndNeuralEngine
            model = try Audio2Midi(configuration: inferenceConfig)
        } catch {
            print("Failed to load model!")
        }
    }

    func runModel(_ audioFileUrl: URL) async -> InferenceResult? {
        defer {
            // ¯\_(ツ)_/¯
            Task { @MainActor in
                self.inferenceStatus = InferenceProgress.notRunning
            }
        }
        
        let result = Task.detached(priority: .userInitiated) {
            await MainActor.run {
                self.inferenceStatus = InferenceProgress.loadingAudio
            }
            
            // Re-sample audio
            let inputs = try self.prepareSamples(audioFileUrl)
            
            // Infer events
            await MainActor.run {
                self.inferenceStatus = InferenceProgress.inferring(0.0)
            }
            let batchSize = 10 // * 2 seconds
            var outputProbs: [MLMultiArray] = []
            outputProbs.reserveCapacity(inputs.count)
            for chunk in inputs.chunks(ofCount: batchSize) {
                let chunkOutputs = try self.model!.predictions(inputs: Array(chunk))
                    .map({ output in output.probs })
                    .map({ output in try output.prependDimension()! })
                outputProbs.append(contentsOf: chunkOutputs)
                
                let progress = outputProbs.count
                await MainActor.run {
                    self.inferenceStatus = InferenceProgress.inferring(Double(progress) / Double(inputs.count))
                }
            }
            let combinedProbs = MLMultiArray.init(concatenating: outputProbs, axis: 0, dataType: .float16)
            
            // Extract events
            await MainActor.run {
                self.inferenceStatus = InferenceProgress.eventizing
            }
            let durationPerFrame = self.windowDuration / combinedProbs.shape[1].doubleValue
            let events = extractEvents(combinedOutput: combinedProbs, overlap: self.windowOverlap, durationPerFrame: durationPerFrame)
            
            return InferenceResult(audioFileUrl: audioFileUrl, events: events)
        }
        
        do {
            return try await result.value
        } catch {
            print("Model inference failed: \(error)")
            return nil
        }
    }
    
    private func prepareSamples(_ audioFileUrl: URL) throws -> [Audio2MidiInput] {
        let samplesInWindow = Int(sampleRate * windowDuration)
        let overlap = Int(sampleRate * windowOverlap)
        let (leftSamples, rightSamples) = try extractSamples(audioFileUrl)

        let numWindows = Int(ceil(Double(leftSamples.count) / Double(samplesInWindow - overlap)))
        var windows: [Audio2MidiInput] = []
        for i in 0 ..< numWindows {
            let sampleInputs = Audio2MidiInput(
                data: try MLMultiArray(shape: [2, samplesInWindow] as [NSNumber], dataType: .float16)
            )
            
            let windowStart = i * (samplesInWindow - overlap)
            let windowEnd = windowStart + samplesInWindow
            for (windowIdx, sampleIdx) in zip(0...samplesInWindow, windowStart..<windowEnd) {
                let leftSample = if sampleIdx < leftSamples.count { leftSamples[sampleIdx] } else { Float(0.0) }
                sampleInputs.data[[0, windowIdx] as [NSNumber]] = NSNumber(value: leftSample)

                let rightSample = if sampleIdx < rightSamples.count { rightSamples[sampleIdx] } else { Float(0.0) }
                sampleInputs.data[[1, windowIdx] as [NSNumber]] = NSNumber(value: rightSample)
            }
            windows.append(sampleInputs)
        }
        
        return windows
    }
    
    func extractSamples(_ audioFileUrl: URL) throws -> ([Float], [Float]) {
        let didStartAccessing = audioFileUrl.startAccessingSecurityScopedResource()
        defer {
            if didStartAccessing {
                audioFileUrl.stopAccessingSecurityScopedResource()
            }
        }

        let audioFile = try AVAudioFile(forReading: audioFileUrl)
        let audioFormat = audioFile.processingFormat
        if audioFormat.channelCount > 2 {
            throw Audio2MidiModelErrors.audioFormatTooManyChannels
        }
        
        guard let outputAudioFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: audioFormat.channelCount),
              let converter = AVAudioConverter(from: audioFormat, to: outputAudioFormat) else {
            throw Audio2MidiModelErrors.resamplingFailed(nil)
        }
        
        let inputFrameCount = AVAudioFrameCount(audioFile.length)
        guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: audioFile.processingFormat, frameCapacity: inputFrameCount) else {
            throw Audio2MidiModelErrors.resamplingFailed(nil)
        }
        if inputFrameCount > 0 {
            try audioFile.read(into: inputBuffer)
        }

        let outputBuffer = try Self.convertBuffer(inputBuffer, using: converter)

        let leftChannel = Array(UnsafeBufferPointer(
            start: outputBuffer.floatChannelData?.advanced(by: 0).pointee,
            count: Int(outputBuffer.frameLength))
        )
        
        var rightChannel = leftChannel
        if audioFormat.channelCount == 2 {
            rightChannel = Array(UnsafeBufferPointer(
                start: outputBuffer.floatChannelData?.advanced(by: 1).pointee,
                count: Int(outputBuffer.frameLength))
            )
        }
        
        return (leftChannel, rightChannel)
    }

    static func convertBuffer(_ inputBuffer: AVAudioPCMBuffer, using converter: AVAudioConverter) throws -> AVAudioPCMBuffer {
        let sampleRateRatio = converter.outputFormat.sampleRate / converter.inputFormat.sampleRate
        let outputFrameCapacity = AVAudioFrameCount(
            max(1, ceil(Double(inputBuffer.frameLength) * sampleRateRatio))
        )
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: outputFrameCapacity) else {
            throw Audio2MidiModelErrors.resamplingFailed(nil)
        }

        if inputBuffer.frameLength == 0 {
            return outputBuffer
        }

        var conversionError: NSError?
        var dataProvided = false
        let status = converter.convert(to: outputBuffer, error: &conversionError, withInputFrom: { _, outStatus in
            if dataProvided {
                outStatus.pointee = .endOfStream
                return nil
            } else {
                dataProvided = true
                outStatus.pointee = .haveData
                return inputBuffer
            }
        })
        if status == .error || conversionError != nil {
            throw Audio2MidiModelErrors.resamplingFailed(conversionError)
        }

        return outputBuffer
    }
    
}

