//
//  ScoringMemory.swift
//  PianoTranscriber
//
//  Decides whether to ask before scoring on an old device, where iOS may close the app for the
//  memory it takes. A device with enough memory in total is never asked, whatever else is true,
//  and nothing is stored there.
//

import Foundation
import os
import UIKit

/// Why scoring a piece on this device should be asked about first.
enum ScoringRisk: Equatable, Sendable {
    /// Less memory is available than scoring is expected to take.
    case lowMemory
    /// The app was gone before the last scoring of this piece ended.
    case unfinished
}

@MainActor
final class ScoringMemory {
    static let shared: ScoringMemory = {
        #if DEBUG
        if let bytes = DebugLaunchOptions.scoringMemory {
            return ScoringMemory(totalMemory: bytes, availableMemory: { Int(bytes) })
        }
        #endif
        return ScoringMemory()
    }()

    /// Devices with less memory than this in total are asked about: those with 3 and 4 GB. The
    /// system reports a little less than the nominal size, so 6 GB devices are well above it.
    static let oldDeviceBelow: UInt64 = 5_000_000_000

    /// `UserDefaults` key of the pieces (record ids) being scored on an old device.
    static let unfinishedKey = "sheetMusic.unfinishedScorings"

    /// How a scoring ended.
    enum Outcome {
        case succeeded, failed, cancelled
    }

    /// False on a device that is never asked about.
    let isOldDevice: Bool

    private let availableMemory: () -> Int
    private let defaults: UserDefaults
    private let center: NotificationCenter
    /// Written by `init` and read by `deinit` only.
    private nonisolated(unsafe) var observers: [any NSObjectProtocol] = []
    /// Pieces whose scoring an earlier launch did not end.
    private var unfinished: Set<UUID> = []
    /// The scorings under way.
    private var running: [Int: (piece: UUID?, seconds: Double)] = [:]
    private var nextRun = 0
    /// What scoring has been shown to have room for in this launch: the largest expected peak of
    /// one that succeeded. The first takes by far the most memory, but a longer piece takes more
    /// again (and another length of the beat tracker).
    private var provenPeak = 0
    private var isActive: Bool

    /// `totalMemory` is the device's and `availableMemory` what the app may still use, both in
    /// bytes and 0 when unknown (as in the simulator), which counts as enough.
    init(totalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
         availableMemory: @escaping () -> Int = { os_proc_available_memory() },
         defaults: UserDefaults = .standard, center: NotificationCenter = .default,
         isActive: Bool = UIApplication.shared.applicationState == .active) {
        isOldDevice = totalMemory > 0 && totalMemory < Self.oldDeviceBelow
        self.availableMemory = availableMemory
        self.defaults = defaults
        self.center = center
        self.isActive = isActive
        guard isOldDevice else { return }
        unfinished = Set((defaults.stringArray(forKey: Self.unfinishedKey) ?? []).compactMap(UUID.init))
        // An app the user swipes away is no longer active by then: that is not scoring's doing, so
        // the pieces being scored are only marked while the app is active.
        observers = [(UIApplication.willResignActiveNotification, false), (UIApplication.didBecomeActiveNotification, true)].map { name, active in
            center.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                // UIKit posts these on the main thread.
                MainActor.assumeIsolated {
                    self?.isActive = active
                    self?.store()
                }
            }
        }
    }

    deinit {
        for observer in observers { center.removeObserver(observer) }
    }

    /// What scoring a piece of `seconds` takes at its peak, from two measurements on an iPhone 18
    /// Pro (the whole app, first scoring after launch): 2.2 GB for 4 minutes, 2.9 GB for an hour.
    static func expectedPeak(seconds: Double) -> Int {
        let long = min(1, max(0, (seconds - 240) / (3600 - 240)))
        return Int(2.2e9 + 0.7e9 * long)
    }

    /// Why to ask before scoring `piece` (nil: it is not in the library), `seconds` long; nil to
    /// just score it.
    func risk(piece: UUID?, seconds: Double) -> ScoringRisk? {
        guard isOldDevice else { return nil }
        if let piece, unfinished.contains(piece) { return .unfinished }
        let available = availableMemory(), expected = Self.expectedPeak(seconds: seconds)
        guard expected > provenPeak, available > 0, available < expected else { return nil }
        return .lowMemory
    }

    /// Scoring of `piece`, `seconds` long, starts: until `ended`, it is marked as unfinished for
    /// the next launch.
    func began(_ piece: UUID?, seconds: Double) -> Int {
        nextRun += 1
        if isOldDevice {
            running[nextRun] = (piece, seconds)
            store()
        }
        return nextRun
    }

    /// The scoring `began` returned `run` for ended. One that was cancelled says nothing about
    /// whether the piece can be scored, so a mark from an earlier launch stays.
    func ended(_ run: Int, _ outcome: Outcome) {
        guard let (piece, seconds) = running.removeValue(forKey: run) else { return }
        if outcome == .succeeded { provenPeak = max(provenPeak, Self.expectedPeak(seconds: seconds)) }
        if outcome != .cancelled, let piece { unfinished.remove(piece) }
        store()
    }

    private func store() {
        let marked = isActive ? unfinished.union(running.values.compactMap(\.piece)) : unfinished
        if marked.isEmpty {
            defaults.removeObject(forKey: Self.unfinishedKey)
        } else {
            defaults.set(marked.map(\.uuidString).sorted(), forKey: Self.unfinishedKey)
        }
    }
}

#if DEBUG
extension DebugLaunchOptions {
    /// `-PTScoringMemory <MB>` treats the device as one with that much memory, all of it
    /// available, to look at the warnings before scoring on an old device.
    static var scoringMemory: UInt64? {
        let megabytes = UserDefaults.standard.integer(forKey: "PTScoringMemory")
        return megabytes > 0 ? UInt64(megabytes) * 1_000_000 : nil
    }
}
#endif
