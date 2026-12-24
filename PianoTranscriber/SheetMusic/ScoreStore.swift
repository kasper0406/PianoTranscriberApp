//
//  ScoreStore.swift
//  PianoTranscriber
//
//  What is saved with a transcription so the scorer does not run again for the same input:
//  `StoredScoreBars`, the printed bars (`ScoreBars`, a few KB), for the piano roll.
//
//  It carries a key: a SHA-256 over what the bars were computed from (the scorer build, the stored
//  events bytes, the applied corrections and the options). Bars whose key does not match what would
//  be computed now are never used, so a changed scorer (any app build), a re-transcription, a
//  corrections change or a newer or damaged format only costs a recomputation. The format is this
//  file's own (a version number, the key, plain numbers), not the engine's.
//
//  Earlier versions also saved the beat tracker's output (`TranscriptionRecord.scorerBeats`); the
//  engine has no way to start from it, so it is no longer read, and is cleared when bars are saved.
//

import CryptoKit
import Foundation
import MachO

// MARK: - Keys

enum ScoreStoreKey {
    /// Identifies everything that decides the scorer's output apart from its input: this file's
    /// formats, the code (the build's Mach-O UUID: every build of the app, so an update that
    /// changes the engine always invalidates), the bundled networks and the runtime configuration.
    /// Computed once per launch (hashes ~160 MB); call off the main thread.
    static let scorerFingerprint: Data = {
        var hash = SHA256()
        hash.update(data: Data("PianoTranscriber score store 3; midi-to-score v2.0.0 score-ffi C ABI \(MTS_ABI_VERSION)".utf8))
        hash.update(data: buildUUID() ?? Data("no-uuid".utf8))
        // Outputs differ slightly between compute units (the simulator and `-PTScoreComputeUnits` use others).
        hash.update(data: Data("units \(SheetMusicEngine.defaultComputeUnits.rawValue)".utf8))
        let bundle = Bundle.main
        for model in ScoreModelKind.allCases {
            hash.update(data: Data(model.coreMLName.utf8))
            if let url = CoreMLScoreModels.bundledURL(model, bundle: bundle) { hashDirectory(url, into: &hash) }
        }
        if let url = SheetMusicEngine.configURL(bundle: bundle),
           let data = try? Data(contentsOf: url) {
            hash.update(data: data)
        }
        return Data(hash.finalize())
    }()

    /// Key of the printed bars of the transcription stored as `eventsData`, scored with `corrections`
    /// (the corrections the sheet applies, see `appliedCorrections`) and written with `options`
    /// (the default adds nothing, so bars saved before options existed keep their key).
    static func bars(eventsData: Data, corrections: ScoreCorrections, options: ScoreOptions = ScoreOptions()) -> Data {
        var hash = SHA256()
        hash.update(data: Data("score-bars/2".utf8))
        hash.update(data: scorerFingerprint)
        hash.update(data: Data(SHA256.hash(data: eventsData)))
        if corrections != ScoreCorrections(), let data = try? corrections.encoded() {
            hash.update(data: Data(SHA256.hash(data: data)))
        } else {
            hash.update(data: Data("no corrections".utf8))
        }
        if !options.isDefault, let data = try? options.encoded() {
            hash.update(data: Data("options".utf8))
            hash.update(data: data)
        }
        return Data(hash.finalize())
    }

    /// The corrections the sheet scores with for the stored `data`: none when there are none or
    /// they cannot be read (damaged, or from a newer app), as `SheetMusicModel` does.
    static func appliedCorrections(_ data: Data?) -> ScoreCorrections {
        guard let data, let corrections = try? ScoreCorrections.decode(data) else { return ScoreCorrections() }
        return corrections
    }

    /// The LC_UUID of the image this code is linked into (the app, or its debug dylib).
    private static func buildUUID() -> Data? {
        let header = UnsafeRawPointer(#dsohandle)
        let magic = header.loadUnaligned(as: UInt32.self)
        guard magic == MH_MAGIC_64 else { return nil }
        let count = header.loadUnaligned(fromByteOffset: 16, as: UInt32.self)  // ncmds
        var offset = MemoryLayout<mach_header_64>.size
        for _ in 0..<count {
            let command = header.loadUnaligned(fromByteOffset: offset, as: load_command.self)
            if command.cmd == UInt32(LC_UUID) {
                let uuid = header.loadUnaligned(fromByteOffset: offset, as: uuid_command.self).uuid
                return withUnsafeBytes(of: uuid) { Data($0) }
            }
            offset += Int(command.cmdsize)
        }
        return nil
    }

    private static func hashDirectory(_ url: URL, into hash: inout SHA256) {
        let fileManager = FileManager.default
        guard let enumerator = fileManager.enumerator(at: url, includingPropertiesForKeys: [.isRegularFileKey]) else { return }
        var files: [(String, URL)] = []
        let root = url.standardizedFileURL.path
        for case let file as URL in enumerator where (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
            files.append((String(file.standardizedFileURL.path.dropFirst(root.count)), file))
        }
        for (path, file) in files.sorted(by: { $0.0 < $1.0 }) {
            hash.update(data: Data(path.utf8))
            if let data = try? Data(contentsOf: file, options: .mappedIfSafe) { hash.update(data: data) }
        }
    }
}

// MARK: - Bars

/// `ScoreBars` with the key they were computed for (binary property list).
struct StoredScoreBars: Codable, Equatable, Sendable {
    static let formatVersion = 1

    var formatVersion = Self.formatVersion
    var key: Data
    var bars: ScoreBars
    /// `bars.digest`.
    var checksum: Data

    init(key: Data, bars: ScoreBars) {
        self.key = key
        self.bars = bars
        checksum = bars.digest
    }

    func encoded() throws -> Data {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(self)
    }

    /// The bars in `data` if they were stored for `key` in this format and are well formed; nil otherwise.
    static func bars(from data: Data?, key: Data) -> ScoreBars? {
        guard let data, let stored = try? PropertyListDecoder().decode(StoredScoreBars.self, from: data),
              stored.formatVersion == formatVersion, stored.key == key, stored.bars.isWellFormed,
              stored.checksum == stored.bars.digest else { return nil }
        return stored.bars
    }
}
