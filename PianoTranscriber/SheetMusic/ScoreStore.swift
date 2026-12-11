//
//  ScoreStore.swift
//  PianoTranscriber
//
//  What is saved with a transcription so the scorer does not run again for the same input:
//  - `StoredScoreBars`: the printed bars (`ScoreBars`, a few KB), for the piano roll. Depends on
//    the corrections, so its key includes them.
//  - `StoredScorerBeats`: the beat tracker's (Model 1) output (`FoundBeats` emissions, a few MB,
//    lossless float32), the slowest part of scoring. No correction changes it.
//
//  Both carry a key: a SHA-256 over what they were computed from (the scorer build, the stored
//  events bytes, and for bars the applied corrections). A blob whose key does not match what would
//  be computed now is never used, so a changed scorer (any app build), a re-transcription, a
//  corrections change or a newer or damaged format only costs a recomputation. The formats are
//  this file's own (a version number, the key, plain numbers), not the writer's or the engine's.
//

import CryptoKit
import Foundation
import MachO

// MARK: - Keys

enum ScoreStoreKey {
    /// Identifies everything that decides the scorer's output apart from its input: this file's
    /// formats, the code (the build's Mach-O UUID: every build of the app, so an update that
    /// changes the scorer always invalidates), the bundled networks and the runtime configuration.
    /// Computed once per launch (hashes ~18 MB); call off the main thread.
    static let scorerFingerprint: Data = {
        var hash = SHA256()
        hash.update(data: Data("PianoTranscriber score store 1; midi-to-score v0.4.3 port".utf8))
        hash.update(data: buildUUID() ?? Data("no-uuid".utf8))
        // Outputs differ slightly between compute units (the simulator and `-PTScoreComputeUnits` use others).
        hash.update(data: Data("units \(SheetMusicEngine.defaultComputeUnits.rawValue)".utf8))
        let bundle = Bundle.main
        for name in CoreMLScoreModels.modelNames {
            hash.update(data: Data(name.utf8))
            if let url = CoreMLScoreModels.bundledURL(name, bundle: bundle) { hashDirectory(url, into: &hash) }
        }
        if let url = bundle.url(forResource: "MidiToScoreRuntimeConfig", withExtension: "json"),
           let data = try? Data(contentsOf: url) {
            hash.update(data: data)
        }
        return Data(hash.finalize())
    }()

    /// Key of the beat tracker output for the transcription stored as `eventsData`
    /// (`TranscriptionEvents`: its format version says what the note offsets mean).
    static func beats(eventsData: Data) -> Data {
        var hash = SHA256()
        hash.update(data: Data("scorer-beats/1".utf8))
        hash.update(data: scorerFingerprint)
        hash.update(data: Data(SHA256.hash(data: eventsData)))
        return Data(hash.finalize())
    }

    /// Key of the printed bars of the transcription stored as `eventsData`, scored with `corrections`
    /// (the corrections the sheet applies, see `appliedCorrections`) and written with `options`
    /// (the default adds nothing, so bars saved before options existed keep their key).
    static func bars(eventsData: Data, corrections: ScoreCorrections, options: ScoreOptions = ScoreOptions()) -> Data {
        var hash = SHA256()
        hash.update(data: Data("score-bars/1".utf8))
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

// MARK: - Beat tracker output

/// The beat tracker's stitched output for one transcription (binary property list; arrays are
/// little-endian float32 bytes, with a SHA-256 over them). The notes and pedals are not stored:
/// they are rebuilt from the transcription the way `SheetMusicPipeline.findBeats` prepares them.
struct StoredScorerBeats: Codable, Equatable, Sendable {
    static let formatVersion = 1

    var formatVersion = Self.formatVersion
    var key: Data
    var trimOffsetSec: Double
    var frames: Int
    var tokens: Int
    /// In `BeatEmissions` order: eventLogits, eventProbs, ibiProbs, phaseSC, subframe,
    /// subbeatProbs, groupingLogits, writtenTSLogits, tsChangeProbs.
    var arrays: [Data]
    var checksum: Data
    /// SHA-256 of the prepared (trimmed) notes and pedals Model 1 ran on.
    var inputDigest: Data

    /// Converts `beats` (a few MB: run it off the scorer's actor).
    init(key: Data, beats: SheetMusicPipeline.FoundBeats) {
        self.key = key
        inputDigest = Self.inputDigest(notes: beats.notes, pedals: beats.pedals, offsets: beats.offsets)
        trimOffsetSec = beats.trimOffsetSec
        frames = beats.frames
        let e = beats.emissions
        tokens = e.tokens
        arrays = [e.eventLogits, e.eventProbs, e.ibiProbs, e.phaseSC, e.subframe, e.subbeatProbs,
                  e.groupingLogits, e.writtenTSLogits, e.tsChangeProbs].map(Self.bytes)
        checksum = Self.checksum(arrays)
    }

    func encoded() throws -> Data {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(self)
    }

    /// The stored output in `data` if it was stored for `key` in this format and is intact.
    static func decode(_ data: Data?, key: Data) -> StoredScorerBeats? {
        guard let data, let stored = try? PropertyListDecoder().decode(StoredScorerBeats.self, from: data),
              stored.formatVersion == formatVersion, stored.key == key, stored.isIntact else { return nil }
        return stored
    }

    /// Array sizes match the frame and token counts, and the bytes are what was stored.
    var isIntact: Bool {
        // Bounded before any arithmetic: two hours at 50 frames a second, well within.
        guard (1...1_000_000).contains(frames), (1...1_000_000).contains(tokens), trimOffsetSec.isFinite,
              arrays.count == 9, inputDigest.count == 32 else { return false }
        let f = frames, t = tokens
        let counts = [f * ScorerVocab.numEventClasses, f * ScorerVocab.numEventClasses, f * ScorerVocab.numIBIBins,
                      f * 2, f, f, t * ScorerVocab.numPulseGroupings, t * ScorerVocab.numWrittenTS, t]
        for (data, count) in zip(arrays, counts) where data.count != count * MemoryLayout<Float>.size { return false }
        return checksum == Self.checksum(arrays)
    }

    /// The `FoundBeats` for `transcription` read with `offsets`: nil if the input does not trim to
    /// what was stored (it is not the transcription this was stored for).
    func foundBeats(for transcription: Transcription, offsets: NoteOffsets) -> SheetMusicPipeline.FoundBeats? {
        let input = SheetMusicPipeline.input(from: transcription, offsets: offsets)
        guard (try? SheetMusicPipeline.validate(notes: input.notes, pedals: input.pedals)) != nil else { return nil }
        let work = SilenceTrimming.prepare(notes: SheetMusicPipeline.scoredNotes(input), pedals: input.pedals)
        guard !work.notes.isEmpty, work.trimOffsetSec == trimOffsetSec,
              Self.inputDigest(notes: work.notes, pedals: work.pedals, offsets: offsets) == inputDigest else { return nil }
        let a = arrays.map(Self.floats)
        let emissions = BeatEmissions(frames: frames, tokens: tokens, eventLogits: a[0], eventProbs: a[1], ibiProbs: a[2],
                                      phaseSC: a[3], subframe: a[4], subbeatProbs: a[5], groupingLogits: a[6],
                                      writtenTSLogits: a[7], tsChangeProbs: a[8])
        return SheetMusicPipeline.FoundBeats(notes: work.notes, pedals: work.pedals, offsets: offsets,
                                             trimOffsetSec: work.trimOffsetSec, frames: frames, emissions: emissions)
    }

    static func inputDigest(notes: [ScorerNote], pedals: [ScorerPedal], offsets: NoteOffsets) -> Data {
        var hash = SHA256()
        func add<T>(_ value: T) { withUnsafeBytes(of: value) { hash.update(bufferPointer: $0) } }
        add(offsets.semantics.bitPattern)
        add(Int64(notes.count))
        for n in notes {
            add(n.onset.bitPattern); add(n.offset.bitPattern); add(Int64(n.pitch)); add(Int64(n.velocity))
        }
        add(Int64(pedals.count))
        for p in pedals { add(p.onset.bitPattern); add(p.offset.bitPattern); add(p.value.bitPattern) }
        return Data(hash.finalize())
    }

    private static func bytes(_ values: [Float]) -> Data {
        #if _endian(little)
        return values.withUnsafeBytes { Data($0) }
        #else
        return Data(values.flatMap { withUnsafeBytes(of: $0.bitPattern.littleEndian, Array.init) })
        #endif
    }

    private static func floats(_ data: Data) -> [Float] {
        #if _endian(little)
        return data.withUnsafeBytes { raw in
            [Float](unsafeUninitializedCapacity: raw.count / 4) { buffer, count in
                count = raw.count / 4
                UnsafeMutableRawBufferPointer(buffer).copyMemory(from: UnsafeRawBufferPointer(rebasing: raw[0..<(count * 4)]))
            }
        }
        #else
        return data.withUnsafeBytes { raw in
            (0..<(raw.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
        #endif
    }

    private static func checksum(_ arrays: [Data]) -> Data {
        var hash = SHA256()
        for data in arrays { hash.update(data: data) }
        return Data(hash.finalize())
    }
}

// MARK: - Engine

extension SheetMusicEngine {
    /// What `scoredSheet(for:...)` computed: the sheet, and the beat tracker output to store when
    /// the stored one was missing, stale or replaced (nil when it was used or was already current).
    struct ScoringOutcome: Sendable {
        var sheet: ScoredSheet
        var beatsToStore: SheetMusicPipeline.FoundBeats?
        var restoredBeats: Bool
    }

    /// True if this engine holds `transcription`'s beat tracker output (read with `noteOffsets`).
    func hasBeats(for transcription: Transcription, noteOffsets: NoteOffsets) -> Bool {
        beats.map { $0.transcription == transcription.id && $0.offsets == noteOffsets } ?? false
    }

    /// Makes `stored` (checked against `key`) the beat tracker output this engine reuses for
    /// `transcription`, unless it already has that transcription's. Returns whether it did.
    @discardableResult
    func restoreBeats(_ stored: StoredScorerBeats?, key: Data, for transcription: Transcription,
                      noteOffsets: NoteOffsets) -> Bool {
        if hasBeats(for: transcription, noteOffsets: noteOffsets) { return false }
        guard let stored, stored.key == key, let found = stored.foundBeats(for: transcription, offsets: noteOffsets) else {
            return false
        }
        beats = (transcription.id, noteOffsets, found)
        return true
    }

    /// `transcription` scored with `corrections` (the `sheet` call), in one step on this actor:
    /// `storedBeats` (if it matches `beatsKey`) is used, and the beat tracker output the engine
    /// holds afterwards is returned for storing unless it is what is stored (`storedKey`: the key
    /// it is stored under, nil if none). That includes output that an earlier, cancelled or failed,
    /// scoring computed and never stored.
    func scoredSheet(for transcription: Transcription, noteOffsets: NoteOffsets, title: String, corrections: ScoreCorrections,
                     storedBeats: StoredScorerBeats?, storedKey: Data?, beatsKey: Data,
                     progress: @escaping @Sendable (SheetMusicProgress) -> Void = { _ in }) async throws -> ScoringOutcome {
        let wasCached = hasBeats(for: transcription, noteOffsets: noteOffsets)
        let restored = restoreBeats(storedBeats, key: beatsKey, for: transcription, noteOffsets: noteOffsets)
        let sheet = try await sheet(for: transcription, noteOffsets: noteOffsets, title: title, corrections: corrections,
                                    progress: progress)
        // After a CPU fallback the engine dropped what it had (restored or not) and ran Model 1 again.
        let replaced = lastTimings?.usedCPUFallback == true
        var toStore: SheetMusicPipeline.FoundBeats?
        if replaced || (!restored && !(wasCached && storedKey == beatsKey)), let cached = beats,
           cached.transcription == transcription.id, cached.offsets == noteOffsets {
            toStore = cached.beats
        }
        return ScoringOutcome(sheet: sheet, beatsToStore: toStore, restoredBeats: restored && !replaced)
    }
}
