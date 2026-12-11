//
//  MidiExport.swift
//  PianoTranscriber
//

import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// A saved transcription shared as a Standard MIDI File (`ShareLink(item:)`).
///
/// Holds only the encoded events, so creating one is cheap; the MIDI file is generated when the
/// share sheet actually asks for it. The bytes are the same as those used for playback.
struct MidiExport: Transferable, Sendable {
    let title: String
    let eventsData: Data

    init(title: String, eventsData: Data) {
        self.title = title
        self.eventsData = eventsData
    }

    @MainActor
    init(record: TranscriptionRecord) {
        self.init(title: record.title, eventsData: record.eventsData)
    }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .midi) { export in
            SentTransferredFile(try export.writeTemporaryFile())
        }
        .suggestedFileName { $0.fileName }
    }

    /// Longest file name (with extension) produced, in UTF-8 bytes; file systems allow 255.
    static let maximumFileNameBytes = 120

    /// The title made safe for use as a file name, with a `.mid` extension and a bounded length.
    var fileName: String {
        Self.fileName(title: title, fileExtension: ".mid")
    }

    /// `title` made safe for use as a file name, with `fileExtension` and a bounded length.
    static func fileName(title: String, fileExtension: String) -> String {
        let unsafe = CharacterSet(charactersIn: "/:\\").union(.newlines).union(.controlCharacters)
        let trimming = CharacterSet.whitespaces.union(CharacterSet(charactersIn: "."))
        var name = title.components(separatedBy: unsafe).joined(separator: "-").trimmingCharacters(in: trimming)
        while name.utf8.count + fileExtension.utf8.count > Self.maximumFileNameBytes {
            name.removeLast()
        }
        name = name.trimmingCharacters(in: trimming)
        return "\(name.isEmpty ? "Transcription" : name)\(fileExtension)"
    }

    func midiData() throws -> Data {
        let events = try TranscriptionEvents.decode(eventsData)
        return StandardMidiFile.data(notes: events.notes, pedals: events.pedals)
    }

    /// Writes the MIDI file to its own folder under `temporaryDirectory` (so the file keeps the
    /// title as its name) and returns its URL.
    func writeTemporaryFile() throws -> URL {
        let data = try midiData()
        let folder = Self.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appending(path: fileName, directoryHint: .notDirectory)
        do {
            try data.write(to: url, options: .atomic)
        } catch {
            try? FileManager.default.removeItem(at: folder)
            throw error
        }
        return url
    }

    static var temporaryDirectory: URL {
        FileManager.default.temporaryDirectory.appending(path: "MIDIExport", directoryHint: .isDirectory)
    }

    /// Removes files left from earlier shares (called at launch).
    static func removeTemporaryFiles() {
        try? FileManager.default.removeItem(at: temporaryDirectory)
    }
}
