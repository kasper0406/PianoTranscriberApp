//
//  MusicXMLExport.swift
//  PianoTranscriber
//

import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// Sheet music shared as an uncompressed MusicXML file (`ShareLink(item:)`).
struct MusicXMLExport: Transferable, Sendable {
    let title: String
    let document: String

    /// `.musicxml`, the uncompressed MusicXML file type (not declared by the system).
    static let contentType = UTType(filenameExtension: "musicxml", conformingTo: .xml) ?? .xml

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: contentType) { export in
            SentTransferredFile(try export.writeTemporaryFile())
        }
        .suggestedFileName { $0.fileName }
    }

    var fileName: String {
        MidiExport.fileName(title: title, fileExtension: ".musicxml")
    }

    /// Writes the document to its own folder under `temporaryDirectory` and returns its URL.
    func writeTemporaryFile() throws -> URL {
        let folder = MidiExport.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appending(path: fileName, directoryHint: .notDirectory)
        do {
            try Data(document.utf8).write(to: url, options: .atomic)
        } catch {
            try? FileManager.default.removeItem(at: folder)
            throw error
        }
        return url
    }
}
