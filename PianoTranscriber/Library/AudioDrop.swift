//
//  AudioDrop.swift
//  PianoTranscriber
//
//  Audio files dropped on the app, from the Finder on a Mac or from another app on an iPad.
//

import SwiftUI
import UniformTypeIdentifiers

/// Takes the audio out of dropped items. A dropped file is only lent for a moment, so each is
/// copied to a folder of its own, where it keeps its name (which becomes the title).
enum DroppedAudio {
    enum Item: Sendable {
        /// A copy, ours to remove.
        case file(URL)
        case unreadable(name: String, error: any Error)
    }

    static var temporaryDirectory: URL {
        FileManager.default.temporaryDirectory.appending(path: "DroppedAudio", directoryHint: .isDirectory)
    }

    /// Removes what earlier runs of the app left (called at launch).
    static func removeTemporaryFiles() {
        try? FileManager.default.removeItem(at: temporaryDirectory)
    }

    /// The type to ask `provider` for: the first it offers that the file picker accepts too.
    static func audioType(of provider: NSItemProvider) -> String? {
        provider.registeredTypeIdentifiers.first { UTType($0)?.conforms(to: .audio) == true }
    }

    /// Copies the audio files of `providers` and hands them to `completion` together, in the
    /// order of `providers`; anything that is not audio is left out. The files are asked for
    /// before this returns: a drop's items cannot be asked for once it has been handled.
    @MainActor
    static func load(_ providers: [NSItemProvider], completion: @escaping @MainActor ([Item]) -> Void) {
        let copies = providers.compactMap { provider in
            audioType(of: provider).map { startCopy(of: provider, as: $0) }
        }
        Task {
            var items: [Item] = []
            for copy in copies {
                for await item in copy { items.append(item) }
            }
            completion(items)
        }
    }

    /// The stream delivers one item.
    private static func startCopy(of provider: NSItemProvider, as type: String) -> AsyncStream<Item> {
        let (stream, continuation) = AsyncStream.makeStream(of: Item.self)
        let suggestedName = provider.suggestedName
        _ = provider.loadFileRepresentation(forTypeIdentifier: type) { url, error in
            // Copied here: the file is gone once this returns.
            do {
                guard let url else { throw error ?? CocoaError(.fileReadUnknown) }
                continuation.yield(.file(try copy(url, suggestedName: suggestedName)))
            } catch {
                continuation.yield(.unreadable(name: suggestedName ?? String(localized: "Untitled"), error: error))
            }
            continuation.finish()
        }
        return stream
    }

    /// The name for a copy of `url`: the one the other app suggests, as the file it lends may have a
    /// made-up name. The extension is the file's own.
    static func fileName(for url: URL, suggestedName: String?) -> String {
        let suggested = (suggestedName ?? "")
            .components(separatedBy: CharacterSet(charactersIn: "/:").union(.controlCharacters)).joined(separator: "-")
            .trimmingCharacters(in: .whitespaces)
        // A longer name than a file can have is not worth cutting to size.
        guard !suggested.isEmpty, !suggested.hasPrefix("."), suggested.utf8.count < 200 else { return url.lastPathComponent }
        let pathExtension = url.pathExtension
        guard !pathExtension.isEmpty, (suggested as NSString).pathExtension.lowercased() != pathExtension.lowercased() else { return suggested }
        return "\(suggested).\(pathExtension)"
    }

    /// The folder made for the copy `url` of a dropped file, or nil if it is not one.
    static func folder(ofCopy url: URL) -> URL? {
        let folder = url.deletingLastPathComponent()
        return folder.deletingLastPathComponent().standardizedFileURL.path == temporaryDirectory.standardizedFileURL.path ? folder : nil
    }

    private static func copy(_ url: URL, suggestedName: String?) throws -> URL {
        let folder = temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let destination = folder.appending(path: fileName(for: url, suggestedName: suggestedName), directoryHint: .notDirectory)
        do {
            try FileManager.default.copyItem(at: url, to: destination)
        } catch {
            try? FileManager.default.removeItem(at: folder)
            throw error
        }
        return destination
    }
}

extension View {
    /// Accepts audio files dropped anywhere on the app's root view while `isEnabled`, and says so
    /// while they are held over it. Anything else is refused, as the file picker does.
    func audioDropTarget(isEnabled: Bool, onDrop: @escaping @MainActor ([NSItemProvider]) -> Void) -> some View {
        modifier(AudioDropTarget(isEnabled: isEnabled, onDrop: onDrop))
    }

    /// For the rows of a `List` that takes no drops itself. A list claims every drop over it, even
    /// ones it then refuses, so an `audioDropTarget` around it would never hear of them.
    func leavesDropsToAudioDropTarget() -> some View {
        background(ListDropRemover())
    }
}

private struct AudioDropTarget: ViewModifier {
    let isEnabled: Bool
    let onDrop: @MainActor ([NSItemProvider]) -> Void

    @State private var isTargeted = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content
            .background(AudioDropInteraction(isEnabled: isEnabled, isTargeted: $isTargeted, onDrop: onDrop))
            .overlay {
                if isTargeted, isEnabled {
                    AudioDropHint()
                        .transition(.opacity)
                }
            }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: isTargeted)
    }
}

/// A UIKit drop interaction on the root view of the window this view is in. SwiftUI's `onDrop`
/// around a navigation stack is not asked about drops over its screens.
private struct AudioDropInteraction: UIViewRepresentable {
    let isEnabled: Bool
    @Binding var isTargeted: Bool
    let onDrop: @MainActor ([NSItemProvider]) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> InstallerView {
        let view = InstallerView()
        view.interaction = UIDropInteraction(delegate: context.coordinator)
        view.isUserInteractionEnabled = false
        return view
    }

    func updateUIView(_ view: InstallerView, context: Context) {
        context.coordinator.target = self
    }

    static func dismantleUIView(_ view: InstallerView, coordinator: Coordinator) {
        view.uninstall()
    }

    /// Puts the interaction on the root view once it is in a window.
    final class InstallerView: UIView {
        var interaction: UIDropInteraction?

        override func didMoveToWindow() {
            super.didMoveToWindow()
            uninstall()
            if let interaction { window?.rootViewController?.view.addInteraction(interaction) }
        }

        func uninstall() {
            if let interaction { interaction.view?.removeInteraction(interaction) }
        }
    }

    @MainActor
    final class Coordinator: NSObject, UIDropInteractionDelegate {
        var target: AudioDropInteraction

        init(_ target: AudioDropInteraction) { self.target = target }

        func dropInteraction(_ interaction: UIDropInteraction, canHandle session: any UIDropSession) -> Bool {
            session.items.contains { DroppedAudio.audioType(of: $0.itemProvider) != nil }
        }

        func dropInteraction(_ interaction: UIDropInteraction, sessionDidEnter session: any UIDropSession) {
            target.isTargeted = true
        }

        func dropInteraction(_ interaction: UIDropInteraction, sessionDidUpdate session: any UIDropSession) -> UIDropProposal {
            UIDropProposal(operation: target.isEnabled ? .copy : .forbidden)
        }

        func dropInteraction(_ interaction: UIDropInteraction, sessionDidExit session: any UIDropSession) {
            target.isTargeted = false
        }

        func dropInteraction(_ interaction: UIDropInteraction, sessionDidEnd session: any UIDropSession) {
            target.isTargeted = false
        }

        func dropInteraction(_ interaction: UIDropInteraction, performDrop session: any UIDropSession) {
            target.isTargeted = false
            guard target.isEnabled else { return }
            target.onDrop(session.items.map(\.itemProvider))
        }
    }
}

/// Turns off the drop handling of the collection view behind the list this is in a row of.
private struct ListDropRemover: UIViewRepresentable {
    func makeUIView(context: Context) -> RemoverView {
        let view = RemoverView()
        view.isUserInteractionEnabled = false
        return view
    }

    func updateUIView(_ view: RemoverView, context: Context) {}

    final class RemoverView: UIView {
        override func didMoveToWindow() {
            super.didMoveToWindow()
            guard window != nil else { return }
            var ancestor = superview
            while let view = ancestor {
                if let list = view as? UICollectionView {
                    for interaction in list.interactions where interaction is UIDropInteraction {
                        list.removeInteraction(interaction)
                    }
                    return
                }
                ancestor = view.superview
            }
        }
    }
}

/// Shown over the app while audio is held over it.
private struct AudioDropHint: View {
    var body: some View {
        RoundedRectangle(cornerRadius: 24)
            .strokeBorder(.tint, style: StrokeStyle(lineWidth: 3, dash: [10, 7]))
            .background(.tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 24))
            .overlay {
                Label("Drop to Transcribe", systemImage: "square.and.arrow.down")
                    .font(.title3.weight(.semibold))
                    .padding(.horizontal, 24)
                    .padding(.vertical, 16)
                    .background(.regularMaterial, in: Capsule())
            }
            .padding(12)
            .allowsHitTesting(false)
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("audio-drop-hint")
    }
}
