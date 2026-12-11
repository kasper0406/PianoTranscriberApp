//
//  RenameAlert.swift
//  PianoTranscriber
//

import SwiftUI

extension View {
    /// Presents a rename alert for `record` while it is non-nil.
    func renameAlert(for record: Binding<TranscriptionRecord?>, library: TranscriptionLibrary) -> some View {
        modifier(RenameAlert(record: record, library: library))
    }
}

private struct RenameAlert: ViewModifier {
    @Binding var record: TranscriptionRecord?
    let library: TranscriptionLibrary

    @State private var draft = ""
    @State private var composerDraft = ""
    @State private var errorMessage: String?

    func body(content: Content) -> some View {
        content
            .onChange(of: record?.id, initial: true) {
                draft = record?.title ?? ""
                composerDraft = record?.composer ?? ""
            }
            .alert(
                "Rename Transcription",
                isPresented: Binding(get: { record != nil }, set: { if !$0 { record = nil } })
            ) {
                TextField("Title", text: $draft)
                    .submitLabel(.next)
                TextField("Composer (optional)", text: $composerDraft)
                    .submitLabel(.done)
                    .accessibilityIdentifier("rename-composer")
                Button("Cancel", role: .cancel) {}
                Button("Save") {
                    guard let record else { return }
                    do {
                        try library.rename(record, to: draft, composer: composerDraft)
                    } catch {
                        errorMessage = error.localizedDescription
                    }
                }
                .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .alert(
                "Couldn't Rename",
                isPresented: Binding(get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }),
                actions: { Button("OK") {} },
                message: { Text(errorMessage ?? "") }
            )
    }
}
