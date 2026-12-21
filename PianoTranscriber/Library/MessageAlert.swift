//
//  MessageAlert.swift
//  PianoTranscriber
//

import SwiftUI

extension View {
    /// An alert with an OK button, shown while `message` is non-nil. `onDismiss` clears it.
    func messageAlert(_ title: LocalizedStringKey, message: String?, onDismiss: @escaping () -> Void) -> some View {
        alert(
            title,
            isPresented: Binding(get: { message != nil }, set: { if !$0 { onDismiss() } }),
            actions: { Button("OK", role: .cancel) {} },
            message: { Text(message ?? "") }
        )
    }

    /// An alert with an OK button, shown while `message` is non-nil and setting it to nil.
    func messageAlert(_ title: LocalizedStringKey, message: Binding<String?>) -> some View {
        messageAlert(title, message: message.wrappedValue) { message.wrappedValue = nil }
    }
}
