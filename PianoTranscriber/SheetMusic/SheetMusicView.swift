//
//  SheetMusicView.swift
//  PianoTranscriber
//

import os
import SwiftUI
import WebKit

/// Sheet music for a transcription: runs the scorer off the main thread, then shows the score
/// in a web view with the bundled renderer (OpenSheetMusicDisplay) and shares it as MusicXML.
struct SheetMusicView: View {
    let transcription: Transcription
    let title: String

    private enum Phase {
        case scoring(SheetMusicProgress?)
        case failed(String)
        case ready(String)
    }

    @State private var phase: Phase = .scoring(nil)
    @State private var renderError: String?
    @State private var attempt = 0

    var body: some View {
        content
            .navigationTitle("Sheet Music")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    if case .ready(let document) = phase {
                        ShareLink(item: MusicXMLExport(title: title, document: document), preview: SharePreview(title)) {
                            Label("Share MusicXML", systemImage: "square.and.arrow.up")
                        }
                    }
                }
            }
            .task(id: attempt) {
                await score()
            }
    }

    @ViewBuilder
    private var content: some View {
        switch phase {
        case .scoring(let progress):
            VStack(spacing: 12) {
                ProgressView(value: progress?.fraction ?? 0)
                    .frame(maxWidth: 260)
                Text(progress.map(Self.describe) ?? "Preparing…")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        case .failed(let message):
            failure(message)
        case .ready(let document):
            if let renderError {
                failure(renderError)
            } else {
                ScoreWebView(document: document, title: title) { error in
                    renderError = error
                }
                .ignoresSafeArea(edges: .bottom)
            }
        }
    }

    private func failure(_ message: String) -> some View {
        ContentUnavailableView {
            Label("Can't Write Sheet Music", systemImage: "exclamationmark.triangle")
        } description: {
            Text(message)
        } actions: {
            Button("Try Again") {
                renderError = nil
                phase = .scoring(nil)
                attempt += 1
            }
        }
    }

    private static func describe(_ progress: SheetMusicProgress) -> String {
        switch progress {
        case .findingBeats: "Finding the beat…"
        case .placingBars: "Placing bar lines…"
        case .placingNotes: "Placing notes…"
        case .writingScore: "Writing the score…"
        }
    }

    private func score() async {
        phase = .scoring(nil)
        do {
            let document = try await SheetMusicEngine.shared.musicXML(for: transcription, title: title) { progress in
                Task { @MainActor in
                    if case .scoring = phase { phase = .scoring(progress) }
                }
            }
            try Task.checkCancellation()
            #if DEBUG
            DebugLaunchOptions.writeSheetMusicOutput(document, transcription: transcription)
            #endif
            phase = .ready(document)
        } catch is CancellationError {
            // Leaving the screen cancels scoring; nothing to show.
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }
}

/// A web view showing one MusicXML document with the bundled OpenSheetMusicDisplay.
/// Loads only `Resources/SheetMusic/score.html` and its script from the app bundle: a content
/// rule list blocks every http(s) request, navigation away from the bundle is refused, and the
/// page's Content-Security-Policy forbids network access.
struct ScoreWebView: UIViewRepresentable {
    let document: String
    let title: String
    let onError: (String) -> Void

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// Content rules that block every network request from the page.
    static let blockNetworkRules = """
        [{"trigger": {"url-filter": "^https?://"}, "action": {"type": "block"}},
         {"trigger": {"url-filter": "^wss?://"}, "action": {"type": "block"}},
         {"trigger": {"url-filter": "^ftp://"}, "action": {"type": "block"}}]
        """

    @MainActor
    static func blockNetwork(in controller: WKUserContentController) async throws {
        let rules = try await WKContentRuleListStore.default().compileContentRuleList(
            forIdentifier: "PianoTranscriberSheetMusicNoNetwork", encodedContentRuleList: blockNetworkRules)
        if let rules { controller.add(rules) }
    }

    /// The bundled page that renders a score (`Resources/SheetMusic/score.html`).
    static var pageURL: URL? {
        Bundle.main.url(forResource: "score", withExtension: "html", subdirectory: "SheetMusic")
    }

    func makeCoordinator() -> Coordinator { Coordinator(onError: onError) }

    func makeUIView(context: Context) -> WKWebView {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.defaultWebpagePreferences.allowsContentJavaScript = true
        let webView = WKWebView(frame: .zero, configuration: configuration)
        webView.navigationDelegate = context.coordinator
        webView.isOpaque = false
        webView.backgroundColor = .white
        webView.scrollView.backgroundColor = .white
        webView.accessibilityLabel = "Sheet music for \(title)"
        context.coordinator.load(document, into: webView)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        context.coordinator.onError = onError
        if context.coordinator.document != document {
            context.coordinator.load(document, into: webView)
        }
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate {
        var onError: (String) -> Void
        private(set) var document: String?
        private var pageLoaded = false
        /// One automatic reload per document after the web content process dies, so a score that
        /// exhausts the process cannot reload forever.
        private var recoveredDocument: String?

        init(onError: @escaping (String) -> Void) {
            self.onError = onError
        }

        func load(_ document: String, into webView: WKWebView) {
            self.document = document
            if pageLoaded {
                Task { await render(in: webView) }
                return
            }
            Task {
                do {
                    try await ScoreWebView.blockNetwork(in: webView.configuration.userContentController)
                } catch {
                    // The CSP and the navigation policy still keep the page offline.
                    ScoreWebView.logger.error("Content rules failed to compile: \(error.localizedDescription, privacy: .public)")
                }
                guard let page = ScoreWebView.pageURL else {
                    onError("The sheet music renderer is missing from the app.")
                    return
                }
                webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
            }
        }

        private func render(in webView: WKWebView) async {
            guard let document else { return }
            do {
                _ = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": document],
                                                          contentWorld: .page)
            } catch {
                ScoreWebView.logger.error("Rendering failed: \(error.localizedDescription, privacy: .public)")
                onError("The score could not be drawn.")
            }
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            pageLoaded = true
            Task { await render(in: webView) }
        }

        func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
            guard let url = navigationAction.request.url else { return .cancel }
            return url.isFileURL || url.scheme == "about" ? .allow : .cancel
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            onError(error.localizedDescription)
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            onError(error.localizedDescription)
        }

        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
            pageLoaded = false
            guard let document else { return }
            guard recoveredDocument != document else {
                ScoreWebView.logger.error("Web content process ended again; not reloading")
                onError("The score is too large to draw here. You can still share it as MusicXML.")
                return
            }
            recoveredDocument = document
            load(document, into: webView)
        }
    }
}

#if DEBUG
extension DebugLaunchOptions {
    @MainActor private static var didOpenSheetMusic = false

    /// True once per launch when `-PTOpenSheetMusic YES` was passed: the player opens the sheet
    /// music of its transcription as soon as it has loaded.
    @MainActor
    static func consumeOpenSheetMusic() -> Bool {
        guard !didOpenSheetMusic, UserDefaults.standard.bool(forKey: "PTOpenSheetMusic") else { return false }
        didOpenSheetMusic = true
        return true
    }

    /// `-PTSheetMusicOutput <path>` writes every scored MusicXML document to that path, and the
    /// scorer's input to `<path>.events.json` (the app-events format of
    /// `tools/sheet-music/make_reference.py`) to compare with the Python reference.
    static func writeSheetMusicOutput(_ document: String, transcription: Transcription) {
        guard let path = UserDefaults.standard.string(forKey: "PTSheetMusicOutput") else { return }
        try? Data(document.utf8).write(to: URL(filePath: path), options: .atomic)
        let events: [String: Any] = [
            "notes": transcription.notes.map {
                ["onset_sec": $0.onset, "offset_sec": $0.offset, "midi_note": $0.key, "midi_velocity": $0.velocity] as [String: Any]
            },
            "pedals": transcription.pedals.map { ["onset_sec": $0.onset, "offset_sec": $0.offset] },
        ]
        if let data = try? JSONSerialization.data(withJSONObject: events, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: URL(filePath: path + ".events.json"), options: .atomic)
        }
    }
}
#endif
