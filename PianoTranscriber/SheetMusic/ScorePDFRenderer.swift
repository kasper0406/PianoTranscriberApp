//
//  ScorePDFRenderer.swift
//  PianoTranscriber
//
//  Paginated vector PDF of a MusicXML score, drawn on device by the bundled renderer.
//

import os
import UIKit
import WebKit

/// The paper of every exported PDF: A4 portrait, whatever the device's region.
enum PDFPaper {
    /// Page size in PDF points.
    static let points = CGSize(width: 595.28, height: 841.89)
    /// The renderer's page format name.
    static let pageFormat = "A4_P"
    /// Page width in CSS pixels (96 per inch; a PDF point is 1/72 inch).
    static var cssWidth: CGFloat { (points.width * 96 / 72).rounded() }
}

struct ScorePDF: Sendable {
    let data: Data
    let pageCount: Int
}

enum ScorePDFError: LocalizedError {
    case rendererMissing
    case loadFailed(String)
    case noPages
    case pageFailed(Int)

    var errorDescription: String? {
        switch self {
        case .rendererMissing: "The sheet music renderer is missing from the app."
        case .loadFailed(let detail): "The score could not be laid out on pages (\(detail))."
        case .noPages: "The score has no pages."
        case .pageFailed(let page): "Page \(page) of the score could not be drawn."
        }
    }

    /// Errors that another attempt would only repeat.
    var isFinal: Bool {
        switch self {
        case .rendererMissing, .noPages: true
        case .loadFailed, .pageFailed: false
        }
    }
}

/// Lays a score out on pages in an offscreen web view that is as wide as the paper, captures each
/// page as vector PDF (`WKWebView.pdf(configuration:)`), and composes them onto the paper with
/// page numbers. Like the on-screen view it loads only the bundled page and blocks all network access.
@MainActor
final class ScorePDFRenderer: NSObject, WKNavigationDelegate {
    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    private var navigation: CheckedContinuation<Void, Error>?

    static func pdf(document: String, title: String) async throws -> ScorePDF {
        do {
            return try await ScorePDFRenderer().render(document: document, title: title)
        } catch let error as ScorePDFError where error.isFinal {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // Most often the web content process died; try once more in a fresh one.
            logger.error("PDF export failed, retrying: \(error.localizedDescription, privacy: .public)")
            // As for the on-screen view: a process launched the instant another died can die too.
            try await Task.sleep(for: .seconds(1))
            return try await ScorePDFRenderer().render(document: document, title: title)
        }
    }

    private func render(document: String, title: String) async throws -> ScorePDF {
        let started = ContinuousClock.now
        let webView = try await loadPage(width: PDFPaper.cssWidth,
                                         height: PDFPaper.cssWidth * PDFPaper.points.height / PDFPaper.points.width)
        defer { webView.navigationDelegate = nil }
        let loaded = ContinuousClock.now
        try Task.checkCancellation()
        let result = try await webView.callAsyncJavaScript(
            "return await renderPages(xml, format);", arguments: ["xml": document, "format": PDFPaper.pageFormat],
            contentWorld: .page)
        guard let rects = (result as? [[Double]])?.compactMap(Self.rect(_:)), !rects.isEmpty else {
            throw ScorePDFError.noPages
        }
        let laidOut = ContinuousClock.now
        var pages: [Data] = []
        for (index, rect) in rects.enumerated() {
            try Task.checkCancellation()
            let configuration = WKPDFConfiguration()
            configuration.rect = rect
            let data = try await webView.pdf(configuration: configuration)
            guard Self.firstPage(of: data) != nil else { throw ScorePDFError.pageFailed(index + 1) }
            pages.append(data)
        }
        let captured = ContinuousClock.now
        // Drawing the pages onto the paper takes a while for a long score (about 0.35 s for 27
        // pages in the simulator, more on a phone), so it is done off the main thread.
        let data = try await Self.compose(pages, title: title)
        let done = ContinuousClock.now
        Self.logger.notice("PDF: pages=\(pages.count) bytes=\(data.count) paper=A4 seconds=\(Self.seconds(done - started), format: .fixed(precision: 3)) load=\(Self.seconds(loaded - started), format: .fixed(precision: 3)) layout=\(Self.seconds(laidOut - loaded), format: .fixed(precision: 3)) capture=\(Self.seconds(captured - laidOut), format: .fixed(precision: 3)) compose=\(Self.seconds(done - captured), format: .fixed(precision: 3))")
        return ScorePDF(data: data, pageCount: pages.count)
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    private static func rect(_ values: [Double]) -> CGRect? {
        guard values.count == 4, values.allSatisfy(\.isFinite), values[2] > 0, values[3] > 0 else { return nil }
        return CGRect(x: values[0], y: values[1], width: values[2], height: values[3])
    }

    private func loadPage(width: CGFloat, height: CGFloat) async throws -> WKWebView {
        guard let page = ScoreWebView.pageURL else { throw ScorePDFError.rendererMissing }
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.defaultWebpagePreferences.allowsContentJavaScript = true
        do {
            try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        } catch {
            // The CSP and the navigation policy still keep the page offline.
            Self.logger.error("Content rules failed to compile: \(error.localizedDescription, privacy: .public)")
        }
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: width, height: height), configuration: configuration)
        webView.navigationDelegate = self
        // When a web content process cannot launch, WebKit calls no delegate method at all.
        let watchdog = Task { [weak self] in
            try? await Task.sleep(for: ScoreWebView.Coordinator.loadTimeout)
            if !Task.isCancelled { self?.finishNavigation(ScorePDFError.loadFailed("timed out")) }
        }
        defer { watchdog.cancel() }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            navigation = continuation
            webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        }
        return webView
    }

    private func finishNavigation(_ error: Error?) {
        guard let navigation else { return }
        self.navigation = nil
        if let error { navigation.resume(throwing: error) } else { navigation.resume() }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        finishNavigation(nil)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        finishNavigation(ScorePDFError.loadFailed(error.localizedDescription))
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        finishNavigation(ScorePDFError.loadFailed(error.localizedDescription))
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        finishNavigation(ScorePDFError.loadFailed("the web content process ended"))
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let url = navigationAction.request.url else { return .cancel }
        return url.isFileURL || url.scheme == "about" ? .allow : .cancel
    }

    private nonisolated static func firstPage(of data: Data) -> CGPDFPage? {
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGPDFDocument(provider)?.page(at: 1)
    }

    /// Draws each captured page (a one-page PDF with the paper's aspect ratio) across the paper's
    /// width and numbers the pages at the bottom centre. Runs off the main actor.
    @concurrent
    private nonisolated static func compose(_ pages: [Data], title: String) async throws -> Data {
        let bounds = CGRect(origin: .zero, size: PDFPaper.points)
        let format = UIGraphicsPDFRendererFormat()
        format.documentInfo = [
            kCGPDFContextTitle as String: title,
            kCGPDFContextCreator as String: "Piano Transcriber",
        ]
        let numberAttributes: [NSAttributedString.Key: Any] = [
            .font: UIFont(name: "Times New Roman", size: 10) ?? UIFont.systemFont(ofSize: 10),
            .foregroundColor: UIColor.black,
        ]
        var failedPage: Int?
        let data = UIGraphicsPDFRenderer(bounds: bounds, format: format).pdfData { context in
            for (index, pageData) in pages.enumerated() {
                if Task.isCancelled { return }
                guard let page = firstPage(of: pageData) else { failedPage = index + 1; return }
                context.beginPage()
                let cg = context.cgContext
                let source = page.getBoxRect(.mediaBox)
                let scale = bounds.width / source.width
                cg.saveGState()
                // UIKit's PDF context is flipped; PDF pages draw bottom-up. Align the page to the top.
                cg.translateBy(x: 0, y: source.height * scale)
                cg.scaleBy(x: scale, y: -scale)
                cg.translateBy(x: -source.minX, y: -source.minY)
                cg.clip(to: source)
                cg.drawPDFPage(page)
                cg.restoreGState()
                let number = NSAttributedString(string: "\(index + 1)", attributes: numberAttributes)
                let size = number.size()
                number.draw(at: CGPoint(x: (bounds.width - size.width) / 2, y: bounds.height - 28 - size.height))
            }
        }
        try Task.checkCancellation()
        if let failedPage { throw ScorePDFError.pageFailed(failedPage) }
        return data
    }
}

/// Sheet music shared as a PDF. The sheet music screen makes the file first (`writeTemporaryFile`,
/// with the screen showing that it is busy) and then offers it in the share sheet; the last PDF is
/// kept, so sharing the same score again is immediate.
struct SheetMusicPDFExport: Sendable {
    let title: String
    let document: String

    var fileName: String {
        MidiExport.fileName(title: title, fileExtension: ".pdf")
    }

    func pdf() async throws -> ScorePDF {
        try await ScorePDFCache.shared.pdf(document: document, title: title)
    }

    /// Writes the PDF to its own folder under `temporaryDirectory` and returns its URL.
    func writeTemporaryFile() async throws -> URL {
        let data = try await pdf().data
        try Task.checkCancellation()
        return try await Self.write(data, named: fileName)
    }

    @concurrent
    private static func write(_ data: Data, named fileName: String) async throws -> URL {
        let folder = MidiExport.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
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
}

/// Keeps the most recent PDF and shares one rendering between concurrent requests for it. When
/// every request for a rendering still in progress has been cancelled, the rendering is cancelled.
@MainActor
final class ScorePDFCache {
    static let shared = ScorePDFCache()

    typealias Render = @Sendable (_ document: String, _ title: String) async throws -> ScorePDF

    private struct Key: Equatable {
        let document: String
        let title: String
    }

    /// One request waiting for the rendering; leaves it once, when it is answered or cancelled.
    @MainActor private final class Waiter {
        var left = false
    }

    private let render: Render
    private var key: Key?
    private var task: Task<ScorePDF, Error>?
    /// Requests waiting for `task` that have not been cancelled.
    private var waiting = 0

    init(render: @escaping Render = { try await ScorePDFRenderer.pdf(document: $0, title: $1) }) {
        self.render = render
    }

    func pdf(document: String, title: String) async throws -> ScorePDF {
        try Task.checkCancellation()
        let requested = Key(document: document, title: title)
        if requested != key || task == nil {
            key = requested
            waiting = 0
            let render = render
            task = Task { try await render(document, title) }
        }
        let current = task!
        let waiter = Waiter()
        waiting += 1
        let pdf: ScorePDF
        do {
            pdf = try await withTaskCancellationHandler {
                try await current.value
            } onCancel: {
                Task { @MainActor in self.leave(current, waiter, cancelled: true) }
            }
        } catch {
            leave(current, waiter, cancelled: false)
            // Let the next request try again.
            if task == current { key = nil; task = nil; waiting = 0 }
            throw error
        }
        leave(current, waiter, cancelled: false)
        // A request cancelled while others kept the rendering going gets no PDF.
        try Task.checkCancellation()
        return pdf
    }

    private func leave(_ rendering: Task<ScorePDF, Error>, _ waiter: Waiter, cancelled: Bool) {
        guard !waiter.left else { return }
        waiter.left = true
        guard task == rendering else { return }
        waiting -= 1
        if cancelled, waiting == 0 {
            // Nobody wants this PDF any more: stop drawing it, and draw it afresh when asked again.
            rendering.cancel()
            key = nil
            task = nil
        }
    }
}
