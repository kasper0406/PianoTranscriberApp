//
//  ScorePDFRenderer.swift
//  PianoTranscriber
//
//  Paginated vector PDF of a MusicXML score, drawn on device by the bundled renderer.
//

import CoreTransferable
import os
import UIKit
import WebKit

/// Paper for PDF export.
enum PaperSize: String, Sendable, CaseIterable {
    case a4
    case letter

    /// Page size in PDF points.
    var points: CGSize {
        switch self {
        case .a4: CGSize(width: 595.28, height: 841.89)
        case .letter: CGSize(width: 612, height: 792)
        }
    }

    /// The renderer's page format name.
    var pageFormat: String {
        switch self {
        case .a4: "A4_P"
        case .letter: "Letter_P"
        }
    }

    /// Page width in CSS pixels (96 per inch; a PDF point is 1/72 inch).
    var cssWidth: CGFloat { (points.width * 96 / 72).rounded() }

    /// Regions that use US Letter; everywhere else uses A4.
    private static let letterRegions: Set<String> = ["US", "CA", "MX", "PH", "CL", "CO", "VE", "PR", "GT", "CR", "PA",
                                                      "DO", "SV", "NI", "HN", "BZ"]

    /// In DEBUG builds `-PTPaperSize a4|letter` overrides the locale's paper.
    static func preferred(for locale: Locale = .current) -> PaperSize {
        #if DEBUG
        if let override = UserDefaults.standard.string(forKey: "PTPaperSize").flatMap(PaperSize.init(rawValue:)) {
            return override
        }
        #endif
        if let region = locale.region?.identifier, letterRegions.contains(region) { return .letter }
        return locale.measurementSystem == .us ? .letter : .a4
    }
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

    static func pdf(document: String, title: String, paper: PaperSize = .preferred()) async throws -> ScorePDF {
        do {
            return try await ScorePDFRenderer().render(document: document, title: title, paper: paper)
        } catch let error as ScorePDFError where error.isFinal {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // Most often the web content process died; try once more in a fresh one.
            logger.error("PDF export failed, retrying: \(error.localizedDescription, privacy: .public)")
            // As for the on-screen view: a process launched the instant another died can die too.
            try await Task.sleep(for: .seconds(1))
            return try await ScorePDFRenderer().render(document: document, title: title, paper: paper)
        }
    }

    private func render(document: String, title: String, paper: PaperSize) async throws -> ScorePDF {
        let started = ContinuousClock.now
        let webView = try await loadPage(width: paper.cssWidth, height: paper.cssWidth * paper.points.height / paper.points.width)
        defer { webView.navigationDelegate = nil }
        try Task.checkCancellation()
        let result = try await webView.callAsyncJavaScript(
            "return await renderPages(xml, format);", arguments: ["xml": document, "format": paper.pageFormat],
            contentWorld: .page)
        guard let rects = (result as? [[Double]])?.compactMap(Self.rect(_:)), !rects.isEmpty else {
            throw ScorePDFError.noPages
        }
        var pages: [CGPDFPage] = []
        for (index, rect) in rects.enumerated() {
            try Task.checkCancellation()
            let configuration = WKPDFConfiguration()
            configuration.rect = rect
            let data = try await webView.pdf(configuration: configuration)
            guard let provider = CGDataProvider(data: data as CFData),
                  let page = CGPDFDocument(provider)?.page(at: 1) else {
                throw ScorePDFError.pageFailed(index + 1)
            }
            pages.append(page)
        }
        let data = Self.compose(pages, title: title, paper: paper)
        let elapsed = ContinuousClock.now - started
        Self.logger.notice("PDF: pages=\(pages.count) bytes=\(data.count) paper=\(paper.rawValue, privacy: .public) seconds=\(Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18, format: .fixed(precision: 3))")
        return ScorePDF(data: data, pageCount: pages.count)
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

    /// Draws each captured page across the paper's width (the capture has the paper's aspect ratio)
    /// and numbers the pages at the bottom centre.
    private static func compose(_ pages: [CGPDFPage], title: String, paper: PaperSize) -> Data {
        let bounds = CGRect(origin: .zero, size: paper.points)
        let format = UIGraphicsPDFRendererFormat()
        format.documentInfo = [
            kCGPDFContextTitle as String: title,
            kCGPDFContextCreator as String: "Piano Transcriber",
        ]
        let numberAttributes: [NSAttributedString.Key: Any] = [
            .font: UIFont(name: "Times New Roman", size: 10) ?? UIFont.systemFont(ofSize: 10),
            .foregroundColor: UIColor.black,
        ]
        return UIGraphicsPDFRenderer(bounds: bounds, format: format).pdfData { context in
            for (index, page) in pages.enumerated() {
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
    }
}

/// Sheet music shared as a PDF (`ShareLink(item:)`). The PDF is drawn when the share sheet asks
/// for it; the last one is kept, so sharing the same score again is immediate.
struct SheetMusicPDFExport: Transferable, Sendable {
    let title: String
    let document: String

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .pdf) { export in
            SentTransferredFile(try await export.writeTemporaryFile())
        }
        .suggestedFileName { $0.fileName }
    }

    var fileName: String {
        MidiExport.fileName(title: title, fileExtension: ".pdf")
    }

    func pdf(paper: PaperSize = .preferred()) async throws -> ScorePDF {
        try await ScorePDFCache.shared.pdf(document: document, title: title, paper: paper)
    }

    /// Writes the PDF to its own folder under `temporaryDirectory` and returns its URL.
    func writeTemporaryFile() async throws -> URL {
        let data = try await pdf().data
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

/// Keeps the most recent PDF and shares one rendering between concurrent requests for it.
@MainActor
final class ScorePDFCache {
    static let shared = ScorePDFCache()

    private struct Key: Equatable {
        let document: String
        let title: String
        let paper: PaperSize
    }

    private var key: Key?
    private var task: Task<ScorePDF, Error>?

    func pdf(document: String, title: String, paper: PaperSize) async throws -> ScorePDF {
        let requested = Key(document: document, title: title, paper: paper)
        if requested != key || task == nil {
            key = requested
            task = Task { try await ScorePDFRenderer.pdf(document: document, title: title, paper: paper) }
        }
        let current = task!
        do {
            return try await current.value
        } catch {
            // Let the next request try again.
            if task == current { key = nil; task = nil }
            throw error
        }
    }
}
