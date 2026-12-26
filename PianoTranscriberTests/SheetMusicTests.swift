//
//  SheetMusicTests.swift
//  PianoTranscriberTests
//
//  The sheet music screen around midi-to-score's engine: the scorer's input contract, the bundled
//  score page (drawing, taps, PDF export), the PDF cache, the options a piece is printed with
//  (renditions, which notes, title and composer, repeats folded) and the session's renditions.
//  Scores come from the reference cases in `Fixtures/ScoreEngine` (`ScoreEngineTests` checks them
//  against upstream); `Fixtures/SheetMusic/renderer` holds documents for the page alone.
//

import XCTest
import PDFKit
import UniformTypeIdentifiers
import WebKit
@testable import PianoTranscriber

/// Documents the score page is tested with.
private struct RendererFixture {
    let title: String
    let expectedMusicXML: String

    static func url(_ path: String) throws -> URL {
        let file = path as NSString
        return try XCTUnwrap(Bundle(for: SheetMusicTests.self).url(
            forResource: (file.lastPathComponent as NSString).deletingPathExtension, withExtension: file.pathExtension,
            subdirectory: "Fixtures/SheetMusic/" + file.deletingLastPathComponent),
            "Fixtures/SheetMusic/\(path) is not in the test bundle")
    }

    /// Upstream's document for the `fixture` reference case (every note, repeats written out).
    static func load() throws -> RendererFixture {
        let reference = try EngineReference.load("fixture")
        return RendererFixture(title: reference.input.title, expectedMusicXML: try reference.document("expected_unfolded.musicxml"))
    }
}

final class SheetMusicTests: XCTestCase {

    // MARK: - Input contract

    /// The scorer reads a transcription's offsets as its `noteEnd` says: key releases (model v0.5.0 on,
    /// stored format 2) as `.keyRelease`, sounding lengths (earlier models, format 1) as `.sustainExtended`.
    /// The engine's input numbers the notes in order and gives the on/off pedal a depth of 1, either way.
    func testScorerOffsetsFollowTheTranscriptionsNoteEnd() throws {
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: .keyRelease), .keyRelease)
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: .soundEnd), .sustainExtended)
        let notes = [TranscribedNote(onset: 1, offset: 2, key: 64, velocity: 80), TranscribedNote(onset: 0.5, offset: 0.6, key: 60, velocity: 70)]
        let pedals = [SustainPedalEvent(onset: 0.2, offset: 1.5)]
        for (noteEnd, offsets) in [(NoteEnd.keyRelease, NoteOffsets.keyRelease), (.soundEnd, .sustainExtended)] {
            // As the library reopens it: the stored format version says what the offsets mean.
            let stored = try TranscriptionEvents.decode(try TranscriptionEvents(notes: notes, pedals: pedals, noteEnd: noteEnd).encoded())
            let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: stored.notes, pedals: stored.pedals,
                                              noteEnd: stored.noteEnd)
            XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: transcription.noteEnd), offsets, "\(noteEnd)")
            let input = try SheetMusicPipeline.input(from: transcription)
            XCTAssertEqual(input.notes.map(\.id), ["n0", "n1"])
            XCTAssertEqual(input.notes.map(\.onset), [0.5, 1])
            XCTAssertEqual(input.notes.map(\.offset), [0.6, 2])
            XCTAssertEqual(input.notes.map(\.pitch), [60, 64])
            XCTAssertEqual(input.notes.map(\.velocity), [70, 80])
            XCTAssertEqual(input.pedals, [EnginePedal(onset: 0.2, offset: 1.5, value: 1)])
        }
        // A fresh transcription is key-release (what `TranscriptionEngine` returns since v0.5.0).
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes).noteEnd),
                       .keyRelease)
    }

    // MARK: - Renderer

    /// The iOS 26.3.1 simulator runtime (23D8133, WebKit 8623.2.7.10.4) has a JavaScriptCore bug
    /// that kills web content processes at random and then often fails to launch new ones (WebKit
    /// bugs 303878, 304052, 304031; the 26.1 runtime and devices are unaffected). There, a web
    /// process failure skips the test; any other failure, and any failure elsewhere, still fails it.
    @MainActor
    private func onWorkingWebKit(_ body: @MainActor () async throws -> Void) async throws {
        do {
            try await body()
        } catch where Self.onBrokenSimulatorRuntime && Self.isWebProcessFailure(error) {
            throw XCTSkip("Web content process failed on the iOS 26.3.1 simulator runtime (JavaScriptCore bug): \(error)")
        }
    }

    private static var onBrokenSimulatorRuntime: Bool {
        #if targetEnvironment(simulator)
        let environment = ProcessInfo.processInfo.environment
        return environment["SIMULATOR_RUNTIME_BUILD_VERSION"] == "23D8133"
            || ProcessInfo.processInfo.operatingSystemVersionString.contains("23D8133")
        #else
        return false
        #endif
    }

    private static func isWebProcessFailure(_ error: Error) -> Bool {
        if let error = error as? WKError {
            return [.webContentProcessTerminated, .webViewInvalidated, .javaScriptResultTypeIsUnsupported].contains(error.code)
        }
        if let error = error as? ScorePDFError, case .loadFailed = error { return true }
        if (error as? URLError)?.code == .timedOut { return true }
        // What WebKit throws when it cannot launch a web content process.
        return String(describing: error).contains("InvalidTransition")
    }

    /// The bundled renderer draws a score from a MusicXML string with the network blocked, and
    /// the page cannot reach the network.
    @MainActor
    func testScorePageRendersOfflineAndCannotReachNetwork() async throws {
        try await onWorkingWebKit(checkScorePageRendersOffline)
    }

    @MainActor
    private func checkScorePageRendersOffline() async throws {
        let fx = try RendererFixture.load()
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 400, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()

        let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": fx.expectedMusicXML],
                                                        contentWorld: .page)
        XCTAssertGreaterThan((svgs as? Int) ?? 0, 0, "no SVG drawn")
        let notes = try await webView.callAsyncJavaScript("return document.querySelectorAll('#score .vf-stavenote').length;",
                                                         contentWorld: .page)
        XCTAssertGreaterThan((notes as? Int) ?? 0, 0, "no notes drawn")

        let fetchResult = try await webView.callAsyncJavaScript(
            "try { await fetch('https://example.com/'); return 'loaded'; } catch (e) { return 'blocked'; }", contentWorld: .page)
        XCTAssertEqual(fetchResult as? String, "blocked")
    }

    /// A tap on one note of a chord reports that note, not another member of the chord (they are
    /// drawn in one SVG group, so each is measured by its own notehead).
    @MainActor
    func testTapOnAChordNoteReportsThatNote() async throws {
        try await onWorkingWebKit(checkTapOnAChordNote)
    }

    @MainActor
    private func checkTapOnAChordNote() async throws {
        // Bar 1: a quarter rest, then C4 + C5 + G5 on beat 2, then a half rest.
        let xml = """
            <?xml version="1.0" encoding="UTF-8"?>
            <score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
            <part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
            <note><rest/><duration>1</duration><type>quarter</type></note>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><chord/><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><chord/><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><rest/><duration>2</duration><type>half</type></note>
            </measure></part></score-partwise>
            """
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml], contentWorld: .page)
        // Tap the centre of each notehead, bottom to top.
        let taps = try await webView.callAsyncJavaScript("""
            const chord = Array.from(document.querySelectorAll("#score .vf-stavenote"))
              .find((n) => n.querySelectorAll(".vf-notehead").length === 3);
            const heads = Array.from(chord.querySelectorAll(".vf-notehead"))
              .map((h) => h.getBoundingClientRect())
              .sort((a, b) => b.top - a.top);
            return heads.map((r) => {
              const m = tapMessageAt(r.left + r.width / 2 + window.scrollX, r.top + r.height / 2 + window.scrollY);
              return m ? [m.kind, m.measureIndex, m.quarter, m.pitch, m.measureStart, m.measureLength] : null;
            });
            """, contentWorld: .page)
        let messages = try XCTUnwrap(taps as? [Any])
        XCTAssertEqual(messages.count, 3, "\(messages)")
        let pitches = messages.compactMap { ($0 as? [Any])?[3] as? Int }
        XCTAssertEqual(pitches, [60, 72, 79], "\(messages)")
        for message in messages {
            let fields = try XCTUnwrap(message as? [Any])
            XCTAssertEqual(fields[0] as? String, "note")
            XCTAssertEqual(fields[1] as? Int, 0)
            XCTAssertEqual(fields[2] as? Double, 1)
            // Where its measure is, so the app finds the note by its offset into the measure.
            XCTAssertEqual(fields[4] as? Double, 0)
            XCTAssertEqual(fields[5] as? Double, 4)
            let tap = ScoreTap(message: ["kind": fields[0], "measureIndex": fields[1], "quarter": fields[2], "pitch": fields[3],
                                         "measureStart": fields[4], "measureLength": fields[5], "revision": 1], measureCount: 1)
            XCTAssertEqual(tap?.kind, .note(offset: 1, length: 4, pitch: fields[3] as? Int))
        }
    }

    /// Taps name the drawing they were made on, and none is named while a new document is being
    /// drawn, so a tap on the outgoing score is never applied to its replacement.
    @MainActor
    func testTapsNameTheDrawingTheyWereMadeOn() async throws {
        try await onWorkingWebKit(checkTapRevision)
    }

    @MainActor
    private func checkTapRevision() async throws {
        let fx = try RendererFixture.load()
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        let before = try await webView.callAsyncJavaScript("return scoreRevision === null;", contentWorld: .page)
        XCTAssertEqual(before as? Bool, true)
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml, 7);", arguments: ["xml": fx.expectedMusicXML],
                                                  contentWorld: .page)
        let drawn = try await webView.callAsyncJavaScript("return scoreRevision;", contentWorld: .page)
        XCTAssertEqual(drawn as? Int, 7)
        let next = try await webView.callAsyncJavaScript("""
            const drawing = renderScore(xml, 8);
            const during = scoreRevision;
            await drawing;
            return [during === null, scoreRevision];
            """, arguments: ["xml": fx.expectedMusicXML], contentWorld: .page)
        let values = try XCTUnwrap(next as? [Any])
        XCTAssertEqual(values.first as? Bool, true, "no drawing is named while one is being drawn")
        XCTAssertEqual(values.last as? Int, 8)
    }

    /// The pointer hits the clear sheet over the score, never the drawing: looking up what is under it
    /// in a long score froze the page while scrolling. A click on a note still reports that note.
    @MainActor
    func testThePointerHitsTheSheetOverTheScore() async throws {
        try await onWorkingWebKit {
            let fx = try RendererFixture.load()
            let page = try XCTUnwrap(ScoreWebView.pageURL)
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            try await ScoreWebView.blockNetwork(in: configuration.userContentController)
            let taps = TapRecorder()
            configuration.userContentController.add(taps, contentWorld: .page, name: "scoreTap")
            let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
            let loaded = NavigationWaiter()
            webView.navigationDelegate = loaded
            webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
            try await loaded.wait()
            let hit = try await webView.callAsyncJavaScript("""
                await renderScore(xml, 7);
                setAdjust(true, -1, -1, false);
                window.scrollTo(0, 60);
                const head = document.querySelector("#score .vf-notehead").getBoundingClientRect();
                const x = head.left + head.width / 2, y = head.top + head.height / 2;
                const target = document.elementFromPoint(x, y);
                target.dispatchEvent(new MouseEvent("click", { view: window, bubbles: true, clientX: x, clientY: y }));
                return target.id;
                """, arguments: ["xml": fx.expectedMusicXML], contentWorld: .page)
            XCTAssertEqual(hit as? String, "score")
            try await Self.until { !taps.kinds.isEmpty }
            XCTAssertEqual(taps.kinds, ["note"])
        }
    }

    /// Review 3, finding 3: a drawing that never finishes (the page stopped responding) ends in the
    /// error state, which offers Try Again, instead of leaving editing disabled for good.
    @MainActor
    func testADrawingThatNeverFinishesFails() async throws {
        try await onWorkingWebKit(checkStalledRender)
    }

    @MainActor
    private func checkStalledRender() async throws {
        final class Reports { var errors: [String] = []; var rendered: [Int] = [] }
        let fx = try RendererFixture.load()
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.userContentController.addUserScript(WKUserScript(
            source: "window.renderScore = () => new Promise(() => {});", injectionTime: .atDocumentEnd, forMainFrameOnly: true))
        let reports = Reports()
        let coordinator = ScoreWebView.Coordinator(onError: { reports.errors.append($0) })
        coordinator.onRendered = { reports.rendered.append($0) }
        coordinator.renderTimeout = .milliseconds(500)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        webView.navigationDelegate = coordinator
        coordinator.load(fx.expectedMusicXML, into: webView)
        let deadline = ContinuousClock.now + .seconds(20)
        while reports.errors.isEmpty && ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertEqual(reports.errors, ["The score could not be drawn."])
        XCTAssertTrue(reports.rendered.isEmpty)
    }

    /// Review 3, finding 4: when the viewer's web content process ends, the screen is told nothing is
    /// drawn, so editing waits for the replacement viewer to draw the score.
    @MainActor
    func testEditingWaitsForTheRedrawAfterTheViewerStops() {
        var rendered: [Int] = []
        let coordinator = ScoreWebView.Coordinator(onError: { _ in })
        coordinator.onRendered = { rendered.append($0) }
        coordinator.webViewWebContentProcessDidTerminate(WKWebView(frame: .zero))
        XCTAssertEqual(rendered, [ScoreWebView.nothingDrawn])
        XCTAssertLessThan(ScoreWebView.nothingDrawn, 0, "never a sheet revision")
    }

    /// A long title wraps (or shrinks) to stay inside a phone-width view instead of running off both edges.
    @MainActor
    func testLongTitleFitsOnPhoneWidth() async throws {
        try await onWorkingWebKit(checkLongTitleFits)
    }

    @MainActor
    private func checkLongTitleFits() async throws {
        let fx = try RendererFixture.load()
        let title = "Chopin - Nocturne in E Flat Major (Op. 9 No. 2)"
        let xml = fx.expectedMusicXML.replacingOccurrences(
            of: "<work-title>\(fx.title)</work-title>", with: "<work-title>\(title)</work-title>")
        XCTAssertNotEqual(xml, fx.expectedMusicXML)
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 402, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml], contentWorld: .page)
        // The title is the first page label: one <text> per line, above the first staff.
        let extent = try await webView.callAsyncJavaScript("""
            const svg = document.querySelector("#score svg");
            const box = svg.getBoundingClientRect();
            const lines = Array.from(svg.querySelectorAll("text")).filter((t) => ["Chopin", "Nocturne", "Major"].some((w) => t.textContent.includes(w)));
            return lines.map((t) => { const r = t.getBoundingClientRect(); return [r.left - box.left, r.right - box.left, r.top - box.top, box.width, t.textContent]; });
            """, contentWorld: .page) as? [[Any]]
        let lines = try XCTUnwrap(extent)
        XCTAssertGreaterThan(lines.count, 1, "title should wrap: \(lines)")
        XCTAssertEqual(lines.compactMap { $0[4] as? String }.joined(separator: " ")
            .split(separator: " ").joined(separator: " "), "Chopin Nocturne in E Flat Major (Op. 9 No. 2)")
        for line in lines {
            let left = try XCTUnwrap(line[0] as? Double), right = try XCTUnwrap(line[1] as? Double)
            let top = try XCTUnwrap(line[2] as? Double), width = try XCTUnwrap(line[3] as? Double)
            XCTAssertGreaterThanOrEqual(left, 0, "\(line)")
            XCTAssertLessThanOrEqual(right, width, "\(line)")
            XCTAssertGreaterThanOrEqual(top, 0, "\(line)")
        }
    }

    // MARK: - Export

    /// The fixture exports as vector PDF pages of the right paper size: titled, numbered, and
    /// paginated the same way every time.
    @MainActor
    func testFixturePDFIsPaginatedVectorPages() async throws {
        try await onWorkingWebKit(checkFixturePDF)
    }

    @MainActor
    private func checkFixturePDF() async throws {
        let fx = try RendererFixture.load()
        // Every export is A4 (595 x 842 pt), whatever the device region.
        let pdf = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title)
        let document = try XCTUnwrap(PDFDocument(data: pdf.data))
        print("[SheetMusic] fixture PDF A4: pages=\(pdf.pageCount) bytes=\(pdf.data.count)")
        XCTAssertGreaterThanOrEqual(pdf.pageCount, 1)
        XCTAssertEqual(document.pageCount, pdf.pageCount)
        XCTAssertEqual(pdf.pageCount, 1, "page count changed")
        XCTAssertGreaterThan(pdf.data.count, 20_000, "suspiciously small")
        XCTAssertEqual(document.documentAttributes?[PDFDocumentAttribute.titleAttribute] as? String, fx.title)
        for index in 0..<document.pageCount {
            let page = try XCTUnwrap(document.page(at: index))
            let bounds = page.bounds(for: .mediaBox)
            XCTAssertEqual(bounds.width, 595.28, accuracy: 0.5)
            XCTAssertEqual(bounds.height, 841.89, accuracy: 0.5)
            // Vector output keeps text as text: the measure numbers and the page number.
            let text = page.string ?? ""
            let words = text.split(whereSeparator: \.isWhitespace)
            XCTAssertTrue(words.contains("\(index + 1)"), "page \(index + 1): \(text)")
            // Not just the page number the composer adds: the score's own text (measure numbers) too.
            XCTAssertGreaterThan(words.count, 1, "page \(index + 1) looks blank: \(text)")
            if index == 0 { XCTAssertTrue(text.contains(fx.title), "title missing: \(text)") }
        }
        let again = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title)
        XCTAssertEqual(again.pageCount, pdf.pageCount)
    }

    /// A score as dense as the largest one in the test library (La Campanella: 175 measures,
    /// 6,731 notes, 1.9 MB of MusicXML) draws on screen while its PDF is exported in a second
    /// web view at the same time, as when Share > PDF is tapped right away.
    /// Like the app, it tries once more if a web content process dies (see `onWorkingWebKit`).
    @MainActor
    func testLargeScoreRendersOnScreenWhileExportingPDF() async throws {
        let xml = Self.syntheticScore(measures: 260)
        XCTAssertGreaterThan(xml.utf8.count, 1_000_000)
        try await onWorkingWebKit {
            do {
                try await checkLargeScore(xml)
            } catch where Self.isWebProcessFailure(error) {
                print("[SheetMusic] large score attempt failed (\(error.localizedDescription)); retrying once")
                try await Task.sleep(for: .seconds(1))
                try await checkLargeScore(xml)
            }
        }
    }

    @MainActor
    private func checkLargeScore(_ xml: String) async throws {
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 1032, height: 1300), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()

        // A child task, so a failed attempt cancels and awaits its export before the retry.
        async let exported = ScorePDFRenderer.pdf(document: xml, title: "Large")
        let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml],
                                                         contentWorld: .page)
        let pdf = try await exported
        XCTAssertEqual(svgs as? Int, 1)
        let notes = try await webView.callAsyncJavaScript("return document.querySelectorAll('#score .vf-stavenote').length;",
                                                         contentWorld: .page)
        XCTAssertGreaterThan((notes as? Int) ?? 0, 260 * 16, "notes missing on screen")
        print("[SheetMusic] large PDF: pages=\(pdf.pageCount) bytes=\(pdf.data.count)")
        XCTAssertGreaterThan(pdf.pageCount, 20)
        XCTAssertEqual(PDFDocument(data: pdf.data)?.pageCount, pdf.pageCount)
    }

    /// Two measures the v0.3.0 writer produced for La Campanella: a voice that skips short spans
    /// with <forward> between triplet sixteenths. OSMD 3.0.0 throws on them as written ("Invalid
    /// note initialization object"); the page draws them with each <forward> as a hidden rest,
    /// on screen and in the PDF.
    @MainActor
    func testForwardBetweenTupletsDraws() async throws {
        let xml = try String(contentsOf: RendererFixture.url("renderer/forward_between_tuplets.musicxml"), encoding: .utf8)
        XCTAssertTrue(xml.contains("<forward>"))
        try await onWorkingWebKit {
            let page = try XCTUnwrap(ScoreWebView.pageURL)
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            try await ScoreWebView.blockNetwork(in: configuration.userContentController)
            let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 402, height: 800), configuration: configuration)
            let loaded = NavigationWaiter()
            webView.navigationDelegate = loaded
            webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
            try await loaded.wait()
            let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml],
                                                             contentWorld: .page)
            XCTAssertEqual(svgs as? Int, 1)
            let shown = try await webView.callAsyncJavaScript("""
                const heads = Array.from(document.querySelectorAll('#score .vf-notehead'));
                return [osmd.GraphicSheet.MeasureList.length,
                        heads.filter((g) => g.getAttribute('fill') !== '#00000000').length];
                """, contentWorld: .page) as? [Int]
            // Both measures, and a visible head for every note and written rest: the hidden rests
            // are drawn transparent.
            let visible = (xml.components(separatedBy: "<pitch>").count - 1) + (xml.components(separatedBy: "<rest").count - 1)
            XCTAssertEqual(shown, [2, visible])

            let pdf = try await ScorePDFRenderer.pdf(document: xml, title: "Forward between tuplets")
            XCTAssertEqual(PDFDocument(data: pdf.data)?.pageCount, pdf.pageCount)
            XCTAssertEqual(pdf.pageCount, 1)
        }
    }

    /// A two-staff 4/4 piano score: sixteenths with accidentals over three-note quarter chords,
    /// 28 notes a measure.
    static func syntheticScore(measures: Int) -> String {
        var out = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
            <score-partwise version="4.0"><work><work-title>Large</work-title></work>
            <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">

            """
        let steps = ["C", "D", "E", "F", "G", "A", "B"]
        func note(_ index: Int, octave: Int, duration: Int, type: String, staff: Int, chord: Bool = false) -> String {
            let alter = index % 5 == 0 ? "<alter>1</alter>" : ""
            let accidental = index % 5 == 0 ? "<accidental>sharp</accidental>" : ""
            return "<note>\(chord ? "<chord/>" : "")<pitch><step>\(steps[index % 7])</step>\(alter)<octave>\(octave)</octave></pitch>"
                + "<duration>\(duration)</duration><voice>\(staff)</voice><type>\(type)</type>\(accidental)<staff>\(staff)</staff></note>"
        }
        for m in 1...measures {
            out += "<measure number=\"\(m)\">"
            if m == 1 {
                out += "<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>"
                    + "<staves>2</staves><clef number=\"1\"><sign>G</sign><line>2</line></clef><clef number=\"2\"><sign>F</sign><line>4</line></clef></attributes>"
            }
            for i in 0..<16 { out += note(m * 3 + i, octave: 5 + (i / 8), duration: 1, type: "16th", staff: 1) }
            out += "<backup><duration>16</duration></backup>"
            for i in 0..<4 {
                for (k, step) in [0, 2, 4].enumerated() {
                    out += note(m + i + step, octave: 3, duration: 4, type: "quarter", staff: 2, chord: k > 0)
                }
            }
            out += "</measure>\n"
        }
        return out + "</part></score-partwise>\n"
    }

    func testExportFileNamesAndTypes() {
        XCTAssertEqual(SheetMusicPDFExport(title: "Chopin: Nocturne / Op. 9", document: "").fileName, "Chopin- Nocturne - Op. 9.pdf")
        XCTAssertEqual(MusicXMLExport(title: "...", document: "").fileName, "Transcription.musicxml")
        XCTAssertEqual(MusicXMLExport.contentType.identifier, "com.recordare.musicxml.uncompressed")
        XCTAssertEqual(UTType(filenameExtension: "musicxml")?.identifier, "com.recordare.musicxml.uncompressed")
        XCTAssertTrue(MusicXMLExport.contentType.conforms(to: .xml))
        XCTAssertEqual(MusicXMLExport.contentType.preferredFilenameExtension, "musicxml")
    }

    // MARK: - PDF cache

    /// Requests for the same PDF share one rendering, and a made PDF is reused.
    @MainActor
    func testPDFCacheSharesOneRendering() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        async let first = cache.pdf(document: "a", title: "A")
        async let second = cache.pdf(document: "a", title: "A")
        try await Self.until { stub.calls == 1 }
        stub.released = true
        let pages = try await [first.pageCount, second.pageCount]
        XCTAssertEqual(pages, [1, 1])
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 1, "the made PDF is reused")
        _ = try await cache.pdf(document: "b", title: "A")
        XCTAssertEqual(stub.calls, 2, "a changed document is drawn again")
    }

    /// Cancelling the only request (Cancel, or leaving the screen) stops the rendering, and the
    /// next request draws the PDF afresh.
    @MainActor
    func testPDFCacheCancelsRenderingNobodyWaitsFor() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        let request = Task { try await cache.pdf(document: "a", title: "A") }
        try await Self.until { stub.calls == 1 }
        request.cancel()
        try await Self.until { stub.cancellations == 1 }
        await XCTAssertThrowsCancellation(request)
        stub.released = true
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 2)
    }

    /// A cancelled request gets no PDF, but the rendering goes on for another request waiting for it.
    @MainActor
    func testPDFCacheKeepsRenderingForRemainingRequest() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        let cancelled = Task { try await cache.pdf(document: "a", title: "A") }
        let kept = Task { try await cache.pdf(document: "a", title: "A") }
        try await Self.until { stub.calls == 1 }
        try await Task.sleep(for: .milliseconds(50))   // both are waiting
        cancelled.cancel()
        try await Task.sleep(for: .milliseconds(50))
        stub.released = true
        let pdf = try await kept.value
        XCTAssertEqual(pdf.pageCount, 1)
        await XCTAssertThrowsCancellation(cancelled)
        XCTAssertEqual(stub.cancellations, 0)
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 1, "the PDF made for the remaining request is kept")
    }

    private struct TimedOut: Error {}

    @MainActor
    private static func until(_ condition: @MainActor () -> Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while !condition() {
            guard ContinuousClock.now < deadline else {
                XCTFail("condition not met in time", file: file, line: line)
                throw TimedOut()
            }
            try await Task.sleep(for: .milliseconds(5))
        }
    }
}

/// Stands in for the PDF renderer: counts renderings, which wait until `released` (or are cancelled).
@MainActor
private final class StubPDFRenderer {
    var calls = 0
    var cancellations = 0
    var released = false

    nonisolated var render: ScorePDFCache.Render {
        { [self] _, _ in try await self.draw() }
    }

    private func draw() async throws -> ScorePDF {
        calls += 1
        do {
            while !released { try await Task.sleep(for: .milliseconds(5)) }
        } catch {
            cancellations += 1
            throw error
        }
        return ScorePDF(data: Data("%PDF".utf8), pageCount: 1)
    }
}

private func XCTAssertThrowsCancellation<T: Sendable>(_ task: Task<T, Error>, file: StaticString = #filePath, line: UInt = #line) async {
    do {
        _ = try await task.value
        XCTFail("expected cancellation", file: file, line: line)
    } catch {
        XCTAssertTrue(error is CancellationError, "\(error)", file: file, line: line)
    }
}

/// Keeps the kinds of the taps the page reports.
@MainActor
private final class TapRecorder: NSObject, WKScriptMessageHandler {
    var kinds: [String] = []

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        kinds.append((message.body as? [String: Any])?["kind"] as? String ?? "?")
    }
}

/// Resumes once a web view finishes (or fails) its navigation.
@MainActor
private final class NavigationWaiter: NSObject, WKNavigationDelegate {
    private var continuation: CheckedContinuation<Void, Error>?
    private var result: Result<Void, Error>?

    /// Times out because WebKit calls no delegate method when a web content process fails to launch.
    func wait() async throws {
        if let result { return try result.get() }
        let timeout = Task { [weak self] in
            try? await Task.sleep(for: ScoreWebView.Coordinator.loadTimeout)
            if !Task.isCancelled { self?.finish(.failure(URLError(.timedOut))) }
        }
        defer { timeout.cancel() }
        try await withCheckedThrowingContinuation { continuation = $0 }
    }

    /// Simulator runtimes with the JavaScriptCore pointer bug kill web content processes at
    /// random (iOS 26.3.1 simulator, WebKit 8623.2.7.10.4).
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        finish(.failure(WKError(.webContentProcessTerminated)))
    }

    private func finish(_ r: Result<Void, Error>) {
        guard result == nil else { return }
        result = r
        continuation?.resume(with: r)
        continuation = nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { finish(.success(())) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { finish(.failure(error)) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        finish(.failure(error))
    }
}

// MARK: - Score options (which notes the score prints) and renditions

/// A reference case scored through the app's engine (networks replayed), without corrections.
private func scoredReference(_ name: String) async throws -> (ScoredSheet, EngineReference) {
    let reference = try EngineReference.load(name)
    return (try await ScoreEngineTests.score(reference).0, reference)
}

@MainActor
final class ScoreOptionsTests: XCTestCase {
    private final class Saved {
        var options: [ScoreOptions] = []
        var fails = false
    }

    func testOptionsAreSavedVersionedAndReadBackTolerantly() throws {
        for notes in ScoreOptions.Notes.allCases {
            let options = ScoreOptions(notes: notes)
            XCTAssertEqual(ScoreOptions.decode(try options.encoded()), options)
        }
        XCTAssertEqual(String(decoding: try ScoreOptions(notes: .easy).encoded(), as: UTF8.self), #"{"foldRepeats":true,"formatVersion":1,"notes":"easy"}"#)
        XCTAssertTrue(ScoreOptions().isDefault)
        XCTAssertFalse(ScoreOptions(notes: .clean).isDefault)
        // Nothing saved, a value from another version, missing fields and damaged bytes read as the default.
        XCTAssertEqual(ScoreOptions.decode(nil), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":7,"notes":"expert"}"#.utf8)), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":2,"notes":"clean","other":true}"#.utf8)), ScoreOptions(notes: .clean))
        XCTAssertEqual(ScoreOptions.decode(Data("{}".utf8)), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data([0xFF, 0x00])), ScoreOptions())
        for notes in ScoreOptions.Notes.allCases {
            XCTAssertFalse(notes.title.isEmpty)
            XCTAssertFalse(notes.explanation.isEmpty)
        }
    }

    /// Every choice of notes is written from the one scored result (the documents themselves are
    /// checked against upstream's by `ScoreEngineTests`): each rendition belongs to its sheet and
    /// key, and its bars are the measures it prints at the sheet's times.
    func testRenditionsAreWrittenFromTheScoredSheet() async throws {
        let (sheet, reference) = try await scoredReference("fixture")
        let title = reference.input.title
        let plain = try sheet.rendition(.init(notes: .all, foldRepeats: false, title: title, composer: ""))
        XCTAssertEqual(plain.document, sheet.document, "every note, as scored: the sheet's own document")
        XCTAssertEqual(plain.bars, sheet.bars)
        for notes in ScoreOptions.Notes.allCases {
            let key = SheetRendition.Key(notes: notes, foldRepeats: false, title: title, composer: "")
            let rendition = try sheet.rendition(key)
            XCTAssertTrue(rendition.matches(sheet: sheet, key: key))
            XCTAssertFalse(rendition.matches(sheet: sheet, key: .init(notes: notes, foldRepeats: false, title: "Other", composer: "")))
            XCTAssertTrue(rendition.bars.isWellFormed, notes.rawValue)
            XCTAssertEqual(rendition.bars.bars.map(\.number), MusicXMLMeasures.numbers(in: rendition.document),
                           "\(notes.rawValue): bars are the printed measures")
            XCTAssertEqual(rendition.bars.bars.map(\.start), sheet.bars.bars.map(\.start), "\(notes.rawValue): the same grid, so the same times")
        }
    }

    /// The title and composer are written into the header (and drawn and printed from it); the
    /// music is the same.
    func testTitleAndComposerChangeOnlyTheHeader() async throws {
        let (sheet, reference) = try await scoredReference("fixture")
        let expected = try reference.document("expected_unfolded.musicxml")
        let named = try sheet.rendition(.init(notes: .all, foldRepeats: false, title: "Étude in C", composer: "Carl Czerny"))
        XCTAssertTrue(named.document.contains("<work-title>Étude in C</work-title>"))
        XCTAssertTrue(named.document.contains("<creator type=\"composer\">Carl Czerny</creator>"))
        let plain = expected.split(separator: "\n"), withNames = named.document.split(separator: "\n")
        XCTAssertEqual(withNames.count, plain.count + 1, "one line more: the composer")
        let differing = withNames.filter { !plain.contains($0) }
        XCTAssertEqual(differing.map { $0.trimmingCharacters(in: .whitespaces) },
                       ["<work-title>Étude in C</work-title>", "<creator type=\"composer\">Carl Czerny</creator>"])
        // Simplified with a composer: the simplified music under the same header.
        let easy = try sheet.rendition(.init(notes: .easy, foldRepeats: false, title: "Étude in C", composer: "Carl Czerny"))
        let expectedEasy = try reference.document("expected_easy_unfolded.musicxml")
        XCTAssertEqual(easy.document.split(separator: "\n").filter { !$0.contains("creator") && !$0.contains("work-title") },
                       expectedEasy.split(separator: "\n").filter { !$0.contains("creator") && !$0.contains("work-title") })
    }

    /// The screen, the shared file and the roll never show a rendition of other options: a change
    /// of options is saved, then written; meanwhile the older rendition stays on screen but is not
    /// up to date (sharing waits). Adjusting shows the sheet as scored, every note.
    func testOptionChangesNeverShowAStaleScore() async throws {
        let (sheet, reference) = try await scoredReference("fixture")
        let title = reference.input.title
        let easyXML = try reference.document("expected_easy_unfolded.musicxml")
        let cleanXML = try reference.document("expected_clean_unfolded.musicxml")
        let saved = Saved()
        let model = SheetMusicModel(stored: nil, options: ScoreOptions(notes: .easy, foldRepeats: false), title: title,
                                    score: { _, _ in sheet }, save: { _ in },
                                    saveOptions: { options in
                                        if saved.fails { throw CocoaError(.fileWriteNoPermission) }
                                        saved.options.append(options)
                                    })
        await model.load()
        XCTAssertTrue(model.isUpToDate, "the first score shown is written with the piece's options")
        XCTAssertEqual(model.document, easyXML)
        XCTAssertEqual(model.readingDocument, easyXML)
        let revision = model.sheetRevision

        model.isAdjusting = true
        XCTAssertEqual(model.document, sheet.document, "adjusting shows every note")
        XCTAssertEqual(model.readingDocument, easyXML, "sharing is still the score as read")
        XCTAssertGreaterThan(model.sheetRevision, revision, "the view redraws")
        XCTAssertTrue(model.canEdit)
        model.isAdjusting = false
        XCTAssertEqual(model.document, easyXML)

        model.setOptions(ScoreOptions(notes: .clean, foldRepeats: false))
        XCTAssertEqual(saved.options, [ScoreOptions(notes: .clean, foldRepeats: false)], "saved before it is written")
        XCTAssertFalse(model.isUpToDate, "nothing is shared until the new choice is written")
        XCTAssertTrue(model.isWriting)
        await model.waitForRendition()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertFalse(model.isWriting)
        XCTAssertEqual(model.document, cleanXML)

        // A rename while the sheet is open.
        model.setNames(title: "Renamed", composer: "Someone")
        XCTAssertFalse(model.isUpToDate)
        await model.waitForRendition()
        XCTAssertTrue(try XCTUnwrap(model.readingDocument).contains("<work-title>Renamed</work-title>"))
        XCTAssertTrue(try XCTUnwrap(model.readingDocument).contains("<creator type=\"composer\">Someone</creator>"))

        // The shared MusicXML file is the score as read.
        let url = try MusicXMLExport(title: "Renamed", document: try XCTUnwrap(model.readingDocument)).writeTemporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), model.readingDocument)

        // Options that can't be saved are not taken.
        saved.fails = true
        let before = model.document
        model.setOptions(ScoreOptions(notes: .all))
        XCTAssertEqual(model.options, ScoreOptions(notes: .clean, foldRepeats: false))
        XCTAssertNotNil(model.notice)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.document, before)
    }

    /// A change of options while another is being written: only the newest is shown.
    func testOnlyTheNewestRenditionIsShown() async throws {
        let (sheet, reference) = try await scoredReference("fixture")
        let expected = try reference.document("expected_unfolded.musicxml")
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, title: reference.input.title, score: { _, _ in sheet }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.document, expected)
        model.setOptions(ScoreOptions(notes: .easy))
        model.setOptions(ScoreOptions(notes: .clean))
        model.setOptions(ScoreOptions(notes: .all, foldRepeats: false))
        await model.waitForRendition()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.document, expected)
    }

    /// The session keeps renditions by sheet and key: asked again it writes nothing; another
    /// scoring of the same piece (other corrections) is another sheet.
    func testSessionKeepsRenditionsBySheetAndKey() async throws {
        let session = SheetScoreSession()
        let (sheet, _) = try await scoredReference("fixture")
        let key = SheetRendition.Key(notes: .easy, foldRepeats: false, title: "Fixture", composer: "")
        XCTAssertNil(session.finishedRendition(of: sheet, key))
        let first = try await session.rendition(of: sheet, key)
        XCTAssertEqual(session.finishedRendition(of: sheet, key)?.document, first.document)
        let again = try await session.rendition(of: sheet, key)
        XCTAssertEqual(again.document, first.document)
        XCTAssertNil(session.finishedRendition(of: sheet, .init(notes: .clean, foldRepeats: false, title: "Fixture", composer: "")))
        let (rescored, _) = try await scoredReference("fixture")
        XCTAssertNil(session.finishedRendition(of: rescored, key), "a rendition belongs to the sheet it was written from")
    }
}

// MARK: - Repeats folded (upstream's repeat detection)

@MainActor
final class ScoreRepeatsTests: XCTestCase {
    /// Folded, the reading score is upstream's folded document; its bars stay in recording order
    /// (one per measure played, so tap, seek and follow keep their times) with the number printed
    /// and the pass; adjusting shows the score as played.
    func testFoldedRenditionAndItsBars() async throws {
        let (sheet, reference) = try await scoredReference("fixture_twice")
        let title = reference.input.title
        let key = SheetRendition.Key(notes: .all, foldRepeats: true, title: title, composer: "")
        let rendition = try sheet.rendition(key)
        XCTAssertEqual(rendition.document, try reference.document("expected.musicxml"), "upstream's folded document")
        XCTAssertTrue(rendition.document.contains("<repeat "))
        let bars = rendition.bars
        let plain = sheet.bars
        XCTAssertTrue(bars.isWellFormed)
        XCTAssertEqual(bars.bars.map(\.number), plain.bars.map(\.number), "every measure played, in order")
        XCTAssertEqual(bars.bars.map(\.start), plain.bars.map(\.start), "at the times played")
        XCTAssertNotEqual(bars.digest, plain.digest)
        // Bars 1-10 and 11-20 print as 1-10, first and second time.
        for m in 1...10 {
            XCTAssertEqual(bars.bar(numbered: m)?.printedNumber, m)
            XCTAssertEqual(bars.bar(numbered: m)?.pass, 1)
            XCTAssertEqual(bars.bar(numbered: m + 10)?.printedNumber, m)
            XCTAssertEqual(bars.bar(numbered: m + 10)?.pass, 2)
        }
        XCTAssertEqual(Set(bars.bars.map(\.printedNumber)).count, MusicXMLMeasures.numbers(in: rendition.document).count)
        // Numbers a fold can't give are not well formed.
        var odd = bars
        odd.bars[5].printed = 0
        XCTAssertFalse(odd.isWellFormed)
        odd = bars
        odd.bars[5].printed = odd.bars[5].number + 1
        XCTAssertFalse(odd.isWellFormed)
        odd = bars
        odd.bars[5].pass = 3
        XCTAssertFalse(odd.isWellFormed)
        // Stored and read back with its numbers.
        let stored = try StoredScoreBars(key: Data(repeating: 1, count: 32), bars: bars).encoded()
        XCTAssertEqual(StoredScoreBars.bars(from: stored, key: Data(repeating: 1, count: 32)), bars)
        // The roll numbers bars by the number printed: bar 18 is printed 8.
        XCTAssertTrue(RollBarLines.isNumbered(try XCTUnwrap(bars.bar(numbered: 18)), stride: 4))
        XCTAssertFalse(RollBarLines.isNumbered(try XCTUnwrap(bars.bar(numbered: 16)), stride: 4))

        // Simplified and folded: upstream's clean folded document.
        let clean = try sheet.rendition(.init(notes: .clean, foldRepeats: true, title: title, composer: ""))
        XCTAssertEqual(clean.document, try reference.document("expected_clean.musicxml"))
    }

    func testRepeatsAreFoldedByDefaultAndSwitchingThatOffIsKept() async throws {
        XCTAssertTrue(ScoreOptions().foldRepeats)
        // Off is a choice: it is saved, and read back.
        let off = ScoreOptions(foldRepeats: false)
        XCTAssertFalse(off.isDefault)
        XCTAssertEqual(String(decoding: try off.encoded(), as: UTF8.self), #"{"foldRepeats":false,"formatVersion":1,"notes":"all"}"#)
        XCTAssertEqual(ScoreOptions.decode(try off.encoded()), off)
        // Saved while folding was off by default: on was saved, anything else follows the default.
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":1,"notes":"clean","foldRepeats":true}"#.utf8)),
                       ScoreOptions(notes: .clean, foldRepeats: true))
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":1,"notes":"clean"}"#.utf8)),
                       ScoreOptions(notes: .clean, foldRepeats: true))
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":1,"notes":"clean","foldRepeats":"yes"}"#.utf8)),
                       ScoreOptions(notes: .clean))
        let events = Data("events".utf8)
        XCTAssertNotEqual(ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: off),
                          ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections()))

        let (sheet, reference) = try await scoredReference("fixture_twice")
        let folded = try reference.document("expected.musicxml")
        let model = SheetMusicModel(stored: nil, title: reference.input.title, score: { _, _ in sheet }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.document, folded)
        XCTAssertEqual(model.readingDocument, folded)
        XCTAssertTrue(model.foldsPassages)
        model.isAdjusting = true
        XCTAssertEqual(model.document, sheet.document, "adjusting shows the score as played")
        XCTAssertEqual(model.readingDocument, folded)
        model.isAdjusting = false
        model.setOptions(off)
        await model.waitForRendition()
        XCTAssertEqual(model.document, sheet.document)
        XCTAssertEqual(model.document, try reference.document("expected_unfolded.musicxml"))
        XCTAssertFalse(model.foldsPassages)
    }
}
