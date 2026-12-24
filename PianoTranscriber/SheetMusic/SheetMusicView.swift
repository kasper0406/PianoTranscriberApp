//
//  SheetMusicView.swift
//  PianoTranscriber
//

import os
import SwiftUI
import WebKit

/// Sheet music for a transcription: runs the scorer off the main thread, then shows the score
/// in a web view with the bundled renderer (OpenSheetMusicDisplay) and shares it as PDF or
/// MusicXML. "Adjust" opens the correction UI: a strip of sections, the score (tap a bar line or a
/// note) and an inspector for the selected section. Corrections are saved with the transcription
/// and every score, PDF and MusicXML is written from the notes plus the corrections. The options
/// menu picks which notes the score prints (saved with the transcription); the screen, the PDF and
/// the MusicXML file all show that choice, while adjusting shows every note.
struct SheetMusicView: View {
    let transcription: Transcription
    let title: String
    let composer: String

    @State private var model: SheetMusicModel
    @State private var renderError: String?
    @State private var attempt = 0
    @State private var confirmsDiscard = false
    @State private var tapChoice: ScoreTapChoice?
    /// Bumped when a section is picked in the strip, so the score scrolls to it.
    @State private var revealRequest = 0
    @State private var showsReadOnly = false
    /// The model's sheet revision the web view has drawn; editing waits for the latest.
    @State private var renderedRevision = -1
    /// The PDF being made to share, nil when none is; the share sheet opens when it is made.
    @State private var pdfRequest: PDFShareRequest?
    /// The PDF the share sheet offers, while it is open.
    @State private var sharedPDF: URL?
    @State private var pdfError: String?
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.dismiss) private var dismiss

    /// `noteOffsets` is what the transcription's note offsets mean (see
    /// `SheetMusicPipeline.noteOffsets(for:)`). `storedCorrections` is what the library
    /// holds for the transcription; `saveCorrections` is called with the corrections after each change
    /// that was scored successfully (if it throws, the change is undone). `score` scores the
    /// transcription with given corrections (the player's `SheetScoreSession`, shared with the
    /// roll); without it the shared engine is asked directly.
    /// `options` and `composer` are the transcription's; `saveOptions` stores the options after
    /// a change (if it throws, the change is not made). `render` writes a scored sheet for reading
    /// (the session's cache); without it the sheet is written here. `risk` and `onAcceptRisk` are
    /// the session's (see `SheetMusicModel`): the screen asks before scoring where it is risky.
    init(transcription: Transcription, noteOffsets: NoteOffsets, title: String, composer: String = "",
         storedCorrections: Data? = nil, options: ScoreOptions = ScoreOptions(),
         score: SheetMusicModel.Score? = nil, render: SheetMusicModel.Render? = nil,
         risk: @escaping (ScoreCorrections) -> ScoringRisk? = { _ in nil }, onAcceptRisk: @escaping () -> Void = {},
         saveCorrections: @escaping (ScoreCorrections) throws -> Void = { _ in },
         saveOptions: @escaping (ScoreOptions) throws -> Void = { _ in }) {
        self.transcription = transcription
        self.title = title
        self.composer = composer
        _model = State(initialValue: SheetMusicModel(stored: storedCorrections, options: options, title: title, composer: composer,
                                                     score: { corrections, progress in
            #if DEBUG
            try await DebugLaunchOptions.delaySheetMusicScoring()
            #endif
            if let score { return try await score(corrections, progress) }
            return try await SheetMusicEngine.shared.sheet(for: transcription, noteOffsets: noteOffsets, title: title,
                                                          corrections: corrections, progress: progress)
        }, render: render, risk: risk, onAcceptRisk: onAcceptRisk, save: saveCorrections, saveOptions: saveOptions))
    }

    private var isCompact: Bool { horizontalSizeClass == .compact }

    /// Changes are made one at a time: not while one is being scored, nor before its score is drawn.
    private var canEdit: Bool { model.canEdit && renderedRevision == model.sheetRevision }

    var body: some View {
        content
            .navigationTitle("Sheet Music")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .alert(model.readOnlyReason?.title ?? "", isPresented: $showsReadOnly, presenting: model.readOnlyReason) { reason in
                if reason.canRemove {
                    Button("Remove Corrections…", role: .destructive) { confirmsDiscard = true }
                    Button("Cancel", role: .cancel) {}
                } else {
                    Button("OK", role: .cancel) {}
                }
            } message: { reason in
                Text(reason.message)
            }
            .confirmationDialog("Remove all corrections to this piece?", isPresented: $confirmsDiscard, titleVisibility: .visible) {
                Button("Remove Corrections", role: .destructive) {
                    model.recover { await $0.discardCorrections() }
                }
            } message: {
                Text("The score goes back to what the app writes on its own. This can't be undone.")
            }
            .messageAlert("Can't Make the PDF", message: $pdfError)
            .background(ShareSheetPresenter(item: $sharedPDF, anchorTitle: Self.shareButtonTitle))
            // Leaving the screen cancels a PDF still being made, so no share sheet opens later.
            .task(id: pdfRequest?.id) { await makePDF() }
            // A change still being scored when the screen goes away is dropped, never saved: a
            // reopened screen starts from what is stored.
            .onDisappear { model.cancel() }
            .task(id: attempt) {
                await model.load()
                #if DEBUG
                DebugLaunchOptions.applySheetMusicAdjust(model)
                #endif
            }
            // A rename while the sheet is open writes the score with the new title and composer.
            .onChange(of: [title, composer]) { _, names in
                model.setNames(title: names[0], composer: names[1])
            }
            .onChange(of: model.document) { _, document in
                guard document != nil else { return }
                renderError = nil
            }
            .onChange(of: model.readingDocument) { _, document in
                guard let document else { return }
                #if DEBUG
                DebugLaunchOptions.writeSheetMusicOutput(document, transcription: transcription)
                if let sheet = model.sheet { DebugLaunchOptions.writeSheetMusicResult(sheet.result.scoreJSON) }
                Task { await DebugLaunchOptions.writeSheetMusicPDF(SheetMusicPDFExport(title: title, document: document)) }
                #endif
            }
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            if model.isAdjusting {
                Button {
                    model.undo()
                } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward")
                }
                .disabled(!model.canUndo || !canEdit)
                Button("Done") {
                    model.isAdjusting = false
                    tapChoice = nil
                }
                .fontWeight(.semibold)
            } else if case .ready = model.phase, let document = model.readingDocument {
                optionsMenu
                    .disabled(pdfRequest != nil)
                Button {
                    // Stored corrections the score leaves out (from a newer version, damaged, or
                    // set aside after they failed) stay as they are: editing would replace them.
                    if model.isReadOnly { showsReadOnly = true } else { model.isAdjusting = true }
                } label: {
                    Label("Adjust", systemImage: "slider.horizontal.3")
                }
                .disabled(pdfRequest != nil)
                if pdfRequest != nil {
                    // In place of the share button, so the PDF cannot be asked for twice.
                    ProgressView()
                        .accessibilityLabel("Preparing PDF")
                        .accessibilityIdentifier("sheet-music-preparing-pdf")
                } else {
                    // The document on screen may be from before a change that is still being scored.
                    shareMenu(document)
                        .disabled(!model.isUpToDate)
                }
            }
        }
    }

    /// Says what adjusting shows that reading does not; nil when it is the same score.
    private var adjustNote: String? {
        switch (model.options.notes != .all, model.foldsPassages) {
        case (true, true): "While adjusting, the score shows every note, with repeats written out."
        case (false, true): "While adjusting, repeats are written out."
        case (true, false): "While adjusting, the score shows every note."
        case (false, false): nil
        }
    }

    /// The piece's options: which notes the score prints, each with a line saying what it does.
    private var optionsMenu: some View {
        Menu {
            Section("Notes") {
                ForEach(ScoreOptions.Notes.allCases, id: \.self) { notes in
                    // A toggle draws the checkmark and keeps the explanation under the title.
                    Toggle(isOn: Binding(get: { model.options.notes == notes }, set: { isOn in
                        guard isOn else { return }
                        var options = model.options
                        options.notes = notes
                        model.setOptions(options)
                    })) {
                        Text(notes.title)
                        Text(notes.explanation)
                    }
                }
            }
            Section {
                Toggle(isOn: Binding(get: { model.options.foldRepeats }, set: { fold in
                    var options = model.options
                    options.foldRepeats = fold
                    model.setOptions(options)
                })) {
                    Text(ScoreOptions.foldRepeatsTitle)
                    Text(ScoreOptions.foldRepeatsExplanation)
                }
            }
        } label: {
            Label("Score Options", systemImage: "line.3.horizontal.decrease.circle")
        }
        .accessibilityIdentifier("sheet-music-options")
    }

    @ViewBuilder
    private var content: some View {
        switch model.phase {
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
        case .risky(let risk):
            warning(risk)
        case .failed(let message):
            failure(message)
        case .ready:
            if let renderError {
                failure(renderError)
            } else if let document = model.document {
                ready(document)
            }
        }
    }

    /// The score, with the section strip above it and the inspector beside it (iPad) or in a
    /// sheet (iPhone) while adjusting. The web view keeps its place in the hierarchy so switching
    /// modes never reloads it.
    private func ready(_ document: String) -> some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                if model.isAdjusting {
                    SectionStrip(model: model) { index in
                        model.selectedSection = index
                        revealRequest += 1
                    }
                    if let adjustNote {
                        Text(adjustNote)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                            .accessibilityIdentifier("sheet-music-adjust-all-notes")
                    }
                    Divider()
                }
                ScoreWebView(document: document, revision: model.sheetRevision, title: title, adjust: adjustState) { error in
                    renderError = error
                } onTap: { tap in
                    handle(tap)
                } onRendered: { revision in
                    renderedRevision = revision
                }
                .ignoresSafeArea(edges: model.isAdjusting && !isCompact ? [] : .bottom)
                .overlay(alignment: .top) { statusOverlay }
            }
            if model.isAdjusting && !isCompact {
                Divider()
                SectionInspector(model: model, canEdit: canEdit)
                    .frame(width: 340)
            }
        }
        .tapChoiceDialog(isCompact ? .constant(nil) : $tapChoice)
        .sheet(isPresented: Binding(get: { model.isAdjusting && isCompact }, set: { if !$0 { model.isAdjusting = false } })) {
            SectionInspector(model: model, canEdit: canEdit)
                .presentationDetents([.fraction(0.45), .large])
                .presentationBackgroundInteraction(.enabled(upThrough: .fraction(0.45)))
                .presentationContentInteraction(.scrolls)
                .presentationBackground(Color(.systemGroupedBackground))
                .interactiveDismissDisabled()
                .tapChoiceDialog($tapChoice)
        }
    }

    private var adjustState: ScoreWebView.AdjustState {
        guard model.isAdjusting, let section = model.selected else { return .off }
        return ScoreWebView.AdjustState(enabled: true, tint: model.measureIndices(of: section),
                                        revealRequest: revealRequest, measureCount: model.documentMeasureCount)
    }

    /// Re-scoring progress and messages, over the top of the score so it stays readable. Shown
    /// outside adjust mode too: Done does not wait for a change that is still being scored.
    @ViewBuilder
    private var statusOverlay: some View {
        VStack(spacing: 6) {
            if model.updating != nil || model.isWriting {
                HStack(spacing: 10) {
                    ProgressView(value: model.updating?.fraction ?? 0.9)
                        .frame(width: 80)
                    Text("Updating the score…")
                        .font(.footnote)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.regularMaterial, in: Capsule())
                .accessibilityElement(children: .combine)
            }
            if pdfRequest != nil {
                HStack(spacing: 10) {
                    ProgressView()
                    Text("Preparing PDF…")
                        .font(.footnote)
                    Button("Cancel") { pdfRequest = nil }
                        .font(.footnote.weight(.semibold))
                }
                .padding(.leading, 14)
                .padding(.trailing, 8)
                .padding(.vertical, 8)
                .background(.regularMaterial, in: Capsule())
                .accessibilityElement(children: .contain)
            }
            if let note = model.correctionsNote, !model.isAdjusting || model.isReadOnly {
                Text(note)
                    .font(.footnote)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(.regularMaterial, in: Capsule())
                    .accessibilityIdentifier("sheet-music-corrections-note")
            }
            if let notice = model.notice {
                Text(notice)
                    .font(.footnote.weight(.medium))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(.regularMaterial, in: Capsule())
                    .task(id: notice) {
                        AccessibilityNotification.Announcement(notice).post()
                        try? await Task.sleep(for: .seconds(5))
                        if model.notice == notice { model.notice = nil }
                    }
            }
        }
        .padding(.top, 8)
        .animation(.default, value: model.updating == nil && !model.isWriting)
        .animation(.default, value: pdfRequest == nil)
        .animation(.default, value: model.notice)
    }

    /// Turns a tap in the score into a selection and, where there is something to do there, a
    /// choice of actions.
    private func handle(_ tap: ScoreTap) {
        guard canEdit else { return }
        let measure = model.firstMeasureNumber + tap.measureIndex
        let bar = max(0, measure - 1)
        if let index = model.sectionIndex(containingBar: bar) { model.selectedSection = index }
        var actions: [ScoreTapChoice.Action] = []
        let title: String
        switch tap.kind {
        case .barLine:
            title = "Bar line before bar \(measure)"
            if bar > 0, model.barLineSeconds(bar) != nil {
                if !model.sections.contains(where: { $0.startBar == bar }) {
                    actions.append(.init(label: "Split section here") { model.split(atBar: bar) })
                }
                if let boundary = model.nearbyBoundary(toBar: bar) {   // none where a section starts
                    actions.append(.init(label: "Move section start here") {
                        model.moveStart(ofSection: boundary.index, toBar: bar)
                        model.selectedSection = boundary.index
                    })
                }
            }
        case .note(let offset, let length, let pitch, let grace):
            // A pickup (measure 0) belongs to bar 0 and the first section; it has no bar line of its own.
            title = measure == 0 ? "Note in the pickup" : "Note in bar \(measure)"
            if let note = model.noteOnset(measureIndex: tap.measureIndex, offset: offset, length: length, pitch: pitch, grace: grace),
               !note.startsBar {
                actions.append(.init(label: "Bar starts here") { model.barStarts(atSeconds: note.seconds) })
            }
        case .measure:
            return
        }
        if !actions.isEmpty { tapChoice = ScoreTapChoice(title: title, actions: actions) }
    }

    /// The share button's title, by which the share sheet's popover finds it to point at on iPad.
    static let shareButtonTitle = "Share"

    /// PDF for reading and printing (forScore, Files, Mail) first; MusicXML for notation editors.
    /// The PDF takes seconds to lay out for a long piece, so it is made before the share sheet
    /// opens, with the screen showing that it is busy. The MusicXML file is written at once, so
    /// it is shared straight away.
    private func shareMenu(_ document: String) -> some View {
        Menu {
            Button {
                pdfRequest = PDFShareRequest(export: SheetMusicPDFExport(title: title, document: document))
            } label: {
                Label("PDF", systemImage: "doc.richtext")
            }
            ShareLink(item: MusicXMLExport(title: title, document: document), preview: SharePreview(title)) {
                Label("MusicXML", systemImage: "music.note.list")
            }
        } label: {
            Label(Self.shareButtonTitle, systemImage: "square.and.arrow.up")
        }
    }

    /// Makes the requested PDF and opens the share sheet with it. Cancelled when the request is
    /// (Cancel) or the screen goes away.
    private func makePDF() async {
        guard let request = pdfRequest else { return }
        AccessibilityNotification.Announcement("Preparing PDF").post()
        do {
            #if DEBUG
            try await DebugLaunchOptions.delaySheetMusicPDF()
            #endif
            let url = try await request.export.writeTemporaryFile()
            try Task.checkCancellation()
            sharedPDF = url
        } catch is CancellationError {
            return
        } catch {
            guard !Task.isCancelled else { return }
            pdfError = error.localizedDescription
        }
        if pdfRequest?.id == request.id { pdfRequest = nil }
    }

    /// Asked before scoring on a device that may not have the memory for it.
    private func warning(_ risk: ScoringRisk) -> some View {
        ContentUnavailableView {
            Label("This May Close the App", systemImage: "exclamationmark.triangle")
        } description: {
            Text(risk.sheetMessage)
        } actions: {
            Button("Continue") {
                model.acceptRisk()
                attempt += 1
            }
            .buttonStyle(.borderedProminent)
            .accessibilityIdentifier("sheet-music-risk-continue")
            Button("Go Back") { dismiss() }
        }
    }

    private func failure(_ message: String) -> some View {
        ContentUnavailableView {
            Label("Can't Write Sheet Music", systemImage: "exclamationmark.triangle")
        } description: {
            Text(message)
            // What went wrong with a button below (the ready score shows notices over it).
            if let notice = model.notice { Text(notice) }
        } actions: {
            Button("Try Again") {
                renderError = nil
                attempt += 1
            }
            // Corrections that can't be scored (by this version) must not lock the piece out:
            // show it without them (they stay saved), or remove them, deliberately.
            if renderError == nil, !model.isReadOnly, model.corrections.changesScore {
                Button("Show Without Corrections") {
                    model.recover { await $0.showWithoutCorrections() }
                }
                Button("Remove Corrections", role: .destructive) {
                    confirmsDiscard = true
                }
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
}

/// A PDF the sheet music screen is making, to share once it is made.
struct PDFShareRequest: Identifiable {
    let id = UUID()
    let export: SheetMusicPDFExport
}

/// Opens the system share sheet with the file `item` when it is set, and sets it back to nil when
/// the sheet closes. On iPad the sheet is a popover pointing at the toolbar button titled
/// `anchorTitle`. Nothing opens unless this view is on screen, so a file
/// made for a screen that has since gone away is never offered.
struct ShareSheetPresenter: UIViewControllerRepresentable {
    @Binding var item: URL?
    let anchorTitle: String

    func makeUIViewController(context: Context) -> Controller { Controller() }

    func updateUIViewController(_ controller: Controller, context: Context) {
        let item = $item
        controller.onClose = { item.wrappedValue = nil }
        controller.show(self.item, anchorTitle: anchorTitle)
    }

    final class Controller: UIViewController {
        private static let logger = Logger(
            subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

        var onClose: () -> Void = {}
        /// The file being shown, or about to be.
        private var shown: URL?

        override func loadView() {
            view = UIView()
            view.isUserInteractionEnabled = false
        }

        func show(_ url: URL?, anchorTitle: String) {
            guard let url, url != shown else { return }
            shown = url
            // A turn later, so the toolbar has its share button back to point at.
            Task { @MainActor in self.present(url, anchorTitle: anchorTitle) }
        }

        private func present(_ url: URL, anchorTitle: String) {
            guard shown == url else { return }
            guard view.window != nil else {
                close(url)
                return
            }
            let sheet = UIActivityViewController(activityItems: [url], applicationActivities: nil)
            sheet.completionWithItemsHandler = { [weak self] _, _, _, _ in self?.close(url) }
            if let popover = sheet.popoverPresentationController {
                if let button = barButtonItem(titled: anchorTitle) {
                    popover.sourceItem = button
                } else {
                    // No button to point at: point at the top trailing corner, under the toolbar.
                    Self.logger.error("Share button not found; the share popover points at the corner")
                    popover.sourceView = view
                    popover.sourceRect = CGRect(x: view.bounds.maxX - 40, y: view.safeAreaInsets.top, width: 1, height: 1)
                }
            }
            present(sheet, animated: true)
        }

        private func close(_ url: URL) {
            guard shown == url else { return }
            shown = nil
            onClose()
        }

        /// The toolbar button titled `title` on this screen.
        private func barButtonItem(titled title: String) -> UIBarButtonItem? {
            var controller: UIViewController? = self
            while let current = controller {
                let navigationItem = current.navigationItem
                let items = (navigationItem.rightBarButtonItems ?? []) + (navigationItem.leftBarButtonItems ?? [])
                    + navigationItem.trailingItemGroups.flatMap(\.barButtonItems)
                    + navigationItem.leadingItemGroups.flatMap(\.barButtonItems)
                    + navigationItem.centerItemGroups.flatMap(\.barButtonItems)
                if let item = items.first(where: { $0.title == title }) { return item }
                controller = current.parent
            }
            return nil
        }
    }
}

/// What the score page reports for a tap in adjust mode.
struct ScoreTap: Equatable {
    enum Kind: Equatable {
        /// The bar line where the measure at `measureIndex` starts.
        case barLine
        /// A note drawn `offset` quarter notes into its measure, which is `length` quarter notes
        /// long on the page; `pitch` is MIDI, `grace` whether it is drawn as a grace note.
        case note(offset: Double, length: Double, pitch: Int?, grace: Bool = false)
        /// Somewhere in a measure, away from bar lines and notes.
        case measure
    }

    var kind: Kind
    /// Index of the measure in the document (0 is the first measure, a pickup if there is one).
    var measureIndex: Int
    /// The drawing the tap was on (see `ScoreWebView.Coordinator`), nil if the page sent none.
    var revision: Int?

    /// Longest score position accepted, in quarter notes (about 28 hours at 120 bpm).
    static let maxQuarter = 200_000.0

    /// Reads a message from the page, or nil if it is malformed or out of range: the measure must
    /// be one of the `measureCount` measures in the document and the pitch a MIDI note number.
    init?(message: Any, measureCount: Int) {
        guard let body = message as? [String: Any], let kind = body["kind"] as? String,
              let indexValue = (body["measureIndex"] as? NSNumber)?.doubleValue,
              indexValue.isFinite, indexValue >= 0, indexValue < Double(measureCount),
              indexValue == indexValue.rounded() else { return nil }
        measureIndex = Int(indexValue)
        if let value = body["revision"], !(value is NSNull) {
            guard let number = (value as? NSNumber)?.doubleValue, number.isFinite, number == number.rounded(),
                  abs(number) < 9_007_199_254_740_992 else { return nil }
            revision = Int(number)
        }
        switch kind {
        case "barLine": self.kind = .barLine
        case "measure": self.kind = .measure
        case "note":
            func position(_ key: String) -> Double? {
                guard let value = (body[key] as? NSNumber)?.doubleValue, value.isFinite, value >= 0, value <= Self.maxQuarter else { return nil }
                return value
            }
            guard let quarter = position("quarter"), let start = position("measureStart"), let length = position("measureLength"),
                  quarter >= start - 1e-9, length > 0 else { return nil }
            let offset = quarter - start
            var pitch: Int?
            if let value = body["pitch"], !(value is NSNull) {
                guard let number = (value as? NSNumber)?.doubleValue, number.isFinite,
                      number == number.rounded(), (0...127).contains(number) else { return nil }
                pitch = Int(number)
            }
            if let value = body["grace"], !(value is NSNull) {
                guard let flag = value as? Bool else { return nil }
                self.kind = .note(offset: offset, length: length, pitch: pitch, grace: flag)
            } else {
                self.kind = .note(offset: offset, length: length, pitch: pitch)
            }
        default: return nil
        }
    }
}

struct ScoreTapChoice: Identifiable {
    struct Action: Identifiable {
        let id = UUID()
        let label: String
        let perform: () -> Void
    }

    let id = UUID()
    let title: String
    let actions: [Action]
}

private extension View {
    func tapChoiceDialog(_ choice: Binding<ScoreTapChoice?>) -> some View {
        confirmationDialog(choice.wrappedValue?.title ?? "", isPresented: Binding(
            get: { choice.wrappedValue != nil }, set: { if !$0 { choice.wrappedValue = nil } }),
                           titleVisibility: .visible, presenting: choice.wrappedValue) { value in
            ForEach(value.actions) { action in
                Button(action.label) { action.perform() }
            }
        }
    }
}

/// A web view showing one MusicXML document with the bundled OpenSheetMusicDisplay.
/// Loads only `Resources/SheetMusic/score.html` and its script from the app bundle: a content
/// rule list blocks every http(s) request, navigation away from the bundle is refused, and the
/// page's Content-Security-Policy forbids network access.
struct ScoreWebView: UIViewRepresentable {
    /// Adjust mode on the page: taps are reported and the selected section's measures tinted.
    struct AdjustState: Equatable {
        var enabled: Bool
        /// Document measure indices to tint.
        var tint: ClosedRange<Int>?
        /// A change asks the page to scroll the tint into view.
        var revealRequest: Int
        /// Measures in the document on screen; taps outside them are ignored.
        var measureCount = 0

        static let off = AdjustState(enabled: false, tint: nil, revealRequest: 0)
    }

    let document: String
    /// Identifies the document for `onRendered` (the model's sheet revision).
    var revision = 0
    let title: String
    var adjust: AdjustState = .off
    let onError: (String) -> Void
    var onTap: (ScoreTap) -> Void = { _ in }
    /// Called with `revision` once its document is drawn.
    var onRendered: (Int) -> Void = { _ in }

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// What `onRendered` reports when nothing is drawn (the web content process ended).
    static let nothingDrawn = -1

    /// Shown when the web content process died again after the automatic reload, or never loaded
    /// the page. The share menu stays available.
    static let viewerStopped = "The score viewer stopped unexpectedly. Try again, or share the score as PDF or MusicXML."

    /// Content rules that block every network request from the page.
    static let blockNetworkRules = """
        [{"trigger": {"url-filter": "^https?://"}, "action": {"type": "block"}},
         {"trigger": {"url-filter": "^wss?://"}, "action": {"type": "block"}},
         {"trigger": {"url-filter": "^ftp://"}, "action": {"type": "block"}}]
        """

    /// Compiled once and shared by the on-screen and the PDF web views.
    @MainActor private static var compiledRules: Task<WKContentRuleList?, Error>?

    @MainActor
    static func blockNetwork(in controller: WKUserContentController) async throws {
        let task = compiledRules ?? Task {
            try await WKContentRuleListStore.default().compileContentRuleList(
                forIdentifier: "PianoTranscriberSheetMusicNoNetwork", encodedContentRuleList: blockNetworkRules)
        }
        compiledRules = task
        do {
            if let rules = try await task.value { controller.add(rules) }
        } catch {
            compiledRules = nil
            throw error
        }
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
        configuration.userContentController.add(TapMessageProxy(context.coordinator), contentWorld: .page, name: "scoreTap")
        context.coordinator.onTap = onTap
        context.coordinator.onRendered = onRendered
        context.coordinator.revision = revision
        context.coordinator.adjust = adjust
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
        context.coordinator.onTap = onTap
        context.coordinator.onRendered = onRendered
        let newRevision = context.coordinator.revision != revision
        context.coordinator.revision = revision
        if context.coordinator.document != document {
            context.coordinator.adjust = adjust
            context.coordinator.load(document, into: webView)
            return
        }
        if newRevision {
            // The same document again: already drawn (or being drawn, which reports it).
            context.coordinator.reportRendered()
        }
        if context.coordinator.adjust != adjust {
            let reveal = context.coordinator.adjust.revealRequest != adjust.revealRequest
            context.coordinator.adjust = adjust
            context.coordinator.applyAdjust(in: webView, reveal: reveal)
        }
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "scoreTap", contentWorld: .page)
    }

    /// Forwards the page's tap messages without the content controller keeping the coordinator alive.
    private final class TapMessageProxy: NSObject, WKScriptMessageHandler {
        weak var coordinator: Coordinator?

        init(_ coordinator: Coordinator) { self.coordinator = coordinator }

        func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
            MainActor.assumeIsolated {
                // Only the bundled page's main frame reports taps.
                guard message.frameInfo.isMainFrame, ScoreWebView.isBundledPage(message.frameInfo.request.url),
                      let coordinator, coordinator.adjust.enabled,
                      let tap = ScoreTap(message: message.body, measureCount: coordinator.adjust.measureCount),
                      coordinator.accepts(tap)
                else { return }
                coordinator.onTap(tap)
            }
        }
    }

    /// Whether `url` is the bundled score page (the only page whose taps are read).
    static func isBundledPage(_ url: URL?) -> Bool {
        guard let url, url.isFileURL, let page = pageURL else { return false }
        return url.standardizedFileURL.path(percentEncoded: false) == page.standardizedFileURL.path(percentEncoded: false)
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate {
        var onError: (String) -> Void
        var onTap: (ScoreTap) -> Void = { _ in }
        var onRendered: (Int) -> Void = { _ in }
        var adjust: AdjustState = .off
        /// The caller's revision of `document`.
        var revision = 0
        private(set) var document: String?
        /// Counts documents given to the page; the page tags taps with the one it has drawn.
        private var pageRevision = 0
        /// The page revision drawn on screen now, nil while a document is being drawn.
        private var drawnPageRevision: Int?
        private var pageLoaded = false
        /// True once the current document is drawn, so adjust state can be applied to it.
        private var rendered = false
        /// One automatic reload per document after the web content process dies, so a score that
        /// exhausts the process cannot reload forever.
        private var recoveredDocument: String?
        /// Counts web content process terminations, so a render that failed because its process
        /// died is not reported as a drawing error.
        private var processGeneration = 0

        init(onError: @escaping (String) -> Void) {
            self.onError = onError
        }

        /// Fails the page load if WebKit never reports on it: when a replacement web content process
        /// cannot launch, WebKit calls no navigation delegate method and the view stays blank.
        private var loadWatchdog: Task<Void, Never>?
        static let loadTimeout: Duration = .seconds(10)
        /// A drawing that has not finished by then (the page stopped responding) fails like one that
        /// could not be drawn, which offers Try Again.
        var renderTimeout: Duration = .seconds(60)

        /// Taps are taken only from the drawing of the current document, never from the outgoing one.
        func accepts(_ tap: ScoreTap) -> Bool {
            rendered && tap.revision != nil && tap.revision == drawnPageRevision
        }

        /// Reports the current revision as drawn, if its document is.
        func reportRendered() {
            guard rendered else { return }
            let revision = revision
            Task { @MainActor in self.onRendered(revision) }
        }

        func load(_ document: String, into webView: WKWebView, after delay: Duration = .zero) {
            self.document = document
            pageRevision += 1
            drawnPageRevision = nil
            rendered = false
            if pageLoaded {
                Task { await render(in: webView) }
                return
            }
            Task {
                if delay > .zero { try? await Task.sleep(for: delay) }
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
                loadWatchdog?.cancel()
                loadWatchdog = Task { [weak self] in
                    try? await Task.sleep(for: Self.loadTimeout)
                    guard !Task.isCancelled, let self, !self.pageLoaded else { return }
                    ScoreWebView.logger.error("The score page did not load")
                    self.onError(ScoreWebView.viewerStopped)
                }
            }
        }

        private func pageLoadEnded() {
            loadWatchdog?.cancel()
            loadWatchdog = nil
        }

        private func render(in webView: WKWebView) async {
            guard let document else { return }
            let process = processGeneration
            let page = pageRevision
            let start = ContinuousClock.now
            let timeout = renderTimeout
            Task { [weak self] in
                try? await Task.sleep(for: timeout)
                guard let self, page == self.pageRevision, process == self.processGeneration, !self.rendered else { return }
                ScoreWebView.logger.error("The score was not drawn within \(String(describing: timeout), privacy: .public)")
                self.onError("The score could not be drawn.")
            }
            do {
                let result = try await webView.callAsyncJavaScript(
                    "return await renderScore(xml, revision);", arguments: ["xml": document, "revision": page], contentWorld: .page)
                let elapsed = ContinuousClock.now - start
                ScoreWebView.logger.notice(
                    "Rendered score: svg=\(String(describing: result ?? "nil"), privacy: .public) bytes=\(document.utf8.count, privacy: .public) seconds=\(elapsed.components.seconds, privacy: .public)")
                if document == self.document, page == pageRevision {
                    rendered = true
                    drawnPageRevision = page
                    applyAdjust(in: webView, reveal: false)
                    onRendered(revision)
                }
            } catch {
                ScoreWebView.logger.error("Rendering failed: \(error.localizedDescription, privacy: .public)")
                // When the web content process dies mid-render WebKit fails the call (often as
                // "a result of an unsupported type"); the termination handler reloads instead.
                // Give WebKit a moment to report the termination if it hasn't yet.
                try? await Task.sleep(for: .milliseconds(500))
                // Not when another document (other options, or adjusting) was asked for meanwhile.
                guard process == processGeneration, page == pageRevision, !Self.isProcessTermination(error) else { return }
                onError("The score could not be drawn.")
            }
        }

        /// Tells the page whether taps are reported and which measures to tint.
        func applyAdjust(in webView: WKWebView, reveal: Bool) {
            guard rendered else { return }
            let tint = adjust.tint
            Task {
                _ = try? await webView.callAsyncJavaScript(
                    "return setAdjust(enabled, first, last, reveal);",
                    arguments: ["enabled": adjust.enabled, "first": tint?.lowerBound ?? -1, "last": tint?.upperBound ?? -1,
                                "reveal": reveal],
                    contentWorld: .page)
            }
        }

        private static func isProcessTermination(_ error: Error) -> Bool {
            guard let error = error as? WKError else { return false }
            return error.code == .webContentProcessTerminated || error.code == .webViewInvalidated
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            pageLoaded = true
            pageLoadEnded()
            Task { await render(in: webView) }
        }

        func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
            guard let url = navigationAction.request.url else { return .cancel }
            return url.isFileURL || url.scheme == "about" ? .allow : .cancel
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            pageLoadEnded()
            onError(error.localizedDescription)
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            pageLoadEnded()
            onError(error.localizedDescription)
        }

        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
            pageLoaded = false
            rendered = false
            drawnPageRevision = nil
            pageLoadEnded()
            processGeneration += 1
            // Editing waits until the replacement viewer has drawn the score again.
            onRendered(ScoreWebView.nothingDrawn)
            ScoreWebView.logger.error("Web content process ended while showing the score")
            guard let document else { return }
            guard recoveredDocument != document else {
                ScoreWebView.logger.error("Web content process ended again; not reloading")
                onError(ScoreWebView.viewerStopped)
                return
            }
            recoveredDocument = document
            // A process launched the instant another one died has been seen to die too (in the
            // simulator), so wait a moment before reloading.
            load(document, into: webView, after: .seconds(1))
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

    @MainActor private static var didApplyAdjust = false

    /// `-PTSheetMusicPDFDelay <seconds>` waits that long before making a PDF to share, to look
    /// at (and cancel) the screen while it is being made; `-PTSheetMusicPDFFail YES` then fails.
    static func delaySheetMusicPDF() async throws {
        let seconds = UserDefaults.standard.double(forKey: "PTSheetMusicPDFDelay")
        if seconds > 0 { try await Task.sleep(for: .seconds(seconds)) }
        if UserDefaults.standard.bool(forKey: "PTSheetMusicPDFFail") { throw ScorePDFError.loadFailed("test failure") }
    }

    /// `-PTSheetMusicScoreDelay <seconds>` waits that long before each scoring, to try changes
    /// made while one is still being scored.
    static func delaySheetMusicScoring() async throws {
        let seconds = UserDefaults.standard.double(forKey: "PTSheetMusicScoreDelay")
        if seconds > 0 { try await Task.sleep(for: .seconds(seconds)) }
    }

    /// Once per launch, after the first scoring: `-PTScoreNotes all|clean|easy` and
    /// `-PTFoldRepeats YES|NO` set (and save) the piece's options, `-PTAdjust YES` opens adjust mode and `-PTAdjustSection <n>`
    /// selects section n (0-based).
    @MainActor
    static func applySheetMusicAdjust(_ model: SheetMusicModel) {
        guard !didApplyAdjust, case .ready = model.phase else { return }
        didApplyAdjust = true
        var options = model.options
        if let raw = UserDefaults.standard.string(forKey: "PTScoreNotes"), let notes = ScoreOptions.Notes(rawValue: raw) {
            options.notes = notes
        }
        if UserDefaults.standard.object(forKey: "PTFoldRepeats") != nil {
            options.foldRepeats = UserDefaults.standard.bool(forKey: "PTFoldRepeats")
        }
        model.setOptions(options)
        if UserDefaults.standard.bool(forKey: "PTAdjust"), !model.isReadOnly { model.isAdjusting = true }
        if UserDefaults.standard.object(forKey: "PTAdjustSection") != nil {
            model.selectedSection = UserDefaults.standard.integer(forKey: "PTAdjustSection")
        }
    }

    /// `-PTSheetMusicOutput <path>` writes every scored MusicXML document to that path, and the
    /// scorer's input to `<path>.events.json` (seconds, MIDI keys and velocities) to compare with
    /// upstream's Python pipeline.
    static func writeSheetMusicOutput(_ document: String, transcription: Transcription) {
        guard let path = UserDefaults.standard.string(forKey: "PTSheetMusicOutput") else { return }
        try? Data(document.utf8).write(to: URL(filePath: path), options: .atomic)
        let events: [String: Any] = [
            "notes": transcription.notes.map {
                ["onset_sec": $0.onset, "offset_sec": $0.offset, "midi_note": $0.key, "midi_velocity": $0.velocity] as [String: Any]
            },
            "pedals": transcription.pedals.map { ["onset_sec": $0.onset, "offset_sec": $0.offset] },
            "input_mode": SheetMusicPipeline.noteOffsets(for: transcription.noteEnd) == .keyRelease
                ? "finger_release" : "sustain_extended",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: events, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: URL(filePath: path + ".events.json"), options: .atomic)
        }
    }

    /// `-PTSheetMusicResultOutput <path>` writes the engine's score JSON (`mts_result_score_json`)
    /// of the sheet shown, to compare with upstream's.
    static func writeSheetMusicResult(_ json: Data) {
        guard let path = UserDefaults.standard.string(forKey: "PTSheetMusicResultOutput") else { return }
        try? json.write(to: URL(filePath: path), options: .atomic)
    }

    /// `-PTSheetMusicPDFOutput <folder>` writes the exported PDF (as the share sheet gets it) into
    /// that folder, plus `<name>.pdf.txt` with its page count and size.
    static func writeSheetMusicPDF(_ export: SheetMusicPDFExport) async {
        guard let folder = UserDefaults.standard.string(forKey: "PTSheetMusicPDFOutput") else { return }
        do {
            let pdf = try await export.pdf()
            let url = URL(filePath: folder).appending(path: export.fileName)
            try pdf.data.write(to: url, options: .atomic)
            try Data("pages=\(pdf.pageCount) bytes=\(pdf.data.count)\n".utf8)
                .write(to: url.appendingPathExtension("txt"), options: .atomic)
        } catch {
            print("[SheetMusic] PDF export failed: \(error)")
        }
    }
}
#endif
