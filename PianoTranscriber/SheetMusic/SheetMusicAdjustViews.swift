//
//  SheetMusicAdjustViews.swift
//  PianoTranscriber
//
//  The section strip and the section inspector of the sheet music correction UI.
//

import SwiftUI

/// The whole piece as proportional segments, one per section, labelled with bars, time signature
/// and key. Scrolls sideways when the sections don't fit.
struct SectionStrip: View {
    let model: SheetMusicModel
    let select: (Int) -> Void

    @State private var width: CGFloat = 0
    @ScaledMetric(relativeTo: .caption) private var minimumSegmentWidth: CGFloat = 132

    var body: some View {
        let sections = model.sections
        let totalBars = max(1, (sections.last?.endBar ?? 1) - (sections.first?.startBar ?? 0))
        let spacing: CGFloat = 4
        let available = max(0, width - 24 - spacing * CGFloat(max(0, sections.count - 1)))
        // Every segment gets the minimum; what is left is shared by bar count. When even the
        // minimums don't fit, the strip scrolls.
        let spare = max(0, available - minimumSegmentWidth * CGFloat(sections.count))
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: spacing) {
                    ForEach(sections) { section in
                        let share = CGFloat(section.endBar - section.startBar) / CGFloat(totalBars)
                        SectionSegment(section: section, isSelected: section.index == model.selected?.index,
                                       isUnsure: model.isUnsure(section), count: sections.count) {
                            select(section.index)
                        }
                        .frame(width: minimumSegmentWidth + spare * share)
                        .id(section.index)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
            }
            .onChange(of: model.selected?.index) { _, index in
                guard let index else { return }
                withAnimation { proxy.scrollTo(index, anchor: .center) }
            }
        }
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .background(.bar)
    }
}

private struct SectionSegment: View {
    let section: ScoreSection
    let isSelected: Bool
    let isUnsure: Bool
    let count: Int
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(section.barsLabel)
                        .font(.caption.weight(.semibold))
                    Text("\(section.timeSignature.description) · \(section.key.name)")
                        .font(.caption)
                }
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                Spacer(minLength: 0)
                if section.hasCorrections {
                    Image(systemName: "pin.fill")
                        .font(.caption2)
                }
                if isUnsure {
                    Image(systemName: "questionmark.circle")
                        .font(.caption)
                }
            }
            .foregroundStyle(isSelected ? Color.white : Color.primary)
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(isSelected ? Color.accentColor : Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 8))
            .contentShape(RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
        .accessibilityHint("Shows this section in the inspector")
    }

    private var accessibilityLabel: String {
        var parts = ["Section \(section.index + 1) of \(count)",
                     section.firstMeasure == section.lastMeasure ? "bar \(section.firstMeasure)"
                         : "bars \(section.firstMeasure) to \(section.lastMeasure)",
                     section.timeSignature.description, section.key.name]
        if section.hasCorrections { parts.append("has your changes") }
        if isUnsure { parts.append("time signature unsure") }
        return parts.joined(separator: ", ")
    }
}

/// The settings of the selected section. Each shows the score's value marked "Auto" until the
/// user picks one, which pins it.
struct SectionInspector: View {
    let model: SheetMusicModel
    /// False while a change is being scored or drawn: changes are made one at a time.
    var canEdit = true

    /// The bar (0-based) "Split at bar" would split at, per section anchor.
    @State private var splitBar: Int?
    /// Asking before "Reset all to auto" removes every change.
    @State private var confirmsResetAll = false

    var body: some View {
        if let section = model.selected {
            Form {
                Section {
                    timeSignatureRow(section)
                    keyRow(section)
                    beatRow(section)
                    clefRow(section, staff: 1)
                    clefRow(section, staff: 2)
                } header: {
                    header(section)
                }
                .disabled(!canEdit)
                barsSection(section)
                    .disabled(!canEdit)
                Section {
                    Button("Merge with previous") {
                        model.mergeWithPrevious(section: section.index)
                    }
                    .disabled(section.index == 0)
                    Button("Reset to auto") {
                        model.reset(section: section.index)
                    }
                    .disabled(!section.hasCorrections)
                } footer: {
                    Text("Tap a bar line in the score to split a section there, or a note to start a bar on it. \"Reset to auto\" also removes the bar starts you set in this section.")
                }
                .disabled(!canEdit)
                Section {
                    Button("Reset all to auto", role: .destructive) {
                        confirmsResetAll = true
                    }
                    .disabled(!model.hasCorrections)
                    .accessibilityIdentifier("sheet-music-reset-all")
                    .accessibilityHint("Removes every change you made in every section")
                    .confirmationDialog("Reset all sections to auto?", isPresented: $confirmsResetAll, titleVisibility: .visible) {
                        Button("Reset all to auto", role: .destructive) { model.resetAll() }
                        Button("Cancel", role: .cancel) {}
                    } message: {
                        Text("The score goes back to how it was first made. You can undo this.")
                    }
                } header: {
                    Text("Whole piece")
                } footer: {
                    Text("Removes the splits, pins and bar starts in every section.")
                }
                .disabled(!canEdit)
            }
            .formStyle(.grouped)
            .onChange(of: section.startSec) { splitBar = nil }
        } else {
            ContentUnavailableView("No sections", systemImage: "rectangle.split.3x1")
        }
    }

    private func header(_ section: ScoreSection) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Section \(section.index + 1) of \(model.sections.count) · \(section.barsLabel)")
                .font(.headline)
                .foregroundStyle(.primary)
                .textCase(nil)
            if section.barStarts > 0 {
                Label(section.barStarts == 1 ? "You set where 1 bar starts here." : "You set where \(section.barStarts) bars start here.",
                      systemImage: "pin.fill")
                    .font(.footnote)
                    .textCase(nil)
            }
            if model.isUnsure(section), let p = model.timeSignatureConfidence(for: section) {
                Label("The beat tracker gives \(section.timeSignature.description) only \(Int((p * 100).rounded()))% here.",
                      systemImage: "questionmark.circle")
                    .font(.footnote)
                    .textCase(nil)
            }
        }
        .padding(.bottom, 4)
    }

    private func update(_ section: ScoreSection, _ change: @escaping (inout ScoreCorrections.Pins) -> Void) {
        model.updatePins(section: section.index, change)
    }

    /// Splitting and moving a section start without pointing at the score (VoiceOver, keyboard).
    @ViewBuilder
    private func barsSection(_ section: ScoreSection) -> some View {
        let startRange = model.startBarRange(of: section)
        let splitRange = model.splitBarRange(of: section)
        if startRange != nil || splitRange != nil {
            Section("Bars") {
                if let startRange {
                    Stepper(value: Binding(get: { section.startBar }, set: { bar in
                        model.moveStart(ofSection: section.index, toBar: min(max(bar, startRange.lowerBound), startRange.upperBound))
                    }), in: startRange) {
                        Text("Starts at bar \(section.startBar + 1)")
                    }
                    .accessibilityValue("Bar \(section.startBar + 1)")
                }
                if let splitRange {
                    let bar = min(max(splitBar ?? splitRange.lowerBound, splitRange.lowerBound), splitRange.upperBound)
                    Stepper(value: Binding(get: { bar }, set: { splitBar = $0 }), in: splitRange) {
                        Text("Split at bar \(bar + 1)")
                    }
                    .accessibilityValue("Bar \(bar + 1)")
                    Button("Split section at bar \(bar + 1)") {
                        model.split(atBar: bar)
                        splitBar = nil
                    }
                }
            }
        }
    }

    private func timeSignatureRow(_ section: ScoreSection) -> some View {
        let pinned = section.pins.timeSignature
        return Picker(selection: Binding(get: { pinned }, set: { value in update(section) { $0.timeSignature = value } })) {
            Text(pinned == nil ? "Auto (\(section.timeSignature.description))" : "Auto").tag(String?.none)
            ForEach(model.timeSignatureChoices(for: section), id: \.label) { choice in
                Text(choice.label).tag(Optional(choice.label))
            }
        } label: {
            RowLabel(title: "Time signature", isPinned: pinned != nil)
        }
        .pickerStyle(.menu)
        .accessibilityValue(valueDescription(pinned ?? section.timeSignature.description, pinned: pinned != nil))
    }

    private func keyRow(_ section: ScoreSection) -> some View {
        let pinned = section.pins.key
        return Picker(selection: Binding(get: { pinned }, set: { value in update(section) { $0.key = value } })) {
            Text(pinned == nil ? "Auto (\(section.key.name))" : "Auto").tag(ScoreKey?.none)
            ForEach(model.keyChoices(for: section), id: \.self) { key in
                Text(key.name).tag(Optional(key))
            }
        } label: {
            RowLabel(title: "Key", isPinned: pinned != nil)
        }
        .pickerStyle(.menu)
        .accessibilityValue(valueDescription((pinned ?? section.key).name, pinned: pinned != nil))
    }

    private func beatRow(_ section: ScoreSection) -> some View {
        let pinned = section.pins.beatScale
        return VStack(alignment: .leading, spacing: 8) {
            RowLabel(title: "Beat", isPinned: pinned != nil)
            Picker("Beat", selection: Binding(get: { pinned }, set: { value in update(section) { $0.beatScale = value } })) {
                Text("Auto").tag(Double?.none)
                Text("÷2").tag(Optional(0.5)).accessibilityLabel("Half as many beats")
                Text("×2").tag(Optional(2.0)).accessibilityLabel("Twice as many beats")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Beat")
        }
    }

    private func clefRow(_ section: ScoreSection, staff: Int) -> some View {
        let pinned = section.pins.clef(staff: staff)
        let title = staff == 1 ? "Right-hand clef" : "Left-hand clef"
        return Picker(selection: Binding(get: { pinned }, set: { value in update(section) { $0.setClef(value, staff: staff) } })) {
            Text(pinned == nil ? "Auto (\(section.clef(staff: staff).name))" : "Auto").tag(ScoreCorrections.Clef?.none)
            ForEach(ScoreCorrections.Clef.allCases, id: \.self) { clef in
                Text(clef.name).tag(Optional(clef))
            }
        } label: {
            RowLabel(title: title, isPinned: pinned != nil)
        }
        .pickerStyle(.menu)
        .accessibilityValue(valueDescription((pinned ?? section.clef(staff: staff)).name, pinned: pinned != nil))
    }

    private func valueDescription(_ value: String, pinned: Bool) -> String {
        pinned ? "\(value), pinned" : "\(value), automatic"
    }
}

/// A setting's name with "Auto" or a pin under it.
private struct RowLabel: View {
    let title: String
    let isPinned: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
            if isPinned {
                Label("Pinned", systemImage: "pin.fill")
                    .font(.caption)
                    .foregroundStyle(.tint)
            } else {
                Text("Auto")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}
