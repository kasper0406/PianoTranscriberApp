//
//  TranscriptionRow.swift
//  PianoTranscriber
//

import SwiftUI

/// A library row: thumbnail, title and details, with swipe-to-delete and a context menu.
struct TranscriptionRow: View {
    let record: TranscriptionRecord
    let onRename: () -> Void
    /// Called after the user confirmed the deletion.
    let onDelete: () -> Void

    @State private var isConfirmingDelete = false
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        NavigationLink(value: record) {
            let layout = dynamicTypeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
                : AnyLayout(HStackLayout(spacing: 12))
            layout {
                NotesThumbnail(id: record.id, eventsData: record.eventsData)
                    .frame(width: 72, height: 48)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(record.title)
                        .font(.headline)
                        .lineLimit(2)
                    details
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 2)
            .accessibilityElement(children: .combine)
        }
        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            Button {
                isConfirmingDelete = true
            } label: {
                Label("Delete", systemImage: "trash")
            }
            .tint(.red)
        }
        .contextMenu {
            Button(action: onRename) {
                Label("Rename", systemImage: "pencil")
            }
            ShareLink(item: MidiExport(record: record), preview: SharePreview(record.title)) {
                Label("Share MIDI", systemImage: "square.and.arrow.up")
            }
            Divider()
            Button(role: .destructive) {
                isConfirmingDelete = true
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
        .confirmationDialog(
            "Delete “\(record.title)”?",
            isPresented: $isConfirmingDelete,
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive, action: onDelete)
        } message: {
            Text("The transcription and its audio will be deleted. This can't be undone.")
        }
    }

    @ViewBuilder
    private var details: some View {
        let date = Text(record.createdAt, format: .relative(presentation: .named))
        let duration = Text(Self.formattedDuration(record.duration))
            .accessibilityLabel(Duration.seconds(record.duration.rounded()).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .wide)))
        let notes = Text("^[\(record.noteCount) note](inflect: true)")
        if dynamicTypeSize.isAccessibilitySize {
            VStack(alignment: .leading, spacing: 2) {
                date
                duration
                notes
            }
        } else {
            HStack(spacing: 6) {
                date
                Text(verbatim: "·").accessibilityHidden(true)
                duration.monospacedDigit()
                Text(verbatim: "·").accessibilityHidden(true)
                notes
            }
            .lineLimit(1)
        }
    }

    static func formattedDuration(_ seconds: Double) -> String {
        let duration = Duration.seconds(seconds.rounded())
        return duration.formatted(.time(pattern: seconds >= 3600 ? .hourMinuteSecond : .minuteSecond))
    }
}

/// A mini piano roll of a transcription: time on x, pitch on y (high notes at the top), note
/// opacity from velocity.
struct NotesThumbnail: View {
    let id: UUID
    let eventsData: Data

    @State private var thumbnail: Thumbnail?

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 8, style: .continuous)
        Canvas { context, size in
            guard let thumbnail, !thumbnail.notes.isEmpty else { return }
            let inset: CGFloat = 4
            let width = size.width - 2 * inset
            let height = size.height - 2 * inset
            let rowHeight = max(1.5, height / CGFloat(thumbnail.keySpan + 1))
            for note in thumbnail.notes {
                let rect = CGRect(
                    x: inset + CGFloat(note.start) * width,
                    y: inset + CGFloat(1 - note.pitch) * (height - rowHeight),
                    width: max(1.5, CGFloat(note.end - note.start) * width),
                    height: rowHeight
                )
                context.fill(Path(rect), with: .color(.accentColor.opacity(Double(note.opacity))))
            }
        }
        .background(.fill.tertiary, in: shape)
        .clipShape(shape)
        .task(id: id) {
            thumbnail = await Thumbnail.make(from: eventsData)
        }
    }

    /// Notes normalised to the unit square, at most `maximumNotes` of them.
    struct Thumbnail: Sendable {
        struct Note: Sendable {
            var start: Float
            var end: Float
            /// 0 = lowest key of the piece, 1 = highest.
            var pitch: Float
            var opacity: Float
        }

        static let maximumNotes = 1500

        var notes: [Note]
        /// Highest minus lowest key shown.
        var keySpan: Int

        @concurrent
        static func make(from eventsData: Data) async -> Thumbnail {
            guard let events = try? TranscriptionEvents.decode(eventsData), !events.notes.isEmpty else {
                return Thumbnail(notes: [], keySpan: 1)
            }
            let notes = events.notes
            let end = max(notes.map(\.offset).max() ?? 0, 0.001)
            // Show at least two octaves so a few notes don't fill the whole height.
            var low = notes.map(\.key).min() ?? pianoLowestMidiKey
            var high = notes.map(\.key).max() ?? pianoLowestMidiKey
            let minimumSpan = 24
            if high - low < minimumSpan {
                let extra = minimumSpan - (high - low)
                low -= extra / 2
                high += extra - extra / 2
            }
            let span = high - low
            let stride = max(1, notes.count / maximumNotes)
            let sampled = Swift.stride(from: 0, to: notes.count, by: stride).map { notes[$0] }
            return Thumbnail(
                notes: sampled.map { note in
                    Note(
                        start: Float(note.onset / end),
                        end: Float(note.offset / end),
                        pitch: Float(note.key - low) / Float(span),
                        opacity: 0.35 + 0.65 * Float(note.velocity) / 127
                    )
                },
                keySpan: span
            )
        }
    }
}
