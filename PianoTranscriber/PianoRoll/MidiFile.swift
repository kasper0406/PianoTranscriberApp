//
//  MidiFile.swift
//  PianoTranscriber
//

import Foundation

/// Explicit seconds ↔ beats ↔ ticks conversion at a fixed tempo. `AVAudioSequencer` track
/// timestamps are in beats, so a note at `t` seconds sits at `beats(fromSeconds: t)`.
struct MidiTimeBase: Equatable, Sendable {
    var beatsPerMinute: Double = 120
    var ticksPerQuarterNote: Int = 480

    func beats(fromSeconds seconds: Double) -> Double { seconds * beatsPerMinute / 60 }
    func seconds(fromBeats beats: Double) -> Double { beats * 60 / beatsPerMinute }
    func ticks(fromSeconds seconds: Double) -> Int {
        Int((beats(fromSeconds: max(0, seconds)) * Double(ticksPerQuarterNote)).rounded())
    }
    var microsecondsPerQuarterNote: Int { Int((60_000_000 / beatsPerMinute).rounded()) }
}

/// Builds a Standard MIDI File (format 0, one track, channel 0) from a transcription:
/// tempo + 4/4 meta events, notes with their transcribed velocities, and sustain pedal as CC64 127/0.
/// The same bytes drive playback (loaded into `AVAudioSequencer`) and the MIDI export.
enum StandardMidiFile {
    static let sustainController: UInt8 = 64

    /// One channel message of the file, at its tick. `bytes` is the status byte and its data.
    struct Event: Equatable, Sendable {
        let tick: Int
        let priority: Int
        let bytes: [UInt8]
    }

    static func data(notes: [TranscribedNote], pedals: [SustainPedalEvent], timeBase: MidiTimeBase = MidiTimeBase()) -> Data {
        let events = events(notes: notes, pedals: pedals, timeBase: timeBase)

        var track: [UInt8] = []
        let tempo = timeBase.microsecondsPerQuarterNote
        track += [0x00, 0xFF, 0x51, 0x03, UInt8((tempo >> 16) & 0xFF), UInt8((tempo >> 8) & 0xFF), UInt8(tempo & 0xFF)]
        track += [0x00, 0xFF, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08]
        var currentTick = 0
        for event in events {
            track += variableLengthQuantity(event.tick - currentTick)
            track += event.bytes
            currentTick = event.tick
        }
        track += [0x00, 0xFF, 0x2F, 0x00]

        var file: [UInt8] = Array("MThd".utf8)
        file += bigEndian32(6)
        file += [0x00, 0x00] // format 0
        file += [0x00, 0x01] // one track
        file += [UInt8((timeBase.ticksPerQuarterNote >> 8) & 0x7F), UInt8(timeBase.ticksPerQuarterNote & 0xFF)]
        file += Array("MTrk".utf8)
        file += bigEndian32(track.count)
        file += track
        return Data(file)
    }

    /// The file's channel messages in playback order. Also what the modelled piano renders, so
    /// both instruments play exactly the same performance.
    static func events(notes: [TranscribedNote], pedals: [SustainPedalEvent], timeBase: MidiTimeBase = MidiTimeBase()) -> [Event] {
        // Same-tick ordering as infer.py `write_midi_file`: note off < control change < note on,
        // so a re-attack or re-pedal at the same tick releases first.
        var events: [Event] = []

        // Clamp each note to end no later than the next onset of the same key, so a note-off never cuts a re-attack.
        let byKey = Dictionary(grouping: notes, by: \.key)
        for (key, keyNotes) in byKey {
            guard (0...127).contains(key) else { continue }
            let sorted = keyNotes.sorted { $0.onset < $1.onset }
            var previousOnTick: Int?
            for (index, note) in sorted.enumerated() {
                let onTick = timeBase.ticks(fromSeconds: note.onset)
                if onTick == previousOnTick { continue } // duplicate attack on the same tick
                var offTick = max(onTick + 1, timeBase.ticks(fromSeconds: note.offset))
                if index + 1 < sorted.count {
                    let nextOnTick = timeBase.ticks(fromSeconds: sorted[index + 1].onset)
                    if nextOnTick > onTick {
                        offTick = min(offTick, nextOnTick)
                    }
                }
                let velocity = UInt8(min(max(note.velocity, 1), 127))
                events.append(Event(tick: onTick, priority: 2, bytes: [0x90, UInt8(key), velocity]))
                events.append(Event(tick: offTick, priority: 0, bytes: [0x80, UInt8(key), 0]))
                previousOnTick = onTick
            }
        }

        for pedal in mergedPedals(pedals) {
            let onTick = timeBase.ticks(fromSeconds: pedal.onset)
            let offTick = max(onTick + 1, timeBase.ticks(fromSeconds: pedal.offset))
            events.append(Event(tick: onTick, priority: 1, bytes: [0xB0, sustainController, 127]))
            events.append(Event(tick: offTick, priority: 1, bytes: [0xB0, sustainController, 0]))
        }

        events.sort { lhs, rhs in
            if lhs.tick != rhs.tick { return lhs.tick < rhs.tick }
            if lhs.priority != rhs.priority { return lhs.priority < rhs.priority }
            return lhs.bytes.lexicographicallyPrecedes(rhs.bytes)
        }
        return events
    }

    /// Unions overlapping pedal intervals (sorted by onset). Touching intervals stay separate (a re-pedal).
    static func mergedPedals(_ pedals: [SustainPedalEvent]) -> [SustainPedalEvent] {
        var merged: [SustainPedalEvent] = []
        for pedal in pedals.sorted(by: { $0.onset < $1.onset }) where pedal.offset > pedal.onset {
            if let last = merged.last, pedal.onset < last.offset {
                merged[merged.count - 1].offset = max(last.offset, pedal.offset)
            } else {
                merged.append(pedal)
            }
        }
        return merged
    }

    static func variableLengthQuantity(_ value: Int) -> [UInt8] {
        var value = max(0, value)
        var bytes: [UInt8] = [UInt8(value & 0x7F)]
        value >>= 7
        while value > 0 {
            bytes.insert(UInt8(value & 0x7F) | 0x80, at: 0)
            value >>= 7
        }
        return bytes
    }

    private static func bigEndian32(_ value: Int) -> [UInt8] {
        [UInt8((value >> 24) & 0xFF), UInt8((value >> 16) & 0xFF), UInt8((value >> 8) & 0xFF), UInt8(value & 0xFF)]
    }
}
