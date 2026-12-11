//
//  MusicXMLDirections.swift
//  PianoTranscriber
//
//  The v0.4.2/v0.4.3 parts of midi-to-score's `scorer/musicxml.py`: rolled-chord detection in the
//  writer (`_apply_arpeggio_detection`, `build_measure_map`), secondary-voice planning without
//  `<forward>` inside triplets (`_plan_secondary_voice_*`), and the per-voice direction schedule for
//  pedals, dynamics, hairpins, octave brackets and "arp." cues (`_schedule_measure_directions`) with
//  its emitters.
//

import Foundation

extension MusicXMLWriter {
    // MARK: - Directions

    enum DirectionPayload {
        case pedal(String)
        case dynamics(String)
        /// (type, number) — the number is written only above 1.
        case wedge(String, Int?)
        /// (type, placement, size, number).
        case octaveShift(String, String, Int, Int)
        /// (text, placement, font style).
        case arpeggioText(String, String, String)

        var isPedal: Bool { if case .pedal = self { return true } else { return false } }
        var isOctaveShift: Bool { if case .octaveShift = self { return true } else { return false } }
    }

    /// `(ev_div, rank, kind, payload, payload_staff)`. Ranks at one division: 0 pedal stop, 1 wedge
    /// stop, 2 octave-shift stop, 3 dynamics, 4 octave-shift start, 5 wedge start / arp. cue, 6 pedal
    /// start, 7 an octave-shift stop after the grace notes there.
    struct DirectionEvent {
        var div: Int
        var rank: Int
        var payload: DirectionPayload
        var staff: Int
    }

    private static func directionElement(_ parent: XMLNode, placement: String) -> XMLNode {
        parent.add("direction", [("placement", placement)])
    }

    private static func finishDirection(_ d: XMLNode, staff: Int, offset: Int) {
        if offset != 0 { d.add("offset", [("sound", "yes")], text: String(offset)) }
        d.add("staff", text: String(staff))
    }

    /// `_emit_direction_payload`.
    static func emitDirection(_ parent: XMLNode, _ ev: DirectionEvent, offset: Int = 0) {
        switch ev.payload {
        case .pedal(let type):
            emitPedal(parent, type, offset: offset)
        case .dynamics(let marking):
            let d = directionElement(parent, placement: "below")
            d.add("direction-type").add("dynamics").add(marking)
            finishDirection(d, staff: ev.staff, offset: offset)
        case .wedge(let type, let number):
            let d = directionElement(parent, placement: "below")
            var attrs = [("type", type)]
            if let number, number > 1 { attrs.append(("number", String(number))) }
            d.add("direction-type").add("wedge", attrs)
            finishDirection(d, staff: ev.staff, offset: offset)
        case .octaveShift(let type, let placement, let size, let number):
            let d = directionElement(parent, placement: placement)
            d.add("direction-type").add("octave-shift", [("type", type), ("size", String(size)), ("number", String(number))])
            finishDirection(d, staff: ev.staff, offset: offset)
        case .arpeggioText(let text, let placement, let fontStyle):
            let d = directionElement(parent, placement: placement)
            d.add("direction-type").add("words", fontStyle.isEmpty ? [] : [("font-style", fontStyle)], text: text)
            finishDirection(d, staff: ev.staff, offset: offset)
        }
    }

    /// `_emit_forward`.
    static func emitForward(_ parent: XMLNode, _ gap: Int, staff: Int, xmlVoice: Int) {
        if gap <= 0 { return }
        let fw = parent.add("forward")
        fw.add("duration", text: String(gap))
        fw.add("voice", text: String(xmlVoice))
        fw.add("staff", text: String(staff))
    }

    /// `_emit_forward_with_directions`: `<forward>` over `[start, end)`, split at the directions inside.
    static func emitForwardWithDirections(_ parent: XMLNode, from start: Int, to end: Int, staff: Int, xmlVoice: Int,
                                          events: [DirectionEvent], pointer: Int) -> Int {
        var p = pointer
        var cur = start
        while p < events.count && events[p].div < end {
            if events[p].div > cur {
                emitForward(parent, events[p].div - cur, staff: staff, xmlVoice: xmlVoice)
                cur = events[p].div
            }
            emitDirection(parent, events[p])
            p += 1
        }
        if cur < end { emitForward(parent, end - cur, staff: staff, xmlVoice: xmlVoice) }
        return p
    }

    /// The metre context of one measure for rests.
    struct RestContext {
        var beatDivs: Int
        var ts: TimeSignature
        var mLen: Int
        var isPickup: Bool
        var phase: Int

        func rests(_ a: Int, _ b: Int) -> [(Int, Int)] {
            MusicXMLWriter.restSpans(from: a, to: b, beatDivs: beatDivs, ts: ts, mLen: mLen, isPickup: isPickup, phaseOffset: phase)
        }

        func tupletFree(_ a: Int, _ b: Int) -> Bool {
            rests(a, b).allSatisfy { MusicXMLWriter.symbol($0.1).timeModification == nil }
        }
    }

    /// `_emit_rests_with_directions`: silent time over `[start, end)` — `<forward>` in a secondary voice,
    /// else rests split at clean direction points (always at an octave-shift) with the remaining
    /// directions inside a rest placed by `<offset>`. Returns the direction pointer.
    static func emitRestsWithDirections(_ parent: XMLNode, from start: Int, to end: Int, staff: Int, xmlVoice: Int,
                                        context ctx: RestContext, events: [DirectionEvent], pointer: Int,
                                        useForward: Bool) -> Int {
        if useForward {
            return emitForwardWithDirections(parent, from: start, to: end, staff: staff, xmlVoice: xmlVoice, events: events,
                                             pointer: pointer)
        }
        var p = pointer
        while p < events.count && events[p].div <= start {
            emitDirection(parent, events[p])
            p += 1
        }
        let rest = events[p...]
        let forced = Set(rest.filter { start < $0.div && $0.div < end && $0.payload.isOctaveShift }.map(\.div))
        let cands = Set(rest.filter { start < $0.div && $0.div < end && !$0.payload.isPedal }.map(\.div)).sorted()
        var bounds = [start]
        for sp in cands where forced.contains(sp) || (ctx.tupletFree(bounds[bounds.count - 1], sp) && ctx.tupletFree(sp, end)) {
            bounds.append(sp)
        }
        bounds.append(end)

        func subRests(_ a: Int, _ b: Int) -> [(Int, Int)] {
            if forced.isEmpty || ctx.tupletFree(a, b) { return ctx.rests(a, b) }
            // Per beat chunk, so a triplet remainder keeps its bracket structure.
            let bDivs = max(1, ctx.beatDivs)
            var cuts = [a]
            var stepB = (floorDiv(a + ctx.phase, bDivs) + 1) * bDivs - ctx.phase
            while stepB < b {
                if stepB > cuts[cuts.count - 1] { cuts.append(stepB) }
                stepB += bDivs
            }
            cuts.append(b)
            var out: [(Int, Int)] = []
            for j in 0..<(cuts.count - 1) { out += ctx.rests(cuts[j], cuts[j + 1]) }
            return out
        }

        var subParts: [(Int, [(Int, Int)])] = []
        var flat: [(Int, Int)] = []
        for i in 0..<(bounds.count - 1) {
            let parts = subRests(bounds[i], bounds[i + 1])
            subParts.append((bounds[i], parts))
            flat += parts
        }
        var tStarts = [Bool](repeating: false, count: flat.count)
        var tStops = tStarts
        if flat.contains(where: { symbol($0.1).timeModification != nil }) {
            (tStarts, tStops) = tupletBrackets(flat, phaseOffset: ctx.phase, isRestFlags: [Bool](repeating: true, count: flat.count))
        }
        var r = 0
        for (subA, parts) in subParts {
            while p < events.count && events[p].div <= subA {
                emitDirection(parent, events[p])
                p += 1
            }
            for (rStart, rDur) in parts {
                while p < events.count && events[p].div <= rStart {
                    emitDirection(parent, events[p])
                    p += 1
                }
                while p < events.count && rStart < events[p].div && events[p].div < rStart + rDur {
                    emitDirection(parent, events[p], offset: events[p].div - rStart)
                    p += 1
                }
                appendNote(parent, isRest: true, dur: rDur, staff: staff, xmlVoice: xmlVoice, tupletStart: tStarts[r],
                           tupletStop: tStops[r])
                r += 1
            }
        }
        return p
    }

    // MARK: - Secondary voices

    enum SecondaryEventKind { case forward, hiddenRest, chord }

    struct SecondaryEvent {
        var kind: SecondaryEventKind
        var onset: Int
        var duration: Int
        /// The chord record's index for `.chord`, else -1.
        var recordIndex: Int
    }

    struct SecondaryPlan {
        var events: [SecondaryEvent]
        var tupletStarts: [Bool]
        var tupletStops: [Bool]
        /// Event index -> index among the timed (non-forward) events.
        var timedIndex: [Int: Int]
    }

    /// `_plan_secondary_voice_gap`: a silent gap of a secondary voice as `<forward>` where that is safe
    /// for OSMD and invisible rests inside triplet spans or off the triplet grid.
    static func planSecondaryVoiceGap(_ cur: Int, _ target: Int, tupletSpans: [(Int, Int)],
                                      context ctx: RestContext) -> [(SecondaryEventKind, Int, Int)] {
        let a0 = cur, b0 = target
        if b0 <= a0 { return [] }
        let ph = ctx.phase
        let bDivs = max(1, ctx.beatDivs)
        let cuts = Set(tupletSpans.flatMap { [$0.0, $0.1] }.filter { a0 < $0 && $0 < b0 }).sorted()
        let bounds = [a0] + cuts + [b0]
        var raw: [(SecondaryEventKind, Int, Int)] = []
        for k in 0..<(bounds.count - 1) {
            let sa = bounds[k], sb = bounds[k + 1]
            if sb <= sa { continue }
            if tupletSpans.contains(where: { $0.0 < sb && sa < $0.1 }) {
                for (rOn, rDur) in ctx.rests(sa, sb) { raw.append((.hiddenRest, rOn, rDur)) }
                continue
            }
            var bCuts = [sa]
            if !ctx.isPickup && ph == 0 && bDivs > 0 {
                var stepB = (floorDiv(sa + ph, bDivs) + 1) * bDivs - ph
                while stepB < sb {
                    if stepB > bCuts[bCuts.count - 1] { bCuts.append(stepB) }
                    stepB += bDivs
                }
            }
            bCuts.append(sb)
            for j in 0..<(bCuts.count - 1) {
                let ca = bCuts[j], cb = bCuts[j + 1]
                if cb <= ca { continue }
                let offTriplet = floorMod(cb - ca, 3) != 0 || floorMod(ca, 3) != 0 || floorMod(ca + ph, 3) != 0
                    || floorMod(cb + ph, 3) != 0
                let parts = ctx.rests(ca, cb)
                let hasTmod = parts.contains { symbol($0.1).timeModification != nil }
                if offTriplet || hasTmod {
                    for (rOn, rDur) in parts { raw.append((.hiddenRest, rOn, rDur)) }
                } else {
                    raw.append((.forward, ca, cb - ca))
                }
            }
        }
        var merged: [(SecondaryEventKind, Int, Int)] = []
        for item in raw {
            if item.0 == .forward, let last = merged.last, last.0 == .forward, last.1 + last.2 == item.1 {
                merged[merged.count - 1].2 += item.2
            } else {
                merged.append(item)
            }
        }
        return merged
    }

    /// `_plan_secondary_voice_events`: the timeline of a secondary voice (`<forward>`, invisible rests,
    /// chords), its gaps also cut at `dirCutDivs`, with triplet brackets over chords and rests.
    static func planSecondaryVoiceEvents(_ recs: [ChordRecord], graceOnsets: [Int], context ctx: RestContext,
                                         dirCutDivs: [Int] = []) -> SecondaryPlan {
        let spans = collectTupletSpans(recs.map { ($0.onset, $0.duration) }, phaseOffset: ctx.phase, mLen: ctx.mLen)
        let cuts = Set(dirCutDivs.filter { 0 < $0 && $0 < ctx.mLen }).sorted()
        var events: [SecondaryEvent] = []
        func gap(_ s: Int, _ e: Int) {
            let pts = [s] + cuts.filter { s < $0 && $0 < e } + [e]
            for i in 0..<(pts.count - 1) where pts[i + 1] > pts[i] {
                for (k, on, dur) in planSecondaryVoiceGap(pts[i], pts[i + 1], tupletSpans: spans, context: ctx) {
                    events.append(SecondaryEvent(kind: k, onset: on, duration: dur, recordIndex: -1))
                }
            }
        }
        var cur = 0, gp = 0
        for (r, rec) in recs.enumerated() {
            while gp < graceOnsets.count && graceOnsets[gp] < rec.onset {
                let gOn = graceOnsets[gp]
                if gOn > cur {
                    gap(cur, gOn)
                    cur = gOn
                }
                gp += 1
            }
            if rec.onset > cur {
                gap(cur, rec.onset)
                cur = rec.onset
            }
            while gp < graceOnsets.count && graceOnsets[gp] <= rec.onset { gp += 1 }
            events.append(SecondaryEvent(kind: .chord, onset: rec.onset, duration: rec.duration, recordIndex: r))
            cur = rec.onset + rec.duration
        }
        while gp < graceOnsets.count {
            let gOn = min(ctx.mLen, graceOnsets[gp])
            if gOn > cur {
                gap(cur, gOn)
                cur = gOn
            }
            gp += 1
        }
        if cur < ctx.mLen { gap(cur, ctx.mLen) }

        var timedIndex: [Int: Int] = [:]
        var timed: [(Int, Int)] = []
        var restFlags: [Bool] = []
        for (i, ev) in events.enumerated() where ev.kind != .forward {
            timedIndex[i] = timed.count
            timed.append((ev.onset, ev.duration))
            restFlags.append(ev.kind != .chord)
        }
        let (starts, stops) = tupletBrackets(timed, phaseOffset: ctx.phase, isRestFlags: restFlags)
        return SecondaryPlan(events: events, tupletStarts: starts, tupletStops: stops, timedIndex: timedIndex)
    }

    /// A position in document order: (measure, voice position, division, 1 for a start / 0 for a stop).
    struct DocKey: Comparable {
        var measure: Int, voicePosition: Int, div: Int, isStart: Int
        static func < (a: DocKey, b: DocKey) -> Bool {
            (a.measure, a.voicePosition, a.div, a.isStart) < (b.measure, b.voicePosition, b.div, b.isStart)
        }
    }

    /// `_allocate_doc_span_numbers`: the smallest free `number` (1...maxNum) for spans in document order.
    static func allocateDocSpanNumbers(_ intervals: [(DocKey, DocKey, Int)], maxNum: Int = 6) -> [Int: Int] {
        let ordered = intervals.sorted { a, b in
            if a.0 != b.0 { return a.0 < b.0 }
            if a.1 != b.1 { return a.1 < b.1 }
            return a.2 < b.2
        }
        var active: [(DocKey, Int)] = []
        var assigned: [Int: Int] = [:]
        for (s, e, idx) in ordered {
            active = active.filter { $0.0 > s }
            let used = Set(active.map(\.1))
            var num = 1
            while used.contains(num) && num < maxNum { num += 1 }
            assigned[idx] = num
            active.append((e, num))
        }
        return assigned
    }

    /// `_build_sv_reachability`: (exact cursor ticks, primary rest gaps, secondary forward gaps).
    private static func reachability(_ recs: [ChordRecord], graceOnsets: [Int], mLen: Int, secondary: Bool,
                                     plan: SecondaryPlan?) -> (Set<Int>, [(Int, Int)], [(Int, Int)]) {
        var exact: Set<Int> = [0, mLen]
        for r in recs {
            exact.insert(r.onset)
            exact.insert(r.onset + r.duration)
        }
        for g in graceOnsets { exact.insert(min(mLen, g)) }
        var restGaps: [(Int, Int)] = []
        var forwardGaps: [(Int, Int)] = []
        if secondary, let plan {
            for ev in plan.events where ev.kind == .forward && ev.duration > 0 { forwardGaps.append((ev.onset, ev.onset + ev.duration)) }
        } else {
            func add(_ a: Int, _ b: Int) { if secondary { forwardGaps.append((a, b)) } else { restGaps.append((a, b)) } }
            var cur = 0, gp = 0
            for r in recs {
                while gp < graceOnsets.count && graceOnsets[gp] < r.onset {
                    let gOn = graceOnsets[gp]
                    if gOn > cur {
                        add(cur, gOn)
                        cur = gOn
                    }
                    gp += 1
                }
                if r.onset > cur {
                    add(cur, r.onset)
                    cur = r.onset
                }
                while gp < graceOnsets.count && graceOnsets[gp] <= r.onset { gp += 1 }
                cur += r.duration
            }
            while gp < graceOnsets.count {
                let gOn = min(mLen, graceOnsets[gp])
                if gOn > cur {
                    add(cur, gOn)
                    cur = gOn
                }
                gp += 1
            }
            if cur < mLen { add(cur, mLen) }
        }
        return (exact, restGaps, forwardGaps)
    }

    /// (staff, voice) in a measure.
    struct StaffVoice: Hashable {
        var staff: Int, voice: Int
    }

    /// `_resolve_ottava_span_voices`: the voices that start and stop an octave bracket, and the grace
    /// onset it stops after (if its last attack is a grace note).
    private static func ottavaSpanVoices(_ sp: ScoreOttava.Span, svOrder: [Int: [StaffVoice]], records: [MSV: [ChordRecord]],
                                         graces: [MSV: GraceOnsets], layout: MeasureLayout) -> (Int, Int, Int?) {
        let st = sp.staff == 1 || sp.staff == 2 ? sp.staff : 1
        let endBoundS = sp.startMeasure == sp.endMeasure ? sp.endDiv : layout.length(sp.startMeasure)
        var coveredS: [Int] = []
        var exactStartS: [Int] = []
        for sv in svOrder[sp.startMeasure] ?? [] where sv.staff == st {
            let key = MSV(measure: sp.startMeasure, staff: st, voice: sv.voice)
            let recs = records[key] ?? []
            let gmap = graces[key] ?? [:]
            var hasNote = recs.contains { $0.onset < endBoundS && $0.onset + $0.duration > sp.startDiv }
            if !hasNote { hasNote = gmap.keys.contains { sp.startDiv <= $0 && $0 < endBoundS } }
            if hasNote {
                coveredS.append(sv.voice)
                if recs.contains(where: { $0.onset == sp.startDiv }) || gmap[sp.startDiv] != nil { exactStartS.append(sv.voice) }
            }
        }
        func pickStop(_ minVoice: Int) -> (Int?, Int?) {
            let startBoundE = sp.startMeasure == sp.endMeasure ? sp.startDiv : 0
            var bestKey: (Int, Int, Int, Int)?
            var bestV: Int?
            var bestGrace: Int?
            for sv in svOrder[sp.endMeasure] ?? [] where sv.staff == st && sv.voice >= minVoice {
                let key = MSV(measure: sp.endMeasure, staff: st, voice: sv.voice)
                for r in records[key] ?? [] where r.onset >= startBoundE && r.onset < sp.endDiv {
                    let cand = (r.onset, min(r.onset + r.duration, sp.endDiv), 1, sv.voice)
                    if bestKey == nil || cand > bestKey! {
                        bestKey = cand
                        bestV = sv.voice
                        bestGrace = nil
                    }
                }
                for gOn in (graces[key] ?? [:]).keys where startBoundE <= gOn && gOn < sp.endDiv {
                    let cand = (gOn, gOn, 0, sv.voice)
                    if bestKey == nil || cand > bestKey! {
                        bestKey = cand
                        bestV = sv.voice
                        bestGrace = gOn
                    }
                }
            }
            if bestV == nil {
                for sv in svOrder[sp.endMeasure] ?? [] where sv.staff == st && sv.voice >= minVoice {
                    let key = MSV(measure: sp.endMeasure, staff: st, voice: sv.voice)
                    for gOn in (graces[key] ?? [:]).keys where gOn == sp.endDiv && gOn >= startBoundE {
                        let cand = (gOn, gOn, 0, sv.voice)
                        if bestKey == nil || cand > bestKey! {
                            bestKey = cand
                            bestV = sv.voice
                            bestGrace = gOn
                        }
                    }
                }
            }
            return (bestV, bestGrace)
        }
        let (rawStop, rawGrace) = pickStop(1)
        if sp.startMeasure < sp.endMeasure {
            let vStart = exactStartS.min() ?? coveredS.min() ?? 1
            return (vStart, rawStop ?? 1, rawGrace)
        }
        let compat = exactStartS.filter { rawStop == nil || $0 <= rawStop! }
        let vStart = compat.min() ?? coveredS.min() ?? 1
        let (vStop, graceStop) = pickStop(vStart)
        if let vStop { return (vStart, vStop, graceStop) }
        return (vStart, vStart, nil)
    }

    // MARK: - Rolled chords

    private struct ArpKey: Hashable { var measure: Int, staff: Int, onset: Int, group: Int? }

    /// `_find_suppressed_arpeggio_groups`: roll groups that end up a singleton or a strict part of a
    /// chord in some voice.
    static func suppressedArpeggioGroups(_ records: [MSV: [ChordRecord]]) -> Set<Int> {
        var grouped: [ArpKey: [(voice: Int, chord: [Segment], seg: Segment)]] = [:]
        for (key, recs) in records {
            for r in recs {
                for seg in r.notes where !seg.tieStop && (seg.arpeggiateDir == "up" || seg.arpeggiateDir == "down") {
                    guard let gid = seg.arpeggiateGroupID else { continue }
                    grouped[ArpKey(measure: key.measure, staff: key.staff, onset: r.onset, group: gid), default: []]
                        .append((key.voice, r.notes, seg))
                }
            }
        }
        var suppressed = Set<Int>()
        for (k, entries) in grouped {
            let gid = k.group!
            let voices = Set(entries.map(\.voice))
            let dir = entries[0].seg.arpeggiateDir
            var byVoice: [Int: [Segment]] = [:]
            for e in entries { byVoice[e.voice] = e.chord }
            let covered = byVoice.values.allSatisfy { uc in
                uc.allSatisfy { !$0.tieStop && $0.arpeggiateDir == dir && $0.arpeggiateGroupID == gid }
            }
            if voices.count == 1 {
                let uc = entries[0].chord
                if !(uc.count >= 2 && entries.count == uc.count && covered) { suppressed.insert(gid) }
            } else if !(entries.count >= 2 && covered) {
                suppressed.insert(gid)
            }
        }
        return suppressed
    }

    /// `_reconcile_arpeggios_for_osmd`: keep `<arpeggiate/>` only on a whole one-voice chord; a roll
    /// across voices of a staff becomes an italic "arp." cue `(measure, onset, staff)`; partial marks go.
    static func reconcileArpeggios(_ records: [MSV: [ChordRecord]]) -> [(Int, Int, Int)] {
        var grouped: [ArpKey: [(voice: Int, chord: [Segment], seg: Segment)]] = [:]
        for (key, recs) in records {
            for r in recs {
                for seg in r.notes {
                    if seg.tieStop {
                        seg.arpeggiateDir = nil
                        seg.arpeggiateGroupID = nil
                        continue
                    }
                    if seg.arpeggiateDir == "up" || seg.arpeggiateDir == "down" {
                        grouped[ArpKey(measure: key.measure, staff: key.staff, onset: r.onset, group: seg.arpeggiateGroupID),
                                default: []].append((key.voice, r.notes, seg))
                    }
                }
            }
        }
        struct TextEvent: Hashable, Comparable {
            var m: Int, on: Int, st: Int
            static func < (a: TextEvent, b: TextEvent) -> Bool { (a.m, a.on, a.st) < (b.m, b.on, b.st) }
        }
        var text = Set<TextEvent>()
        let keys = grouped.keys.sorted { a, b in
            (a.measure, a.staff, a.onset, a.group ?? -1) < (b.measure, b.staff, b.onset, b.group ?? -1)
        }
        for k in keys {
            let entries = grouped[k]!
            let voices = Set(entries.map(\.voice))
            let dir = entries[0].seg.arpeggiateDir
            var byVoice: [Int: [Segment]] = [:]
            for e in entries { byVoice[e.voice] = e.chord }
            let covered = byVoice.values.allSatisfy { uc in
                uc.allSatisfy { !$0.tieStop && $0.arpeggiateDir == dir && $0.arpeggiateGroupID == k.group }
            }
            if voices.count == 1 {
                let uc = entries[0].chord
                if !(uc.count >= 2 && entries.count == uc.count && covered) {
                    for e in entries {
                        e.seg.arpeggiateDir = nil
                        e.seg.arpeggiateGroupID = nil
                    }
                }
            } else {
                for e in entries {
                    e.seg.arpeggiateDir = nil
                    e.seg.arpeggiateGroupID = nil
                }
                if entries.count >= 2 && covered { text.insert(TextEvent(m: k.measure, on: k.onset, st: k.staff)) }
            }
        }
        return text.sorted().map { ($0.m, $0.on, $0.st) }
    }

    /// `build_measure_map(result, grid_v2=grid)`: where each written measure starts and ends in the
    /// performance (from the writer's own layout of `result`).
    static func measureMap(_ result: ScoreResult) -> [MeasureMapRow] {
        let grid = result.grid
        if result.notes.isEmpty && grid.beatsSec.isEmpty { return [] }
        let layout = buildLayout(result)
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let dpq = Double(divisionsPerQuarter)
        var bPos: [Int: Double] = [:]
        for m in firstM...lastM { bPos[m] = grid.quarterToBeat(Double(layout.starts[m]!) / dpq) }
        bPos[lastM + 1] = grid.quarterToBeat(Double(layout.ends[lastM]!) / dpq)
        let segments = grid.measureTimeSignatures
        return (firstM...lastM).map { m in
            let nominal = timeSignature(forBar: max(0, m - 1), segments: segments, fallback: grid.timeSignature)
            let sb = bPos[m]!, eb = bPos[m + 1]!
            return MeasureMapRow(measure: m, isPickup: m == 0, displayTimeSignature: layout.timeSignatures[m]!.description,
                                 nominalTimeSignature: nominal.description, startBeat: sb, endBeat: eb,
                                 startQuarter: Double(layout.starts[m]!) / dpq, endQuarter: Double(layout.ends[m]!) / dpq,
                                 startSec: grid.beatToSeconds(sb), endSec: grid.beatToSeconds(eb))
        }
    }

    /// `_apply_arpeggio_detection`: rolled chords snapped onto their anchor onsets, with
    /// `<arpeggiate/>` directions and group ids by note index. A group that would end up a singleton
    /// or a strict part of a printed chord is reverted to its own timing.
    /// `measureMap` is `metadata["measure_map"]`: the map of the unsimplified result (default: `result`'s own).
    static func applyArpeggioDetection(_ result: ScoreResult, measureMap mmap: [MeasureMapRow]? = nil)
        -> (result: ScoreResult, dirs: [Int: String]?, groups: [Int: Int]?) {
        if result.notes.isEmpty { return (result, nil, nil) }
        let arp = RolledChords.detect(result.notes, grid: result.grid, pedals: result.pedalLines, measureMap: mmap ?? measureMap(result))
        if arp.groups.isEmpty { return (result, nil, nil) }
        var cur = arp.adjustedNotes
        var dirs = arp.arpeggiateByIndex
        var gids = arp.groupByIndex
        var updated = result
        updated.notes = cur
        while !dirs.isEmpty && !gids.isEmpty {
            let layout = buildLayout(updated)
            let segs = splitNotes(updated, layout: layout, arpeggiateByIndex: dirs, arpeggiateGroupByIndex: gids)
            let suppressed = suppressedArpeggioGroups(chordRecords(segs, layout: layout))
            if suppressed.isEmpty { break }
            var changed = false
            for (idx, gid) in gids where suppressed.contains(gid) {
                if idx >= 0 && idx < result.notes.count { cur[idx] = result.notes[idx] }
                dirs[idx] = nil
                gids[idx] = nil
                changed = true
            }
            if !changed { break }
            if dirs.isEmpty || gids.isEmpty { return (result, nil, nil) }
            updated.notes = cur
        }
        return (updated, dirs, gids)
    }

    /// The notes `build_musicxml_tree` prints, with their roll marks: rolled chords snapped and, with
    /// `simplify`, the learner preset applied around roll detection with upstream's rollback of roll
    /// groups that simplification would collapse (Python `build_musicxml_tree`, before the layout).
    static func arpeggioWork(_ orig: ScoreResult, detectArpeggios: Bool = true, simplify: ScoreSimplify.Config? = nil)
        -> (result: ScoreResult, dirs: [Int: String]?, groups: [Int: Int]?) {
        guard let cfg = simplify else {
            return detectArpeggios ? applyArpeggioDetection(orig) : (orig, nil, nil)
        }
        // Every detection uses `metadata["measure_map"]`, the unsimplified result's map.
        let mmap = orig.notes.isEmpty ? [] : measureMap(orig)
        func detect(_ r: ScoreResult) -> (result: ScoreResult, dirs: [Int: String]?, groups: [Int: Int]?) {
            applyArpeggioDetection(r, measureMap: mmap)
        }
        func simp(_ r: ScoreResult) -> ScoreResult { ScoreSimplify.simplify(r, config: cfg) }
        func moved(_ a: QuantizedNote, _ b: QuantizedNote) -> Bool {
            pyRoundInt(a.onsetQuarter * 24) != pyRoundInt(b.onsetQuarter * 24)
                || pyRoundInt(a.durationQuarter * 24) != pyRoundInt(b.durationQuarter * 24)
        }
        struct NoteKey: Hashable { var id: String, onset: Double, pitch: Int, staff: Int }
        func nkey(_ n: QuantizedNote) -> NoteKey { NoteKey(id: n.id, onset: pyRoundDigits(n.onsetSec, 6), pitch: n.pitch, staff: n.staff) }
        /// `_rollback_non_surviving_rolls`.
        func rollback(base: ScoreResult, snapped: ScoreResult, snappedGroups: [Int: Int]?, final: ScoreResult,
                      finalDirs: [Int: String]?) -> (ScoreResult?, Set<NoteKey>) {
            guard let snappedGroups, !snappedGroups.isEmpty else { return (nil, []) }
            let surviving = Set((finalDirs ?? [:]).keys.filter { $0 >= 0 && $0 < final.notes.count }.map { nkey(final.notes[$0]) })
            var byGroup: [Int: [Int]] = [:]
            for (idx, g) in snappedGroups { byGroup[g, default: []].append(idx) }
            var revert: Set<Int> = []
            for idxs in byGroup.values where idxs.contains(where: { moved(base.notes[$0], snapped.notes[$0]) }) {
                if idxs.filter({ surviving.contains(nkey(snapped.notes[$0])) }).count < 2 { revert.formUnion(idxs) }
            }
            if revert.isEmpty { return (nil, []) }
            var restored = base
            restored.notes = snapped.notes
            var keys: Set<NoteKey> = []
            for i in revert {
                restored.notes[i] = base.notes[i]
                keys.insert(nkey(base.notes[i]))
            }
            return (restored, keys)
        }

        var preSimp: ScoreResult?
        var preGroups: [Int: Int]?
        var work = orig
        if detectArpeggios {
            let r = detect(orig)
            preSimp = r.result
            preGroups = r.groups
            work = r.result
        }
        work = simp(work)
        guard detectArpeggios else { return (work, nil, nil) }

        var preRes = work
        var (res, dirs, gids) = detect(work)
        if let preSimp, let preGroups, !preGroups.isEmpty {
            let (rebuilt, _) = rollback(base: orig, snapped: preSimp, snappedGroups: preGroups, final: res, finalDirs: dirs)
            if let rebuilt {
                work = simp(rebuilt)
                preRes = work
                (res, dirs, gids) = detect(work)
            }
        }
        if let d = dirs, !d.isEmpty, zip(preRes.notes, res.notes).contains(where: { moved($0, $1) }) {
            let snapped = res
            let snappedGroups = gids
            (res, dirs, gids) = detect(simp(snapped))
            let (rolledBack, revertedKeys) = rollback(base: preRes, snapped: snapped, snappedGroups: snappedGroups, final: res,
                                                      finalDirs: dirs)
            if let rolledBack {
                let basePost = simp(rolledBack)
                var (cand, candDirs, candGroups) = detect(basePost)
                if let cd = candDirs, !cd.isEmpty, let cg = candGroups, !cg.isEmpty, !revertedKeys.isEmpty {
                    let dropGroups = Set(cg.filter { $0.key >= 0 && $0.key < basePost.notes.count && revertedKeys.contains(nkey(basePost.notes[$0.key])) }
                        .map(\.value))
                    if !dropGroups.isEmpty {
                        var newDirs = cd, newGroups = cg
                        var kept = cand.notes
                        for (idx, g) in cg where dropGroups.contains(g) {
                            kept[idx] = basePost.notes[idx]
                            newDirs[idx] = nil
                            newGroups[idx] = nil
                        }
                        cand = basePost
                        cand.notes = kept
                        candDirs = newDirs.isEmpty ? nil : newDirs
                        candGroups = newGroups.isEmpty ? nil : newGroups
                    }
                }
                (res, dirs, gids) = (cand, candDirs, candGroups)
            }
        }
        return (res, dirs, gids)
    }

    /// `_relocate_grace_notes_inside_held_notes`: a grace note strictly inside a held note of its own
    /// voice moves to the first voice lane free at that onset, so it prints at its exact onset.
    static func relocateGraceNotesInsideHeldNotes(_ records: [MSV: [ChordRecord]], _ graces: inout [MSV: GraceOnsets],
                                                  layout: MeasureLayout) {
        func spans(_ recs: [ChordRecord], _ g: Int) -> Bool { recs.contains { $0.onset < g && g < $0.onset + $0.duration } }
        for key in graces.keys.sorted() {
            guard (layout.firstMeasure...layout.lastMeasure).contains(key.measure), let gmap = graces[key], !gmap.isEmpty,
                  let own = records[key], !own.isEmpty else { continue }
            for gOn in gmap.keys.sorted() where spans(own, gOn) {
                var cand = 1
                while cand == key.voice || spans(records[MSV(measure: key.measure, staff: key.staff, voice: cand)] ?? [], gOn) {
                    cand += 1
                }
                let moved = graces[key]!.removeValue(forKey: gOn)!
                for g in moved { g.voice = cand }
                graces[MSV(measure: key.measure, staff: key.staff, voice: cand), default: [:]][gOn, default: []] += moved
            }
            if graces[key]?.isEmpty == true { graces[key] = nil }
        }
    }

    /// `_build_reconciled_qnotes_for_layout`: the printed notes (tied continuations joined) and grace
    /// notes as quantized notes in layout divisions, for the octave-bracket estimator.
    static func reconciledQNotes(_ records: [MSV: [ChordRecord]], _ graces: [MSV: GraceOnsets],
                                 layout: MeasureLayout, blockedBoundaryDivs: Set<Int> = []) -> [QuantizedNote] {
        let dpq = Double(divisionsPerQuarter)
        struct Key: Hashable { var group: Int, pitch: Int, staff: Int, voice: Int }
        var order: [Key] = []
        var grouped: [Key: [(Int, Int, Segment)]] = [:]
        for key in records.keys.sorted() where (layout.firstMeasure...layout.lastMeasure).contains(key.measure) {
            let mStart = layout.starts[key.measure]!
            for r in records[key]! {
                for seg in r.notes {
                    let gOn = mStart + seg.onsetDiv
                    let gEnd = gOn + seg.durDiv
                    let k = Key(group: seg.tieGroupID, pitch: seg.pitch, staff: key.staff, voice: key.voice)
                    if grouped[k] == nil { order.append(k) }
                    if seg.tieStop, let last = grouped[k]?.last, last.1 == gOn, !blockedBoundaryDivs.contains(gOn) {
                        grouped[k]![grouped[k]!.count - 1].1 = gEnd
                    } else {
                        grouped[k, default: []].append((gOn, gEnd, seg))
                    }
                }
            }
        }
        func note(id: String, pitch: Int, onQ: Double, durQ: Double, measure: Int, staff: Int, voice: Int, step: String,
                  alter: Int, octave: Int, grace: Bool, onsetSec: Double) -> QuantizedNote {
            QuantizedNote(id: id, pitch: pitch, onsetSec: onsetSec, offsetSec: onsetSec, velocity: 80, onsetBeat: onQ,
                          durationBeat: durQ, onsetQuarter: onQ, durationQuarter: durQ, measure: measure, beatInMeasure: 0,
                          subdivision: 1, staff: staff, voice: voice, step: step, alter: alter, octave: octave,
                          underPedal: false, isGrace: grace)
        }
        var out: [QuantizedNote] = []
        for k in order {
            for (i, (gOn, gEnd, seg)) in grouped[k]!.enumerated() {
                out.append(note(id: "rec_\(k.group)_\(i)", pitch: k.pitch, onQ: Double(gOn) / dpq,
                                durQ: Double(max(1, gEnd - gOn)) / dpq, measure: layout.measureAndOffset(gOn).measure,
                                staff: k.staff, voice: k.voice, step: seg.step, alter: seg.alter, octave: seg.octave,
                                grace: false, onsetSec: 0))
            }
        }
        for key in graces.keys.sorted() where (layout.firstMeasure...layout.lastMeasure).contains(key.measure) {
            let mStart = layout.starts[key.measure]!
            let gmap = graces[key]!
            for gOn in gmap.keys.sorted() {
                for g in gmap[gOn]! {
                    out.append(note(id: "rec_gr_\(key.measure)_\(key.staff)_\(key.voice)_\(g.orderIndex)", pitch: g.pitch,
                                    onQ: Double(mStart + gOn) / dpq, durQ: 0, measure: key.measure, staff: key.staff,
                                    voice: key.voice, step: g.step, alter: g.alter, octave: g.octave, grace: true,
                                    onsetSec: g.onsetSec))
                }
            }
        }
        // Python's final order (ids are unique, so the key is total).
        out.sort { a, b in
            (a.onsetQuarter, a.isGrace ? 0 : 1, a.pitch, a.staff, a.voice) != (b.onsetQuarter, b.isGrace ? 0 : 1, b.pitch, b.staff, b.voice)
                ? (a.onsetQuarter, a.isGrace ? 0 : 1, a.pitch, a.staff, a.voice) < (b.onsetQuarter, b.isGrace ? 0 : 1, b.pitch, b.staff, b.voice)
                : a.id < b.id
        }
        return out
    }

    // MARK: - Direction schedule

    struct DirectionSchedule {
        var svOrder: [Int: [StaffVoice]]
        var secondaryPlans: [MSV: SecondaryPlan]
        var events: [MSV: [DirectionEvent]]
    }

    static func restContext(_ layout: MeasureLayout, _ m: Int) -> RestContext {
        RestContext(beatDivs: layout.beatDivs(for: m), ts: layout.timeSignatures[m]!, mLen: layout.length(m), isPickup: m == 0,
                    phase: layout.phaseOffset(for: m))
    }

    /// `_schedule_measure_directions`: each direction goes to a voice whose cursor reaches its division
    /// cleanly (an exact chord or rest boundary, a rest it can split without triplets, or a `<forward>`).
    static func scheduleDirections(layout: MeasureLayout, records: [MSV: [ChordRecord]], graces: [MSV: GraceOnsets],
                                   pedalEvents: [(Int, [(Int, String)])], dynamics: [ScoreDynamics.DynamicEvent],
                                   wedges: [ScoreDynamics.WedgeEvent], ottava: [ScoreOttava.Span],
                                   arpeggioText: [(Int, Int, Int)]) -> DirectionSchedule {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        var svOrder: [Int: [StaffVoice]] = [:]
        var svPos: [Int: [StaffVoice: Int]] = [:]
        var plans: [MSV: SecondaryPlan] = [:]
        var reach: [MSV: (Set<Int>, [(Int, Int)], [(Int, Int)])] = [:]
        for m in firstM...lastM {
            var extra: [Int: Set<Int>] = [1: [], 2: []]
            for (k, recs) in records where k.measure == m && k.voice > 1 && !recs.isEmpty { extra[k.staff, default: []].insert(k.voice) }
            for (k, g) in graces where k.measure == m && k.voice > 1 && !g.isEmpty { extra[k.staff, default: []].insert(k.voice) }
            let order = [StaffVoice(staff: 1, voice: 1)] + extra[1]!.sorted().map { StaffVoice(staff: 1, voice: $0) }
                + [StaffVoice(staff: 2, voice: 1)] + extra[2]!.sorted().map { StaffVoice(staff: 2, voice: $0) }
            svOrder[m] = order
            svPos[m] = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($1, $0) })
            let ctx = restContext(layout, m)
            for sv in order {
                let key = MSV(measure: m, staff: sv.staff, voice: sv.voice)
                let recs = records[key] ?? []
                let gOnsets = (graces[key] ?? [:]).keys.sorted()
                var plan: SecondaryPlan?
                if sv.voice > 1 {
                    plan = planSecondaryVoiceEvents(recs, graceOnsets: gOnsets, context: ctx)
                    plans[key] = plan
                }
                reach[key] = reachability(recs, graceOnsets: gOnsets, mLen: ctx.mLen, secondary: sv.voice > 1, plan: plan)
            }
        }

        struct GapKey: Hashable { var m: Int, staff: Int, voice: Int, a: Int, b: Int }
        var accepted: [GapKey: [Int]] = [:]
        func tryAcceptRestSplit(_ m: Int, _ sv: StaffVoice, _ div: Int) -> Bool {
            let (_, restGaps, _) = reach[MSV(measure: m, staff: sv.staff, voice: sv.voice)]!
            let ctx = restContext(layout, m)
            for (ga, gb) in restGaps where ga < div && div < gb {
                let key = GapKey(m: m, staff: sv.staff, voice: sv.voice, a: ga, b: gb)
                let prev = accepted[key] ?? []
                let cands = Set(prev + [div]).sorted()
                var bounds = [ga]
                for sp in cands where ctx.tupletFree(bounds[bounds.count - 1], sp) && ctx.tupletFree(sp, gb) { bounds.append(sp) }
                if bounds.contains(div) && prev.allSatisfy({ bounds.contains($0) }) {
                    accepted[key] = cands
                    return true
                }
                return false
            }
            return false
        }
        func canReachCleanly(_ m: Int, _ sv: StaffVoice, _ div: Int) -> Bool {
            guard let (exact, restGaps, fwdGaps) = reach[MSV(measure: m, staff: sv.staff, voice: sv.voice)] else { return false }
            if exact.contains(div) { return true }
            if fwdGaps.contains(where: { $0.0 < div && div < $0.1 }) { return true }
            if sv.voice == 1 && restGaps.contains(where: { $0.0 < div && div < $0.1 }) { return tryAcceptRestSplit(m, sv, div) }
            return false
        }
        func pickCleanSV(_ m: Int, _ div: Int, preferredStaff: Int = 1) -> StaffVoice {
            let list = svOrder[m] ?? [StaffVoice(staff: 1, voice: 1), StaffVoice(staff: 2, voice: 1)]
            let pref = list.contains(StaffVoice(staff: preferredStaff, voice: 1)) ? StaffVoice(staff: preferredStaff, voice: 1)
                : StaffVoice(staff: 1, voice: 1)
            func r(_ sv: StaffVoice) -> (Set<Int>, [(Int, Int)], [(Int, Int)]) { reach[MSV(measure: m, staff: sv.staff, voice: sv.voice)]! }
            if r(pref).0.contains(div) || tryAcceptRestSplit(m, pref, div) { return pref }
            for sv in list.filter({ $0 != pref && $0.staff == preferredStaff }) + list.filter({ $0 != pref && $0.staff != preferredStaff })
            where r(sv).0.contains(div) {
                return sv
            }
            for sv in list where sv != pref && sv.voice == 1 && tryAcceptRestSplit(m, sv, div) { return sv }
            for sv in list where sv != pref && r(sv).2.contains(where: { $0.0 < div && div < $0.1 }) { return sv }
            return pref
        }

        var events: [MSV: [DirectionEvent]] = [:]
        func add(_ m: Int, _ sv: StaffVoice, _ ev: DirectionEvent) {
            events[MSV(measure: m, staff: sv.staff, voice: sv.voice), default: []].append(ev)
        }
        for (pm, pevs) in pedalEvents {
            for (div, type) in pevs {
                add(pm, StaffVoice(staff: 2, voice: 1), DirectionEvent(div: div, rank: type == "stop" ? 0 : 6, payload: .pedal(type), staff: 2))
            }
        }
        for de in dynamics {
            let st = de.staff == 1 || de.staff == 2 ? de.staff : 1
            let host = pickCleanSV(de.measure, de.onsetDiv, preferredStaff: st)
            add(de.measure, host, DirectionEvent(div: de.onsetDiv, rank: 3, payload: .dynamics(de.marking), staff: st))
        }
        var wedgeHosts: [(StaffVoice, StaffVoice)] = []
        var wedgeIntervals: [(DocKey, DocKey, Int)] = []
        for (i, w) in wedges.enumerated() {
            var hs = pickCleanSV(w.startMeasure, w.startDiv)
            var he = pickCleanSV(w.endMeasure, w.endDiv)
            if w.startMeasure == w.endMeasure && svPos[w.startMeasure]![hs]! > svPos[w.endMeasure]![he]! {
                if canReachCleanly(w.endMeasure, hs, w.endDiv) { he = hs } else { hs = StaffVoice(staff: 1, voice: 1) }
            }
            wedgeHosts.append((hs, he))
            wedgeIntervals.append((DocKey(measure: w.startMeasure, voicePosition: svPos[w.startMeasure]![hs]!, div: w.startDiv, isStart: 1),
                                   DocKey(measure: w.endMeasure, voicePosition: svPos[w.endMeasure]![he]!, div: w.endDiv, isStart: 0), i))
        }
        let wedgeNums = allocateDocSpanNumbers(wedgeIntervals)
        for (i, w) in wedges.enumerated() {
            let (hs, he) = wedgeHosts[i]
            add(w.startMeasure, hs, DirectionEvent(div: w.startDiv, rank: 5, payload: .wedge(w.kind, wedgeNums[i]), staff: 1))
            add(w.endMeasure, he, DirectionEvent(div: w.endDiv, rank: 1, payload: .wedge("stop", wedgeNums[i]), staff: 1))
        }
        var ottavaVoices: [(Int, Int, Int, Int?)] = []
        var ottavaIntervals: [(DocKey, DocKey, Int)] = []
        for (i, sp) in ottava.enumerated() {
            let st = sp.staff == 1 || sp.staff == 2 ? sp.staff : 1
            let (vStart, vStop, graceStop) = ottavaSpanVoices(sp, svOrder: svOrder, records: records, graces: graces, layout: layout)
            let stopDiv = graceStop ?? sp.endDiv
            ottavaVoices.append((st, vStart, vStop, graceStop))
            ottavaIntervals.append((DocKey(measure: sp.startMeasure, voicePosition: svPos[sp.startMeasure]![StaffVoice(staff: st, voice: vStart)] ?? 0,
                                           div: sp.startDiv, isStart: 1),
                                    DocKey(measure: sp.endMeasure, voicePosition: svPos[sp.endMeasure]![StaffVoice(staff: st, voice: vStop)] ?? 0,
                                           div: stopDiv, isStart: 0), i))
        }
        let ottavaNums = allocateDocSpanNumbers(ottavaIntervals)
        for (i, sp) in ottava.enumerated() {
            let (st, vStart, vStop, graceStop) = ottavaVoices[i]
            let num = ottavaNums[i]!
            let place = sp.shiftType == "up" ? "below" : "above"
            add(sp.startMeasure, StaffVoice(staff: st, voice: vStart),
                DirectionEvent(div: sp.startDiv, rank: 4, payload: .octaveShift(sp.shiftType, place, sp.size, num), staff: st))
            add(sp.endMeasure, StaffVoice(staff: st, voice: vStop),
                DirectionEvent(div: graceStop ?? sp.endDiv, rank: graceStop == nil ? 2 : 7,
                               payload: .octaveShift("stop", place, sp.size, num), staff: st))
        }
        for (m, on, st0) in arpeggioText {
            let st = st0 == 1 || st0 == 2 ? st0 : 1
            let host = pickCleanSV(m, on, preferredStaff: st)
            add(m, host, DirectionEvent(div: on, rank: 5, payload: .arpeggioText("arp.", st == 1 ? "above" : "below", "italic"), staff: st))
        }

        // Re-plan secondary voices that host directions inside them, cutting their gaps there.
        for (key, evs) in events where key.voice > 1 && plans[key] != nil {
            let mLen = layout.length(key.measure)
            let cuts = Set(evs.filter { 0 < $0.div && $0.div < mLen && !$0.payload.isPedal }.map(\.div)).sorted()
            if cuts.isEmpty { continue }
            plans[key] = planSecondaryVoiceEvents(records[key] ?? [], graceOnsets: (graces[key] ?? [:]).keys.sorted(),
                                                  context: restContext(layout, key.measure), dirCutDivs: cuts)
        }
        return DirectionSchedule(svOrder: svOrder, secondaryPlans: plans, events: events)
    }
}
