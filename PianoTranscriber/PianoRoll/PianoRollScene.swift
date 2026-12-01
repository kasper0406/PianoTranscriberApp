//
//  PianoRoll.swift
//  PianoTranscriber
//
//  Created by Kasper Nielsen on 28/05/2024.
//

import Foundation
import SpriteKit

enum PianoKeyType {
    case white
    case black
}

private func findMidiEventJustAfter(_ events: [TranscribedNote], _ time: Double) -> Int? {
    var low = 0
    var high = events.count

    while low < high {
        let mid = low + (high - low) / 2
        if events[mid].onset < time {
            low = mid + 1
        } else {
            high = mid
        }
    }

    if low >= events.count {
        return nil
    }
    return low
}

class PianoRollScene: SKScene, ObservableObject, PlaybackTransport {
    
    private var audioManager: AudioManager?
    
    private var events: [TranscribedNote] = []
    private var eventToNode: [TranscribedNote:SKSpriteNode] = [:]
    private var keyToNode: [Int:(PianoKeyType, SKSpriteNode)] = [:]
    private var nextEventIdx: Int? = nil
    
    @Published private(set) var isPlaying: Bool = false
    @Published private(set) var duration: Double = 0.0
    @Published var playbackTime: Double = 0.0
    
    let pianoWidth: Double = 35.0
    let pianoBorder1Width: Double = 1.0
    let pianoBorder2Width: Double = 3.0
    private lazy var eventStartPosition: Double = pianoWidth + pianoBorder1Width + pianoBorder2Width
    
    let numKeys: Int = 88
    let numWhiteKeys: Int = 52
    
    private var internalPlaybackTime: Double = 0
    private var lastUpdateTime: TimeInterval = 0
    private var eventNode: SKNode? = nil
    
    let timeScaleFactor = 400.0 // (x units / second)
    
    let eventColor: UIColor = UIColor(red: 0.2, green: 0.2, blue: 1.0, alpha: 1.0)
    let keyColorWhite: UIColor = UIColor(red: 0.99, green: 0.96, blue: 0.94, alpha: 1.0)
    let keyColorBlack: UIColor = .black
    
    /// Shows `transcription` and stages it for playback. If staging fails the scene is cleared
    /// (as is the audio manager), so the notes, node map and audio always describe the same song.
    func setup(_ transcription: Transcription, _ audioManager: AudioManager) throws {
        pause()
        self.audioManager = audioManager
        audioManager.transport = self

        // Only notes on the 88-key piano can be drawn; the decoder never produces others.
        var stagingError: Error?
        do {
            try audioManager.stage(transcription)
            events = transcription.notes.filter { (0..<numKeys).contains($0.pianoKeyIndex) }
        } catch {
            events = []
            stagingError = error
        }
        duration = audioManager.originalAudioDuration

        nextEventIdx = events.isEmpty ? nil : 0
        internalPlaybackTime = 0
        lastUpdateTime = 0
        isPlaying = false
        playbackTime = 0.0

        redrawAll()
        if let stagingError {
            throw stagingError
        }
    }
    
    func play() {
        audioManager?.setPlaybackTime(internalPlaybackTime) // This is kind of hacky, but it is to make sure user editing time works
        isPlaying = true
        
        // It is slightly incorrect to play here, and then in the update function we use a
        // potentially wrong delta time to update event positions.
        // However, the update function should be called very frequently, so I expect the delay
        // to be insignificant.
        do {
            try audioManager?.play()
        } catch {
            isPlaying = false
        }
    }
    
    func pause() {
        audioManager?.pause()
        isPlaying = false
    }

    // MARK: PlaybackTransport (audio session interruptions / route changes)

    func pausePlayback() {
        pause()
    }

    func resumePlayback() {
        play()
    }

    override func didMove(to view: SKView) {
        // SpriteKit does not re-resolve dynamic colours, so resolve against the view's appearance
        // (the player updates it again when the colour scheme changes).
        backgroundColor = UIColor.systemBackground.resolvedColor(with: view.traitCollection)
        view.ignoresSiblingOrder = true
        redrawAll()
    }
    
    private func redrawAll() {
        eventToNode = [:]
        keyToNode = [:]
        
        removeAllChildren()
        let noteLines = drawPiano()
        drawEvents(
            noteLines: noteLines
        )
    }
    
    override func update(_ sceneTime: TimeInterval) {
        if isPlaying {
            var possibleEventsToActivateIdx = self.nextEventIdx
            let deltaTime = sceneTime - lastUpdateTime
            updateEventsToPosition(self.internalPlaybackTime + deltaTime)

            while let eventIdx = possibleEventsToActivateIdx,
                  eventIdx < self.events.count,
                  self.events[eventIdx].onset < self.internalPlaybackTime {
                // The event was just activated - animate it!
                let event = self.events[eventIdx]
                let nextIdx = eventIdx + 1
                possibleEventsToActivateIdx = nextIdx < self.events.count ? nextIdx : nil
                guard let eventNode = eventToNode[event], let key = keyToNode[event.pianoKeyIndex] else {
                    continue
                }
                let (keyType, keyNode) = key

                let fadeInTime = 0.01
                let fadeOutTime = 0.01
                let activeDuration = event.duration
                let changeColor = SKAction.colorize(with: .red, colorBlendFactor: 1.0, duration: fadeInTime)
                let keepColor = SKAction.colorize(with: .red, colorBlendFactor: 1.0, duration: activeDuration)
                
                let revertColorEvent = SKAction.colorize(with: eventColor, colorBlendFactor: 1.0, duration: fadeOutTime)
                let sequenceEvent = SKAction.sequence([changeColor, keepColor, revertColorEvent])
                eventNode.run(sequenceEvent)

                let keyColor = switch keyType {
                case .black: keyColorBlack
                case .white: keyColorWhite
                }
                let revertColorKey = SKAction.colorize(with: keyColor, colorBlendFactor: 1.0, duration: fadeOutTime)
                let sequenceKey = SKAction.sequence([changeColor, keepColor, revertColorKey])
                keyNode.run(sequenceKey)
            }
        }
        
        lastUpdateTime = sceneTime
    }
    
    func setPlaybackTime(_ time: TimeInterval) {
        audioManager?.setPlaybackTime(time)
        setEventsOnlyPlaybackTime(time)
    }
    
    func setEventsOnlyPlaybackTime(_ time: TimeInterval) {
        nextEventIdx = findMidiEventJustAfter(self.events, time)
        updateEventsToPosition(time)
    }
    
    private func updateEventsToPosition(_ time: TimeInterval) {
        guard let eventNode = self.eventNode else {
            // Nothing to do
            return
        }
        
        let distance = (self.internalPlaybackTime - time) * timeScaleFactor
        eventNode.position.x += distance
        self.internalPlaybackTime = time
        
        // It is expensive to update the playbackTime variable, as it updates the SwiftUI view
        // Therefore we only do it occationally
        let playbackTimeLack = 0.2 // seconds
        if abs(self.internalPlaybackTime - self.playbackTime) > playbackTimeLack {
            self.playbackTime = self.internalPlaybackTime
            if self.internalPlaybackTime >= duration {
                pause()
            }
        }
        
        // Update the nextEventId
        while let eventIdx = self.nextEventIdx,
              eventIdx < self.events.count,
              self.events[eventIdx].onset < time {
            let nextIdx = eventIdx + 1
            self.nextEventIdx = nextIdx < self.events.count ? nextIdx : nil
        }
        
        updateEventVisibility()
    }
    
    private func drawEvents(noteLines: [(CGFloat, CGFloat)]) {
        self.eventNode = SKNode()
        self.eventNode!.position.x = frame.minX + eventStartPosition
        addChild(eventNode!)

        for midiEvent in events {
            let (startY, endY) = noteLines[midiEvent.pianoKeyIndex]
            let height = CGFloat(endY - startY)
            
            let startX = midiEvent.onset * timeScaleFactor
            let endX = midiEvent.offset * timeScaleFactor
            let width = CGFloat(endX - startX)
            
            let event = SKSpriteNode(color: eventColor, size: CGSize(width: width, height: height))
            event.position = CGPoint(x: Double(startX) + width / 2, y: (startY + endY) / 2)
            event.zPosition = 1.0
            eventToNode.updateValue(event, forKey: midiEvent)
        }
        
        updateEventVisibility()
    }
    
    private func updateEventVisibility() {
        let isVisible = { (eventNode: SKSpriteNode) -> Bool in
            let startX = eventNode.position.x - eventNode.size.width / 2
            let endX = eventNode.position.x + eventNode.size.width / 2
            
            let currentPosition = self.internalPlaybackTime * self.timeScaleFactor
            let lastVisiblePosition = currentPosition + self.size.width
            return endX >= currentPosition && startX <= lastVisiblePosition
        }
        
        guard let container = self.eventNode else { return }

        // Detach all events that we not on the screen
        for node in container.children {
            if let eventNode = node as? SKSpriteNode {
                if !isVisible(eventNode) {
                    eventNode.removeFromParent()
                }
            }
        }
        
        // Walk back from maybeIdx to get the first index that is visible,
        // then walk forwards to ensure everything is dispalyed
        // The backward walking is necessary because a user may select an earlier playback time
        var onScreenIdx = if let idx = self.nextEventIdx {
            min(idx, self.events.count)
        } else { self.events.count }
        while onScreenIdx > 0, let node = self.eventToNode[self.events[onScreenIdx - 1]], isVisible(node) {
            onScreenIdx -= 1
        }
        
        while onScreenIdx < self.events.count {
            guard let eventNode = self.eventToNode[self.events[onScreenIdx]] else {
                onScreenIdx += 1
                continue
            }
            // The node is already displayed
            if eventNode.parent != nil {
                onScreenIdx += 1
                continue
            }
            
            // The node should now be displayed
            if isVisible(eventNode) {
                container.addChild(eventNode)
                onScreenIdx += 1
                continue
            }

            break
        }
        
    }
    
    private func drawPiano() -> [(CGFloat, CGFloat)] {
        let keyMargin = 0.5
        let whiteKeyHeight = (self.frame.height / CGFloat(numWhiteKeys)) - keyMargin
        let blackKeyHeight = whiteKeyHeight * 0.496
        
        var noteLines: [(CGFloat, CGFloat)] = [] // Start to end of key
        noteLines.reserveCapacity(numKeys)
        
        let spacing1 = whiteKeyHeight * 0.63
        let spacing2 = whiteKeyHeight * 0.72
        let spacing3 = whiteKeyHeight * 0.64
        
        let keyStartSpacing = [
            0.0,
            spacing1,
            (whiteKeyHeight + keyMargin) * 1,
            spacing1 + blackKeyHeight + spacing1,
            (whiteKeyHeight + keyMargin) * 2,
            (whiteKeyHeight + keyMargin) * 3,
            (whiteKeyHeight + keyMargin) * 3 + spacing2,
            (whiteKeyHeight + keyMargin) * 4,
            (whiteKeyHeight + keyMargin) * 3 + spacing2 + (blackKeyHeight + spacing3) * 1,
            (whiteKeyHeight + keyMargin) * 5,
            (whiteKeyHeight + keyMargin) * 3 + spacing2 + (blackKeyHeight + spacing3) * 2,
            (whiteKeyHeight + keyMargin) * 6,
            (whiteKeyHeight + keyMargin) * 7,
        ]
        
        // We start on an a node for key 0. We do some offset magic to make this work out
        let keyOffset = 9
        var yPosition = self.frame.maxY + keyStartSpacing[keyOffset]

        for keyId in 0..<numKeys {
            let keyIdx = (keyId + keyOffset) % 12
            let keyType = switch keyIdx % 12 {
            case 0, 2, 4, 5, 7, 9, 11: PianoKeyType.white
            default: PianoKeyType.black
            }
            let keyColor = switch keyType {
            case .black: keyColorBlack
            case .white: keyColorWhite
            }
            let keyHeight = switch keyType {
            case .black: blackKeyHeight
            case .white: whiteKeyHeight
            }
            let keyWidth = switch keyType {
            case .black: 0.63 * pianoWidth
            case .white: pianoWidth
            }
            
            let key = SKSpriteNode(color: keyColor, size: CGSize(width: keyWidth, height: keyHeight))
            key.zPosition = switch keyType {
            case .black: 4.0
            case .white: 3.0
            }
            
            let keyStart = yPosition - keyStartSpacing[keyIdx % 12]
            let keyEnd = keyStart - keyHeight
            noteLines.append((keyEnd, keyStart)) // Direction reversed because we draw in reverse
            key.position = CGPoint(x: self.frame.minX + pianoBorder1Width + pianoWidth - keyWidth / 2, y: keyStart - keyHeight / 2)
            addChild(key)
            keyToNode.updateValue((keyType, key), forKey: keyId)
            
            if keyIdx % 12 == 11 {
                yPosition -= keyStartSpacing[12]
            }
        }
        
        // Draw piano borders
        let borderColor = UIColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1.0)
        let border1 = SKSpriteNode(color: borderColor, size: CGSize(width: pianoBorder1Width, height: self.frame.height))
        border1.position = CGPoint(x: self.frame.minX + pianoBorder1Width / 2, y: self.frame.midY)
        border1.zPosition = 2.0
        addChild(border1)
        
        let border2 = SKSpriteNode(color: borderColor, size: CGSize(width: pianoBorder2Width, height: self.frame.height))
        border2.position = CGPoint(x: self.frame.minX + pianoBorder1Width + pianoWidth + pianoBorder2Width / 2, y: self.frame.midY)
        border2.zPosition = 2.0
        addChild(border2)
        
        // Draw piano background
        let pianoBackground = SKSpriteNode(color: .black, size: CGSize(width: pianoWidth, height: self.frame.height))
        pianoBackground.position = CGPoint(x: self.frame.minX + pianoBorder1Width + pianoWidth / 2, y: self.frame.midY)
        pianoBackground.zPosition = 2.0
        addChild(pianoBackground)
        
        return noteLines
    }
}
