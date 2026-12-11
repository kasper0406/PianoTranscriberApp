//
//  AudioRenderShim.h
//  PianoTranscriber
//
//  The render entry points of the app's two audio units, in Objective-C so that the audio thread
//  never runs a Swift closure thunk. A render block written as a Swift closure is bridged to the
//  block the host calls through a thunk that retains and releases the closure's context on every
//  call, and that, given a pull-input block, copies it and allocates a Swift closure around it
//  before the render runs. These blocks capture one raw pointer and call plain C functions
//  implemented in Swift (`@_cdecl`, ModelledPiano.swift and OutputLimiter.swift) that take raw
//  pointers only: the render path does no allocation, no reference counting, no Objective-C
//  messaging and takes no lock.
//
//  The Swift units subclass these classes and leave `internalRenderBlock` to them; they set
//  `renderState` once, right after initialisation, before any resources are allocated.
//

#import <AudioToolbox/AudioToolbox.h>
#import <AVFAudio/AVFAudio.h>

NS_ASSUME_NONNULL_BEGIN

/// An audio unit whose render block calls a C render function with `renderState`.
@interface PTRenderShimAudioUnit : AUAudioUnit
/// What the render function receives: the unit's render state. Set once, before the first
/// `allocateRenderResources`; the render block reads it from a cell the block captures.
@property (nonatomic, nullable) void *renderState;
@end

/// The modelled piano's render block: `pt_piano_render(renderState, ...)`.
@interface PTModelledPianoAudioUnitBase : PTRenderShimAudioUnit
@end

/// The output bus's render block: `pt_bus_prepare(renderState, ...)`, the pull of its input,
/// then `pt_bus_process(renderState, ...)`.
@interface PTOutputBusAudioUnitBase : PTRenderShimAudioUnit
@end

/// Sets the calling thread's flush-to-zero mode (denormal results and operands are zero), as the
/// piano engine does on the audio thread; both render blocks call it on entry.
void PTFlushDenormalsToZero(void);

/// The buffers of `list` (there are `list->mNumberBuffers`), for the Swift render functions:
/// Swift's `UnsafeMutableAudioBufferListPointer` calls into the CoreAudio overlay through
/// coroutine accessors, which the render path avoids.
static inline AudioBuffer *PTAudioBuffers(AudioBufferList *list) {
    return list->mBuffers;
}

NS_ASSUME_NONNULL_END
