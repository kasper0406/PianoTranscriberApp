//
//  AudioRenderShim.m
//  PianoTranscriber
//
//  See AudioRenderShim.h. Everything a block below does on the audio thread: set flush-to-zero,
//  read the captured cell, read the clock, call the host's pull block (a C call through the
//  block's invoke pointer), and call the Swift render functions.
//

#import "AudioRenderShim.h"
#include <mach/mach_time.h>
#include <stdlib.h>

// Implemented in Swift with `@_cdecl`; plain C calling convention, raw pointers only.

/// ModelledPiano.swift: renders `frames` frames of the piano with the buffer's MIDI.
extern AUAudioUnitStatus pt_piano_render(void *state, const AudioTimeStamp *timestamp, AUAudioFrameCount frames,
                                         AudioBufferList *output, const AURenderEvent *_Nullable events);
/// OutputLimiter.swift: takes the transport's requests for this buffer and returns the buffer
/// list to pull the input into, or NULL with `status` set.
extern AudioBufferList *_Nullable pt_bus_prepare(void *state, AUAudioFrameCount frames, uint64_t hostTime, AUAudioUnitStatus *status);
/// OutputLimiter.swift: limits the pulled `input` into `output`; `startTicks` is when the render began.
extern AUAudioUnitStatus pt_bus_process(void *state, AUAudioFrameCount frames, AudioBufferList *input,
                                        AudioBufferList *output, uint64_t startTicks);

void PTFlushDenormalsToZero(void) {
#if defined(__aarch64__)
    uint64_t fpcr = __builtin_arm_rsr64("fpcr");
    const uint64_t flushToZero = 1ull << 24;
    if (!(fpcr & flushToZero)) {
        __builtin_arm_wsr64("fpcr", fpcr | flushToZero);
    }
#endif
}

@implementation PTRenderShimAudioUnit {
@protected
    /// Holds `renderState`; the render block captures the cell, not the unit.
    void **_stateCell;
}

- (nullable instancetype)initWithComponentDescription:(AudioComponentDescription)componentDescription
                                              options:(AudioComponentInstantiationOptions)options
                                                error:(NSError **)outError {
    void **cell = calloc(1, sizeof(void *));
    if (cell == NULL) {
        return nil;
    }
    self = [super initWithComponentDescription:componentDescription options:options error:outError];
    if (self == nil) {
        free(cell);
        return nil;
    }
    _stateCell = cell;
    return self;
}

- (void)dealloc {
    free(_stateCell);
}

- (nullable void *)renderState {
    return *_stateCell;
}

- (void)setRenderState:(nullable void *)renderState {
    *_stateCell = renderState;
}

@end

@implementation PTModelledPianoAudioUnitBase

- (AUInternalRenderBlock)internalRenderBlock {
    void **cell = _stateCell;
    return ^AUAudioUnitStatus(AudioUnitRenderActionFlags *actionFlags, const AudioTimeStamp *timestamp,
                              AUAudioFrameCount frameCount, NSInteger outputBusNumber, AudioBufferList *outputData,
                              const AURenderEvent *realtimeEventListHead, AURenderPullInputBlock pullInputBlock) {
        PTFlushDenormalsToZero();
        void *state = *cell;
        if (state == NULL) {
            return kAudioUnitErr_Uninitialized;
        }
        return pt_piano_render(state, timestamp, frameCount, outputData, realtimeEventListHead);
    };
}

@end

@implementation PTOutputBusAudioUnitBase

- (AUInternalRenderBlock)internalRenderBlock {
    void **cell = _stateCell;
    return ^AUAudioUnitStatus(AudioUnitRenderActionFlags *actionFlags, const AudioTimeStamp *timestamp,
                              AUAudioFrameCount frameCount, NSInteger outputBusNumber, AudioBufferList *outputData,
                              const AURenderEvent *realtimeEventListHead,
                              __unsafe_unretained AURenderPullInputBlock pullInputBlock) {
        // The pull block is the host's, alive for the call: unretained, so that ARC does not
        // retain and release it on the audio thread.
        // From here to the end of `pt_bus_process` is the whole graph's render: the pull renders
        // the mixer, and with it the piano and the original audio.
        uint64_t start = mach_absolute_time();
        PTFlushDenormalsToZero();
        void *state = *cell;
        if (state == NULL) {
            return kAudioUnitErr_Uninitialized;
        }
        if (pullInputBlock == nil) {
            return kAudioUnitErr_NoConnection;
        }
        AUAudioUnitStatus status = noErr;
        uint64_t hostTime = (timestamp->mFlags & kAudioTimeStampHostTimeValid) ? timestamp->mHostTime : 0;
        AudioBufferList *input = pt_bus_prepare(state, frameCount, hostTime, &status);
        if (input == NULL) {
            return status;
        }
        AudioUnitRenderActionFlags pullFlags = 0;
        status = pullInputBlock(&pullFlags, timestamp, frameCount, 0, input);
        if (status != noErr) {
            return status;
        }
        return pt_bus_process(state, frameCount, input, outputData, start);
    };
}

@end
