#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * Number of piano keys (A0 = MIDI 21 .. C8 = MIDI 108).
 */
#define NUM_PIANO_KEYS 88

#define MIDI_KEY_MIN 21

#define MIDI_KEY_MAX 108

#define SUSTAIN_PEDAL_CC 64

/**
 * Sustain pedal channels: [pedal_onset, pedal_offset, pedal_frame].
 */
#define NUM_PEDAL_CHANNELS 3

/**
 * Packed channel offsets matching `labels.py`.
 */
#define ONSET_OFFSET 0

#define OFFSET_OFFSET NUM_PIANO_KEYS

#define FRAME_OFFSET (2 * NUM_PIANO_KEYS)

#define VELOCITY_OFFSET (3 * NUM_PIANO_KEYS)

#define PEDAL_OFFSET (4 * NUM_PIANO_KEYS)

#define PEDAL_MASK_INDEX (PEDAL_OFFSET + NUM_PEDAL_CHANNELS)

#define VELOCITY_MASK_OFFSET (PEDAL_MASK_INDEX + 1)

/**
 * Model prediction width: 4 * 88 + 3 = 355 (unchanged).
 */
#define PACKED_HEAD_DIM PEDAL_MASK_INDEX

/**
 * Training target width: 356 + 88 (attack-only velocity_mask) = 444.
 */
#define PACKED_TARGET_DIM (VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS)

/**
 * Kong et al. (2021) triangular regression radius (50 ms -> J=5 @ 10 ms, J=2.5 @ 20 ms).
 */
#define DEFAULT_ONSET_RADIUS_SECS 0.05

#define DEFAULT_OFFSET_RADIUS_SECS 0.05

#define DEFAULT_PEDAL_RADIUS_SECS 0.05

/**
 * Current C FFI ABI version implemented by `modelutil`.
 */
#define MODELUTIL_API_VERSION 3

/**
 * C ABI velocity readout mode: read velocity directly at the onset peak frame (`vel[t]`).
 */
#define VELOCITY_READOUT_PEAK 0

/**
 * C ABI velocity readout mode: frame-weighted mean over `[t, min(t+2, end_frame - 1)]`.
 */
#define VELOCITY_READOUT_ATTACK_WINDOW 1

typedef struct MidiEvent {
  uint64_t attack_time;
  uint8_t note;
  uint64_t duration;
  /**
   * Decoded MIDI velocity in 1..=127 (no longer hardcoded to 7).
   */
  uint8_t velocity;
} MidiEvent;

typedef struct PedalEvent {
  uint64_t onset_frame;
  uint64_t offset_frame;
} PedalEvent;

typedef struct TranscriptionResult {
  struct MidiEvent *notes_ptr;
  uintptr_t notes_length;
  uintptr_t _notes_capacity;
  struct PedalEvent *pedals_ptr;
  uintptr_t pedals_length;
  uintptr_t _pedals_capacity;
} TranscriptionResult;

typedef struct MLMultiArrayWrapper_3 {
  uint64_t strides[3];
  uint64_t dims[3];
  const uint8_t *data;
} MLMultiArrayWrapper_3;

typedef struct MLMultiArrayWrapper_3 MLMultiArrayWrapper3;

typedef struct MidiEventList {
  struct MidiEvent *ptr;
  uintptr_t length;
  uintptr_t _capacity;
} MidiEventList;

typedef struct CDecodeConfig {
  float onset_threshold;
  float offset_threshold;
  float frame_threshold;
  float pedal_onset_threshold;
  float pedal_offset_threshold;
  float pedal_frame_threshold;
  uint32_t min_gap_frames;
  /**
   * `0` = `VELOCITY_READOUT_PEAK`, `1` = `VELOCITY_READOUT_ATTACK_WINDOW`.
   */
  uint32_t velocity_readout_mode;
  /**
   * Sustain-pedal extension frame threshold in `(0.0, 1.0)`; `<= 0.0` disables pedal extension.
   */
  float pedal_extend_threshold;
  /**
   * Optional valid stitched frame count for tail trimming; `0` disables trimming.
   */
  uint64_t valid_frames;
} CDecodeConfig;

typedef struct TimedMidiEvent {
  float onset_sec;
  float offset_sec;
  /**
   * Piano key index in 0..88 (MIDI note = key + 21).
   */
  uint8_t key;
  /**
   * Decoded MIDI velocity in 1..=127.
   */
  uint8_t velocity;
} TimedMidiEvent;

typedef struct TimedPedalEvent {
  float onset_sec;
  float offset_sec;
} TimedPedalEvent;

typedef struct TranscriptionResultV3 {
  struct TimedMidiEvent *notes_ptr;
  uintptr_t notes_length;
  uintptr_t _notes_capacity;
  struct TimedPedalEvent *pedals_ptr;
  uintptr_t pedals_length;
  uintptr_t _pedals_capacity;
} TranscriptionResultV3;

/**
 * Return the C FFI ABI version implemented by this library (`3` for configurable v3 + v2 compat).
 */
uint32_t modelutil_api_version(void);

/**
 * Decode factored 5-head CoreML outputs (`onset`, `offset`, `frame`, `velocity`, `pedal`),
 * each of shape `(num_windows, frames_per_window, C)` in `f16` (`C = 88` for key heads,
 * `C = 3` for sustain pedal `[onset, offset, frame]`).
 *
 * The caller must release the returned pointer with `free_transcription_result`.
 */
struct TranscriptionResult *extract_factored_midi_events(MLMultiArrayWrapper3 onset,
                                                         MLMultiArrayWrapper3 offset,
                                                         MLMultiArrayWrapper3 frame,
                                                         MLMultiArrayWrapper3 velocity,
                                                         MLMultiArrayWrapper3 pedal,
                                                         double overlap,
                                                         double duration_per_frame);

void free_transcription_result(struct TranscriptionResult *ptr);

/**
 * Backward-compatible single-tensor C entrypoint accepting packed factored outputs
 * of shape `(num_windows, frames_per_window, 355)` (or `>= 352`) in `f16`.
 *
 * New iOS callers should prefer `extract_factored_midi_events` to also receive sustain pedal events.
 */
struct MidiEventList *extract_midi_events(MLMultiArrayWrapper3 data,
                                          double overlap,
                                          double duration_per_frame);

void free_midi_events(struct MidiEventList *ptr);

/**
 * Return a `CDecodeConfig` initialized with backward-compatible default decoder settings.
 */
struct CDecodeConfig default_decode_config_v3(void);

/**
 * C API v3 entrypoint: decode factored 5-head CoreML outputs with configurable thresholds,
 * gap hysteresis, velocity readout, optional sustain-pedal extension, and valid-frame tail
 * trimming, returning fractional-second `TimedMidiEvent` and `TimedPedalEvent` lists.
 *
 * Pass `config = NULL` to use default decoder settings without tail trimming.
 *
 * # Ownership Contract
 * The caller owns the returned `TranscriptionResultV3` pointer and must release it at most once
 * by passing the unmodified original pointer to `free_transcription_result_v3` without mutating
 * its pointer/length/capacity ownership fields.
 */
struct TranscriptionResultV3 *extract_factored_midi_events_v3(MLMultiArrayWrapper3 onset,
                                                              MLMultiArrayWrapper3 offset,
                                                              MLMultiArrayWrapper3 frame,
                                                              MLMultiArrayWrapper3 velocity,
                                                              MLMultiArrayWrapper3 pedal,
                                                              double overlap,
                                                              double duration_per_frame,
                                                              const struct CDecodeConfig *config);

/**
 * Release a `TranscriptionResultV3` returned by `extract_factored_midi_events_v3`.
 *
 * # C Ownership Contract
 * - Pass `NULL` (no-op) or the exact pointer returned by `extract_factored_midi_events_v3`.
 * - Pass each non-null pointer at most once (double-free is undefined behavior).
 * - Do not mutate `notes_ptr`, `notes_length`, `_notes_capacity`, `pedals_ptr`,
 *   `pedals_length`, or `_pedals_capacity` before freeing.
 */
void free_transcription_result_v3(struct TranscriptionResultV3 *ptr);
