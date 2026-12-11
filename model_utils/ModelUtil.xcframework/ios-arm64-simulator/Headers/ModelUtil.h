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

#define KEY_OFFSET_OFFSET (VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS)

#define KEY_FRAME_OFFSET (KEY_OFFSET_OFFSET + NUM_PIANO_KEYS)

/**
 * Model prediction width: 4 * 88 + 3 = 355 (unchanged).
 */
#define PACKED_HEAD_DIM PEDAL_MASK_INDEX

/**
 * Training target width: 356 + 88 (attack-only velocity_mask) = 444.
 */
#define PACKED_TARGET_DIM (VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS)

/**
 * Extended training target width with auxiliary raw finger-release targets: 444 + 88 (key_offset) + 88 (key_frame) = 620.
 */
#define PACKED_TARGET_WITH_KEY_RELEASE_DIM (KEY_FRAME_OFFSET + NUM_PIANO_KEYS)

/**
 * Kong et al. (2021) triangular regression radius (50 ms -> J=5 @ 10 ms, J=2.5 @ 20 ms).
 */
#define DEFAULT_ONSET_RADIUS_SECS 0.05

#define DEFAULT_OFFSET_RADIUS_SECS 0.05

#define DEFAULT_PEDAL_RADIUS_SECS 0.05

/**
 * Guard window (in frames) preventing notes started before a pedal hold from being
 * erroneously dragged into a new pedal interval across a legato re-pedal boundary or
 * small onset/offset jitter on a detached note released right as a pedal goes down
 * (1.0 frame = 20 ms at 50 fps). Notes with `onset < ped.onset` whose offset lands within
 * `[ped.onset, ped.onset + REPEDAL_GUARD_FRAMES]` are not extended into `ped`; notes that
 * ring further inside `ped` (legitimate syncopated pedaling) or start at/after `ped.onset`
 * are still extended.
 */
#define REPEDAL_GUARD_FRAMES 1.0

/**
 * Maximum allowed value for frame-count decoder parameters (`min_gap_frames`,
 * `offset_confirm_frames`), matching C ABI `u32` and Python validation.
 */
#define MAX_DECODE_FRAME_WINDOW (uintptr_t)UINT32_MAX

/**
 * Current C FFI ABI version implemented by `modelutil`.
 */
#define MODELUTIL_API_VERSION 4

/**
 * C ABI velocity readout mode: read velocity directly at the onset peak frame (`vel[t]`).
 */
#define VELOCITY_READOUT_PEAK 0

/**
 * C ABI velocity readout mode: frame-weighted mean over `[t, min(t+2, end_frame - 1)]`.
 */
#define VELOCITY_READOUT_ATTACK_WINDOW 1

/**
 * Configurable v4 decoder parameters using exact `f64` thresholds matching Python/PyO3.
 */
typedef struct CDecodeConfigV4 {
  double onset_threshold;
  double offset_threshold;
  double frame_threshold;
  double pedal_onset_threshold;
  double pedal_offset_threshold;
  double pedal_frame_threshold;
  /**
   * Sustain-pedal extension frame threshold in `(0.0, 1.0)`; `<= 0.0` disables pedal extension.
   */
  double pedal_extend_threshold;
  /**
   * Offset-confirmation frame threshold in `(0.0, 1.0)`; `<= 0.0` disables offset hysteresis.
   */
  double offset_confirm_frame_threshold;
  /**
   * Optional valid stitched frame count for tail trimming; `0` disables trimming.
   */
  uint64_t valid_frames;
  uint32_t min_gap_frames;
  /**
   * `0` = `VELOCITY_READOUT_PEAK`, `1` = `VELOCITY_READOUT_ATTACK_WINDOW`.
   */
  uint32_t velocity_readout_mode;
  /**
   * Lookahead frames after an offset peak to confirm sustained frame activity; `0` disables hysteresis.
   */
  uint32_t offset_confirm_frames;
} CDecodeConfigV4;

typedef struct TimedMidiEventV4 {
  double onset_sec;
  double offset_sec;
  /**
   * Piano key index in 0..88 (MIDI note = key + 21).
   */
  uint8_t key;
  /**
   * Decoded MIDI velocity in 1..=127.
   */
  uint8_t velocity;
} TimedMidiEventV4;

typedef struct TimedPedalEventV4 {
  double onset_sec;
  double offset_sec;
} TimedPedalEventV4;

typedef struct TranscriptionResultV4 {
  struct TimedMidiEventV4 *notes_ptr;
  uintptr_t notes_length;
  uintptr_t _notes_capacity;
  struct TimedPedalEventV4 *pedals_ptr;
  uintptr_t pedals_length;
  uintptr_t _pedals_capacity;
} TranscriptionResultV4;

/**
 * Non-owning descriptor for a 3D CoreML `MLMultiArray` buffer of `f16` elements.
 *
 * # C Buffer Contract
 * - `dims` are element counts `[num_windows, frames_per_window, channels]`.
 * - `strides` are non-negative element strides (NOT byte strides) for each axis.
 * - Whenever all `dims[i] > 0`, `data` must be non-null, aligned to `alignof(uint16_t)` (2 bytes),
 *   and valid for immutable reads across the entire addressed element span
 *   `0..=(sum_i (dims[i] - 1) * strides[i])` for the full duration of the FFI call.
 */
typedef struct MLMultiArrayWrapper3 {
  uint64_t strides[3];
  uint64_t dims[3];
  const uint8_t *data;
} MLMultiArrayWrapper3;

/**
 * Return the C FFI ABI version implemented by this library (`4`).
 */
uint32_t modelutil_api_version(void);

/**
 * Return a `CDecodeConfigV4` initialized with the unified default decoder settings.
 */
struct CDecodeConfigV4 default_decode_config_v4(void);

/**
 * C API v4 entrypoint: decode factored 5-head CoreML outputs (`onset`, `offset`, `frame`,
 * `velocity`, `pedal`), each of shape `(num_windows, frames_per_window, C)` in `f16`
 * (`C = 88` for key heads, `C = 3` for sustain pedal `[onset, offset, frame]`, or
 * `pedal.data == NULL` when omitted).
 *
 * Pass `config = NULL` to use `default_decode_config_v4()` without tail trimming.
 *
 * # Safety & C Ownership Contract
 * - All non-empty `MLMultiArrayWrapper3` buffers must satisfy the `MLMultiArrayWrapper3` buffer
 *   validity contract for the duration of this call.
 * - If `config` is non-null, it must be aligned and point to a valid `CDecodeConfigV4`.
 * - The caller owns the returned `TranscriptionResultV4` pointer and must release it at most once
 *   by passing the unmodified original pointer to `free_transcription_result_v4` without mutating
 *   its pointer/length/capacity ownership fields.
 */
struct TranscriptionResultV4 *extract_factored_midi_events_v4(struct MLMultiArrayWrapper3 onset,
                                                              struct MLMultiArrayWrapper3 offset,
                                                              struct MLMultiArrayWrapper3 frame,
                                                              struct MLMultiArrayWrapper3 velocity,
                                                              struct MLMultiArrayWrapper3 pedal,
                                                              double overlap,
                                                              double duration_per_frame,
                                                              const struct CDecodeConfigV4 *config);

/**
 * Release a `TranscriptionResultV4` returned by `extract_factored_midi_events_v4`.
 *
 * # Safety & C Ownership Contract
 * - Pass `NULL` (no-op) or the exact pointer returned by `extract_factored_midi_events_v4`.
 * - Pass each non-null pointer at most once (double-free is undefined behavior).
 * - Do not mutate `notes_ptr`, `notes_length`, `_notes_capacity`, `pedals_ptr`,
 *   `pedals_length`, or `_pedals_capacity` before freeing.
 */
void free_transcription_result_v4(struct TranscriptionResultV4 *ptr);
