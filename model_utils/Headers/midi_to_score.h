#ifndef MIDI_TO_SCORE_H
#define MIDI_TO_SCORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Midi-to-Score C ABI v1.
 *
 * Ownership & Lifetime Guarantees:
 * - Opaque handles (`MTS_Engine`, `MTS_Session`, `MTS_Result`, `MTS_Buffer`) are heap-allocated
 *   by Rust and must be freed with their respective `*_destroy` / `mts_buffer_release` functions.
 * - Borrowed strings returned by `mts_engine_last_error`, `mts_session_last_error`, and
 *   `mts_result_last_error` remain valid until the next mutating call on that same handle or
 *   until that handle is destroyed.
 * - Borrowed string from `mts_last_error_message()` is thread-local and remains valid until the
 *   next `mts_*` call on the calling thread.
 * - Borrowed pointers returned by `mts_result_musicxml`, `mts_result_score_json`, and
 *   `mts_result_diagnostics_json` remain valid for the entire lifetime of `MTS_Result` (until
 *   `mts_result_destroy(result)` is called); callers MUST NOT pass them to `mts_string_free`.
 * - Owned strings returned by `mts_result_re_engrave_musicxml`, `mts_result_engrave` (both
 *   outputs), and `mts_result_metre_evidence_json` MUST be freed by the caller via
 *   `mts_string_free(ptr)`.
 * - Borrowed `MTS_TensorView` returned by `mts_buffer_view(buf, &view)` remains valid until
 *   `mts_buffer_release(buf)` is called on that buffer handle.
 * - `MTS_NextAction` returned by `mts_session_next` owns its `request.contract_key`,
 *   `request.inputs`, input tensor names, and one `MTS_Buffer` reference per input tensor; callers
 *   MUST release it via `mts_next_action_release(&action)`. To extend an input buffer's lifetime
 *   beyond `mts_next_action_release` (for example in an `MLMultiArray` deallocator closure), call
 *   `mts_buffer_retain(input.buffer)` first and release that retained handle with
 *   `mts_buffer_release`.
 * - Every `MTS_TensorView.strides[i]` is expressed in **elements** (not bytes), matching Apple's
 *   `MLMultiArray.strides` convention.
 */

#define MTS_ABI_VERSION 1u
#define MTS_MAX_TENSOR_RANK 4u

#define MTS_DTYPE_F32 1u
#define MTS_DTYPE_F64 2u
#define MTS_DTYPE_I32 3u
#define MTS_DTYPE_I64 4u

typedef enum MTS_Status {
    MTS_STATUS_OK = 0,
    MTS_STATUS_INVALID_ARGUMENT = 1,
    MTS_STATUS_CONFIG_ERROR = 2,
    MTS_STATUS_NULL_POINTER = 3,
    MTS_STATUS_STATE_ERROR = 4,
    MTS_STATUS_CANCELLED = 5,
    MTS_STATUS_INTERNAL_PANIC = -1
} MTS_Status;

typedef enum MTS_ModelKind {
    MTS_MODEL_MODEL1 = 1,
    MTS_MODEL_BEAT_METRE = 2,
    MTS_MODEL_MODEL2_PASS1 = 3,
    MTS_MODEL_MODEL2_PASS2 = 4,
    MTS_MODEL_MODEL1_LONG = 5
} MTS_ModelKind;

typedef enum MTS_NextActionKind {
    MTS_ACTION_RUN_MODEL = 1,
    MTS_ACTION_DONE = 2,
    MTS_ACTION_CANCELLED = 3
} MTS_NextActionKind;

/*
 * Lock kinds 1-5 steer beat tracking, metre and rhythm (they change what the engine hears and
 * how bars are laid out). Kinds 6-9 are "notation locks": they only pin how a section is
 * written and never influence rhythm, grid or model inputs. They are honoured by the session's
 * own MusicXML and by every later re-engraving (mts_result_re_engrave_musicxml, folded or not,
 * simplified or not).
 *
 * Notation locks require has_int_value = 1 and has_float_value = 0. time_sec / end_time_sec are
 * recording seconds (not shifted by silence trimming); no end (has_end_time = 0) means "to the end
 * of the piece". A measure is pinned when its start_sec in the score JSON metadata.measure_map
 * lies in [time_sec, end_time_sec); measures beyond the last published measure do not exist, so
 * an open end reaches the last published measure. The pickup shares bar 0 with measure 1, so
 * pinning measure 1 also pins the pickup. The reported start_bar/end_bar are 0-based half-open
 * bars as in key_segments. A lock that covers no measure has no effect (it is reported with
 * "no_bars" in the score JSON metadata.notation_locks). Known limitation: notes the engraver moves
 * across a bar line (grace notes rounded onto the next bar, rolled chords) are spelled with their
 * quantized measure's key, so at a locked key boundary such a note can keep the previous key's
 * spelling. Two locks of the same category (key; clef of the same staff) that
 * overlap in time with different values are rejected (MTS_STATUS_INVALID_ARGUMENT); identical
 * overlapping locks are fine. The ABI version is unchanged (additive).
 *
 *   MTS_LOCK_KEY_MAJOR / MTS_LOCK_KEY_MINOR: int_value = key-signature fifths, -7..=7
 *       (negative = flats). The mode (major/minor) is part of the lock.
 *   MTS_LOCK_CLEF_TREBLE / MTS_LOCK_CLEF_BASS: int_value = staff, 1 (upper) or 2 (lower).
 */
typedef enum MTS_LockKind {
    MTS_LOCK_DOWNBEAT = 1,
    MTS_LOCK_BEAT = 2,
    MTS_LOCK_GROUPING = 3,
    MTS_LOCK_TEMPO_SCALE = 4,
    MTS_LOCK_WRITTEN_TS = 5,
    MTS_LOCK_KEY_MAJOR = 6,
    MTS_LOCK_KEY_MINOR = 7,
    MTS_LOCK_CLEF_TREBLE = 8,
    MTS_LOCK_CLEF_BASS = 9
} MTS_LockKind;

#define MTS_SESSION_MODE_FULL_SCORE 0u
#define MTS_SESSION_MODE_GRID_ONLY 1u

#define MTS_SIMPLIFY_NONE 0u
#define MTS_SIMPLIFY_CLEAN 1u
#define MTS_SIMPLIFY_EASY 2u

#define MTS_BEAT_METRE_AUTO 0u
#define MTS_BEAT_METRE_DISABLED 1u
#define MTS_BEAT_METRE_ENABLED 2u

typedef struct MTS_Engine MTS_Engine;
typedef struct MTS_Session MTS_Session;
typedef struct MTS_Result MTS_Result;
typedef struct MTS_Buffer MTS_Buffer;

typedef struct MTS_TensorView {
    const void *data;
    uint64_t byte_length;
    uint32_t dtype;
    uint32_t rank;
    uint64_t shape[4];
    uint64_t strides[4];
} MTS_TensorView;

typedef struct MTS_InputTensor {
    const char *name;
    MTS_TensorView view;
    MTS_Buffer *buffer;
} MTS_InputTensor;

typedef struct MTS_NamedTensorView {
    const char *name;
    MTS_TensorView view;
} MTS_NamedTensorView;

typedef struct MTS_ModelRequest {
    uint64_t request_id;
    uint32_t model;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t feature_dim;
    uint32_t input_count;
    uint32_t _reserved;
    const char *contract_key;
    const MTS_InputTensor *inputs;
} MTS_ModelRequest;

typedef struct MTS_NextAction {
    uint32_t kind;
    uint32_t _reserved;
    MTS_ModelRequest request;
    void *_internal;
} MTS_NextAction;

typedef struct MTS_NoteEvent {
    double onset_sec;
    double offset_sec;
    int32_t pitch;
    int32_t velocity;
    const char *note_id;
} MTS_NoteEvent;

typedef struct MTS_PedalInterval {
    double onset_sec;
    double offset_sec;
    double value;
} MTS_PedalInterval;

typedef struct MTS_UserLock {
    uint32_t kind;
    uint8_t has_end_time;
    uint8_t has_int_value;
    uint8_t has_float_value;
    uint8_t _reserved;
    double time_sec;
    double end_time_sec;
    int32_t int_value;
    int32_t _pad;
    double float_value;
} MTS_UserLock;

typedef struct MTS_SessionOptions {
    uint32_t mode;
    uint32_t topk_rerank;
    double offset_semantics;
    uint8_t trim_silence;
    uint8_t engrave_musicxml;
    uint8_t simplify_mode;
    uint8_t has_beat_metre;
    uint32_t model1_batch_size;
    uint32_t beat_metre_batch_size;
    uint32_t model2_batch_size;
    const char *title;
    const char *composer;
} MTS_SessionOptions;

/* Version & thread-local init error */
uint32_t mts_abi_version(void);
const char *mts_last_error_message(void);

/* Engine lifecycle */
int32_t mts_engine_create(const char *config_json, MTS_Engine **out_engine);
uint32_t mts_engine_schema_version(const MTS_Engine *engine);
const char *mts_engine_last_error(const MTS_Engine *engine);
void mts_engine_destroy(MTS_Engine *engine);

/* Session lifecycle */
int32_t mts_session_options_default(MTS_SessionOptions *out_options);
int32_t mts_session_from_events(
    const MTS_Engine *engine,
    const MTS_NoteEvent *notes,
    uint32_t note_count,
    const MTS_PedalInterval *pedals,
    uint32_t pedal_count,
    const MTS_UserLock *locks,
    uint32_t lock_count,
    const MTS_SessionOptions *options,
    MTS_Session **out_session
);
int32_t mts_session_next(MTS_Session *session, MTS_NextAction *out_action);
void mts_next_action_release(MTS_NextAction *action);
int32_t mts_session_submit(
    MTS_Session *session,
    uint64_t request_id,
    const MTS_NamedTensorView *outputs,
    uint32_t output_count
);
int32_t mts_session_cancel(MTS_Session *session);
int32_t mts_session_take_result(MTS_Session *session, MTS_Result **out_result);
const char *mts_session_last_error(const MTS_Session *session);
void mts_session_destroy(MTS_Session *session);

/* Result inspection & zero-model re-engraving */
int32_t mts_result_musicxml(const MTS_Result *result, const char **out_utf8, uint64_t *out_len);
int32_t mts_result_score_json(const MTS_Result *result, const char **out_utf8, uint64_t *out_len);
int32_t mts_result_diagnostics_json(
    const MTS_Result *result,
    const char **out_utf8,
    uint64_t *out_len
);
/*
 * Re-engrave options (`options_json`): NULL, "" or a JSON object. Every key is optional; an
 * unknown or repeated key is rejected with MTS_STATUS_INVALID_ARGUMENT.
 *
 *   "simplify":         "clean" | "easy" | "none"   reading-level simplification (default none)
 *   "max_bar_vel_diff": number >= 0                 a passage is not folded into a repeat if
 *                                                    a bar's velocity statistics differ between
 *                                                    the two passes by this much or more
 *                                                    (default 28; 0 prevents folding bars with
 *                                                    notes)
 *   "title", "composer": string                     replace the score's title / composer
 *   "detect_repeats":   bool (default true)         false: no repeat folding at all; every bar
 *                                                    is printed as played (the same document a
 *                                                    `repeat_config` no passage qualifies for
 *                                                    gives). Cannot be combined with
 *                                                    "repeat_config".
 *   "repeat_config":    object, any subset of       repeat detection thresholds; given keys
 *        min_bars (int, default 4), max_volta_bars (2), min_mean_notes_per_bar (2.0),
 *        min_total_notes_per_pass (16), coarse_cosine_thresh (0.85),
 *        pitch_onset_f1_thresh (0.90), pitch_f1_thresh (0.92), min_bar_pitch_f1_thresh (0.75),
 *        per_staff_f1_thresh (0.88), volta_distinct_f1_max (0.70)
 *                                                    override the defaults; giving it always
 *                                                    re-runs detection
 *   "ottava_config":    object, any subset of the engine's ottava settings (min_notes,
 *        min_quarters, treble_min_pitch, treble_high_median, treble_high_peak, bass_max_pitch,
 *        bass_low_median, bass_low_trough, switch_cost, neural_weight, ...), applied on top of
 *        the session's; the six pitch settings must be MIDI pitches 0..=127
 *   "arpeggio_config":  object, any subset of the rolled-chord detector settings (min_notes,
 *        min_step_sec, max_step_sec, max_span_sec, ...)
 *   "simplify_config":  object, any subset of the simplification settings of its "mode"
 *        (or of "simplify", default "clean"): drop_ghost_notes, cap_chords,
 *        max_rh_chord_notes, max_lh_chord_notes, max_hand_span_semitones,
 *        max_voices_per_staff (at most 64), ...
 *   "include_notes":    bool (default false)        `mts_result_engrave` only: add the
 *                                                    per-note rows to the layout JSON
 *
 * Keys inside the nested objects must be fields of that settings structure (unknown keys are
 * rejected); see the Rust `RepeatConfig`, `OttavaConfig`, `RolledChordConfig` and
 * `SimplifyConfig` for the full lists.
 */
int32_t mts_result_re_engrave_musicxml(
    MTS_Result *result,
    const char *options_json,
    char **out_utf8,
    uint64_t *out_len
);
/* Evidence for the metre of recording time [start_sec, end_sec) (half-open; the same clock as the
   input note events): written time signatures and pulse groupings ranked by mean posterior
   (probability descending, ties by id ascending, all classes listed). Owned JSON; free with
   mts_string_free.
     {"schema_version":1,"source":"beat_metre","start_sec":12.0,"end_sec":40.5,
      "sample_count":64,"sample_unit":"beat",
      "written_ts":[{"id":1,"label":"3/4","probability":0.71},{"id":3,"label":"6/8",
                     "probability":0.22},...],
      "pulse_grouping":[{"id":1,"label":"3-sim","probability":0.69},...]}
   source "beat_metre": per-beat posteriors of the final BeatMetre run, averaged over the beats
   whose time lies in the range (sample_unit "beat"); a bound within 1 microsecond of a sample's
   time counts as that time, so bounds taken from grid beat times select exactly those beats. If the result has no BeatMetre outputs, falls
   back to source "model1": Model 1's 25 Hz written-TS / grouping logits, softmaxed per token and
   averaged over the tokens in the range (sample_unit "token_25hz"). A range without samples
   yields sample_count 0 and empty lists (MTS_STATUS_OK). Non-finite start/end or end <= start
   returns MTS_STATUS_INVALID_ARGUMENT, as do non-finite or malformed model outputs in the selected
   samples; a result with neither source returns MTS_STATUS_STATE_ERROR. *out_json is NULL and *out_len 0 on failure; out_len may be NULL. */
int32_t mts_result_metre_evidence_json(
    MTS_Result *result,
    double start_sec,
    double end_sec,
    char **out_json,
    uint64_t *out_len
);
/*
 * Engrave like `mts_result_re_engrave_musicxml` (same options, same MusicXML bytes) and also
 * return a layout JSON describing this engraving (schema_version 1): `divisions`, `folded`,
 * `printed_measures` (number as printed, implicit pickup flag, time signature, the clef in force
 * on each staff, source measure, and every pass with its recording times), `measure_map`,
 * `repeat_map`, and with `include_notes` a `notes` array: every written note in document order
 * with measure, staff, voice, onset/duration in divisions, pitch and spelling, grace/chord/tie
 * flags, and the index (in the score JSON's notes) and id of the score note it was written
 * from. Both outputs are owned (free each with `mts_string_free`); on failure both are NULL and
 * lengths 0. `out_musicxml` and `out_layout_json` are required, the length pointers may be
 * NULL, and every output location given must be distinct (no shared or overlapping storage).
 */
int32_t mts_result_engrave(
    MTS_Result *result,
    const char *options_json,
    char **out_musicxml,
    uint64_t *out_musicxml_len,
    char **out_layout_json,
    uint64_t *out_layout_len
);
const char *mts_result_last_error(const MTS_Result *result);
void mts_result_destroy(MTS_Result *result);

/* Buffer & string memory management */
int32_t mts_buffer_alloc_f32(uint32_t rank, const uint64_t *shape, MTS_Buffer **out_buf);
MTS_Buffer *mts_buffer_retain(const MTS_Buffer *buf);
int32_t mts_buffer_view(const MTS_Buffer *buf, MTS_TensorView *out_view);
void *mts_buffer_data_mut(MTS_Buffer *buf);
void mts_buffer_release(MTS_Buffer *buf);
void mts_string_free(char *utf8_str);

#ifdef __cplusplus
}
#endif

#endif /* MIDI_TO_SCORE_H */
