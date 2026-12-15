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
 * - Owned strings returned by `mts_result_re_engrave_musicxml` MUST be freed by the caller via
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
    MTS_MODEL_MODEL2_PASS2 = 4
} MTS_ModelKind;

typedef enum MTS_NextActionKind {
    MTS_ACTION_RUN_MODEL = 1,
    MTS_ACTION_DONE = 2,
    MTS_ACTION_CANCELLED = 3
} MTS_NextActionKind;

typedef enum MTS_LockKind {
    MTS_LOCK_DOWNBEAT = 1,
    MTS_LOCK_BEAT = 2,
    MTS_LOCK_GROUPING = 3,
    MTS_LOCK_TEMPO_SCALE = 4,
    MTS_LOCK_WRITTEN_TS = 5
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
int32_t mts_result_re_engrave_musicxml(
    MTS_Result *result,
    const char *options_json,
    char **out_utf8,
    uint64_t *out_len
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
