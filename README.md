# Piano Transcriber

Piano Transcriber is an iOS app that listens to piano music and writes down the notes. Record a snippet with the microphone or import an audio file, and the app turns it into MIDI: which keys were played, when, how hard, and where the sustain pedal was down.

Everything runs on the device. Nothing is sent to a server.

**[Download Piano Transcriber on the App Store](https://apps.apple.com/app/id6504340213)**

<p align="center">
  <img src="screenshots/demo.gif" alt="Importing a recording, transcribing it, and playing it back in the three piano roll designs" width="30%" />
  <img src="screenshots/library.png" alt="Library of transcriptions" width="30%" />
  <img src="screenshots/recording.png" alt="Recording screen" width="30%" />
</p>

## Features

- **Record or import.** Record directly in the app, pick an audio file, drop one or more on the app, or open one from another app such as Files or Voice Memos. Recordings and imports can be up to 20 minutes long; a recording stops by itself at 20 minutes and is transcribed up to there.
- **Notes, velocity and pedal.** Each note has its timing and velocity, and sustain pedal presses are transcribed too. A note ends when its key comes up; where the pedal keeps it sounding, the piano roll draws a faint tail and playback and the MIDI export sustain it with the pedal.
- **Three piano roll designs**, switchable while the music plays:
  - **Waterfall** — notes fall onto a keyboard, bass on the left and treble on the right.
  - **Editor** — a horizontal roll with a time ruler, velocity and pedal lanes, and an overview of the whole piece.
  - **Ribbon** — each note drawn as its sound: thick at the attack, thinning as it decays, over a wash while the pedal is held.
- **Listen back** to the transcription, the original recording, or a mix of both, in sync with the roll.
- **Keyboard and trackpad.** On an iPad with a keyboard, or on an Apple silicon Mac: ⌘O imports, ⌘R records and stops, ⌘F searches; in a transcription, space plays and pauses, ← and → skip five seconds, ⌘← goes back to the start, ⌘1 to ⌘3 choose the roll and ⌘4 shows the sheet music. A trackpad or mouse wheel scrolls the roll.
- **Library.** Transcriptions are saved on the device and can be renamed, searched and deleted.
- **Export MIDI** through the share sheet.
- Portrait and landscape, light and dark, on iPhone and iPad.

<p align="center">
  <img src="screenshots/waterfall.png" alt="Waterfall piano roll" width="30%" />
  <img src="screenshots/editor.png" alt="Editor piano roll" width="30%" />
  <img src="screenshots/ribbon.png" alt="Ribbon piano roll" width="30%" />
</p>

<p align="center">
  <img src="screenshots/landscape.png" alt="Waterfall piano roll in landscape" width="80%" />
</p>

In the piano rolls, brightness shows velocity. The two hues are a guess at left and right hand based on pitch; the model does not output hands.

## The model

The model powering Piano Transcriber is developed in [audio-to-midi](https://github.com/kasper0406/audio-to-midi). It is trained on piano only, so other instruments are not expected to work well. The app bundles a CoreML export of that model (`PianoTranscriber/Resources/Audio2Midi.mlpackage`), currently release [v0.7.0](https://github.com/kasper0406/audio-to-midi/releases/tag/v0.7.0): 4.4M parameters (10 dual-axis layers), a stereo front end that listens to the left and right channels separately, and 5 s windows of 16 kHz audio in, 50 frames per second out.

Besides note onsets, velocities and the sustain pedal, the model (since v0.5.0) predicts when each key physically comes up (its finger-release heads, `key_offset` and `key_frame`), apart from how long the note keeps ringing under the pedal. The app decodes those, with the release's calibrated finger-release settings, unchanged since v0.5.0 (onset 0.40, key release 0.15, key held 0.30, a one-frame minimum gap, no offset confirmation and no pedal extension of notes), the same heads and settings as `infer.py --finger-release --emit-pedal-cc`. On the test fixture the app finds the same notes as the Python pipeline; CoreML's 16-bit arithmetic can move the end of a note that is on the edge of a threshold by a few 20 ms frames, and drop a borderline pedal press. Notes therefore end at the key release, and the sustain pedal, played and exported as MIDI CC64, keeps them sounding. Transcriptions saved by earlier versions, whose note lengths already include the ringing under the pedal, are kept, shown and played as they were.

Turning the model's output into notes is done by a small Rust library from the same project, [rust-plugins](https://github.com/kasper0406/audio-to-midi/tree/main/rust-plugins) (C ABI v4). A prebuilt static build is checked in under `model_utils/` as `ModelUtil.xcframework`, built from tag v0.5.0; later versions change only its training-data code, not the decoder or the C ABI, so it was not rebuilt. To change that logic, rebuild it with `build-ios-lib.sh` in `rust-plugins` and replace the framework's libraries and the headers.

To update the model, export the release checkpoint with the model repository's own `export.py` (it needs `stablehlo-coreml` and `coremltools`) and replace `Audio2Midi.mlpackage`. The bundled package is the v0.7.0 checkpoint exported with the repository at `791f654`, whose exporter keeps the network's 16-bit arithmetic from overflowing in the layer norms and checks the result against JAX; the release tag's exporter does neither:

```bash
python export.py --checkpoint ./audio_to_midi_checkpoints --output Audio2Midi.mlpackage --no-plot
```

The model computes in FP16 and the app runs it on the GPU (`.cpuAndGPU`), with no CPU fallback: Core ML's CPU kernels compute the v0.7.0 FP16 graph wrongly (NaN after the first attention, wrong outputs after the GEGLU blocks; the same package is correct on the GPU and the Neural Engine). iOS refuses the GPU to an app in the background: a transcription then waits until the app is in front again and goes on where it was. A prediction that fails, or is empty or not finite, in the foreground is tried once more, then fails the transcription. The screen stays on while a transcription runs. The simulator cannot compute the model either (its GPU returns empty predictions), so transcription fails there and the tests that need the model's output run on a device only.

The parity tests in `TranscriptionPipelineTests` run the app's CoreML model and Rust decoder on `PianoTranscriberTests/Fixtures/fixture.wav` and compare the notes and pedal with reference events from the Python pipeline (`reference_events.json`, and `reference_events_mono.json` for the mono sum); regenerate those with the new model when it changes, from the model repository checked out at the release tag with the checkpoint unpacked in it:

```bash
python /path/to/PianoTranscriberApp/tools/model/make_reference_events.py --checkpoint ./audio_to_midi_checkpoints --model-name "audio-to-midi v0.7.0"
```

## Sheet music

The Sheet Music button in the player writes the transcription as a two-staff piano score, shown in the app and shared as PDF (always A4, laid out by the same renderer in an offscreen web view) or MusicXML. It runs on the device with [midi-to-score](https://github.com/kasper0406/midi-to-score) v2.0.0 (MIT): upstream's Rust scoring engine, linked through its C ABI, with the engine's four networks run by Core ML. The app has no scoring logic of its own.

- **Engine.** `model_utils/ScoreFFI.xcframework` (iOS arm64 and arm64 simulator) is upstream's `crates/score-ffi`, C ABI 1, built as a static library with the workspace crates it uses (`score-domain`, `score-engine`, `score-features`, `score-decode`, `score-engraving` and the rest). Upstream's header is copied unchanged to `model_utils/Headers/midi_to_score.h`. Rebuild it from a checkout of the release tag with `model_utils/build-score-ffi.sh /path/to/midi-to-score`. That script needs the `aarch64-apple-ios` and `aarch64-apple-ios-sim` Rust targets, builds with the checkout's `Cargo.lock` into a temporary directory, and leaves the checkout untouched.
- **Adapter.** `PianoTranscriber/SheetMusic/ScoreEngine.swift` connects the app to the engine:
  - It runs the session loop: the engine asks for a network, the app runs it and hands back the outputs.
  - It owns the engine's handles and decodes its score JSON.
  - It remembers network outputs, so a correction runs again only the networks whose inputs it changes.
- **Input.** `SheetMusicEngine.swift` turns a transcription into the engine's input with upstream's MIDI reading rules (a note that ends at or before its start lasts 20 ms; velocities 1 to 127). A transcription whose notes end where the sound ends (the pedal included) is scored as sustain-extended input (`--sustain-extended`); one whose notes end at the key release is scored as key releases with its pedal. Library recordings can be either.
- **Networks.** Four Core ML models, run on the GPU:

  | Package | What it does | Size |
  | --- | --- | --- |
  | `MidiToScore_BeatTrackerLong.mlpackage` | beats, bars and time signatures over up to 6.8 minutes at once; four functions for four lengths (XS, S, M, L: 1, 2, 4 and 6.8 minutes) | 27 MB |
  | `MidiToScore_BeatMetre.mlpackage` | refines the time signatures from the beats (fp32, the others compute in fp16) | 20 MB |
  | `MidiToScore_NoteRefinerPass1.mlpackage`, `MidiToScore_NoteRefinerPass2.mlpackage` | note values, staves, voices and octave lines | 1 MB, 7 MB |

  - The packages take one input at a time. The engine is asked for that, but its tempo repair sends the note refiner several rows in one request anyway; the app runs them one by one (`ScoreModelRunner.runRows(of:)`).
  - The engine says which network and which length it wants. A piece longer than 6.8 minutes is tracked in several windows; the app scores up to 1 hour (memory use grows with length, and iOS killed the app on 2 hours). Only one length of the long tracker is in memory at a time.
  - **Old devices.** The first scoring after launch takes the most memory (2.2 GB for a 4-minute piece on an iPhone 18 Pro), which can be more than iOS allows the app on a device with 3 or 4 GB. Only on those, the app asks before scoring when too little memory is available, or when the last scoring of the piece never finished; until then the piano roll shows no bar lines (`ScoringMemory.swift`). `-PTScoringMemory <MB>` simulates such a device in DEBUG builds.
  - **GPU only.** Core ML's CPU kernels compute fp16 wrongly (Apple FB26047485 and FB26047507), so there is no fallback to the CPU. iOS refuses the GPU to an app in the background: scoring then waits until the app is in front again and goes on. The simulator has no working GPU for Core ML and runs them on the CPU: it scores, but the results can be wrong and are not a guide to what a device writes.
  - The models are the v2.0.0 release's StableHLO (`MidiToScore_v2.0.0_stablehlo.tgz`), converted by `tools/sheet-music/convert_models.py` (which says how to run it) with upstream's `convert_coreml.py` and two changes to the result: the note refiner's weights stay fp16 (as int8 they save under 2 MB but change the likeliest note value or voice of up to 4% of the notes), and the long tracker's constants of one value are stored once (most of its size otherwise). The long tracker's weights are int8, upstream's choice; its positions are fp32.
  - The release's `runtime_config.json` (`model_version` v2.0.0) is bundled unchanged as `MidiToScoreRuntimeConfig.json`.
  - To update, repeat these steps with the new release, then replace the four packages and the configuration. The app saves only the piano roll's bars, under a key that includes a fingerprint of the app build, the models, the configuration and the C ABI version, so they are worked out again after an update; the sheet itself is always scored afresh.
- **Output.** The MusicXML is upstream's with its defaults: dynamics and hairpins, 8va/8vb brackets, rolled chords, local time signatures, and repeats with first and second endings when a passage is played twice. The Score Options re-engrave the same result through the engine without running the networks again:
  - "Cleaner" and "Easier" are upstream's `clean` and `easy` simplification.
  - Fold Repeats is on by default. With it off, the app turns the engine's repeat detection off (`detect_repeats`).
  - The piano roll's bars, with their printed numbers and first and second passes, come from the engine's measure map and the layout it returns with each engraving, so they are right for simplified sheets with repeats folded too.
- **Corrections.** Adjust mode's corrections become the engine's locks: time signature (a written time signature with its grouping), beat scale, bar starts, and the key and each hand's clef of a section. The time signature picker lists first what the networks find likeliest in the section, and marks an automatic time signature they give less than 50%. Keys are ordered by how well they fit the section's notes.
- **Tests.** `tools/sheet-music/make_engine_reference.py` scores reference cases with upstream's own Python pipeline (driving the same engine, with the networks in JAX) and records every network call. `ScoreEngineTests` replays those outputs through the app's path and requires the app's MusicXML to equal upstream's byte for byte for every option. It also compares the bundled Core ML models with the JAX outputs; those tests need a GPU, so they run on a device or on a Mac (destination "My Mac (Designed for iPad)") and are skipped in the simulator.

The bundled networks are the v2.0.0 weights, trained on a blend of [(n)ASAP](https://github.com/fosfrancesco/asap-dataset) (CC BY-NC-SA 4.0), [PERiScoPe](https://github.com/CPJKU/periscope) v1.1 (non-commercial research), [ATEPP](https://github.com/Boren-Xue/ATEPP) v1.2 (CC BY 4.0), [Vienna 4x22](https://github.com/CPJKU/vienna4x22) (CC BY 4.0), filtered [PDMX](https://zenodo.org/records/14984509) (CC BY 4.0), [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0), [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT), [Jazz Trio Database](https://github.com/HuwCheston/Jazz-Trio-Database) v0.2 (MIT) and Gangqinpu (CC BY-NC-SA 4.0). Because some of these are for non-commercial use only, midi-to-score releases the weights for open-source hobby and research use only; commercial use would need weights retrained without them.

OpenSheetMusicDisplay 3.0.0 fails on some valid scores in which a voice skips time with `<forward>` between tuplet notes (its fractions lose precision). Only when that happens, `score.html` draws the score again with each `<forward>` as a hidden rest of the same length; the exported MusicXML is unchanged. Upstream's writer uses hidden rests instead of `<forward>` inside tuplets, so this is only a safety net; the hand-written `<forward>`-between-tuplets test document still needs it.

Scores are drawn with [OpenSheetMusicDisplay](https://github.com/opensheetmusicdisplay/opensheetmusicdisplay) 3.0.0 (BSD-3-Clause, © 2019 PhonicScore), bundled in `PianoTranscriber/Resources/SheetMusic/` with its licence. Its build includes [VexFlow](https://github.com/0xfe/vexflow) (MIT), [JSZip](https://github.com/Stuk/jszip) (MIT or GPLv3, used under MIT), [pako](https://github.com/nodeca/pako) (MIT) and [typescript-collections](https://github.com/basarat/typescript-collections) (MIT); their notices, and those of midi-to-score and the Rust crates linked into its engine (`serde`, `serde_json`, `quick-xml`, `thiserror`, `itoa`, `memchr`, `zmij`: MIT, some also Apache-2.0 or Unlicense, used under MIT), are in `THIRD-PARTY-NOTICES.txt` in the same folder. The renderer loads nothing from the network.

## Building

Requirements:

- Xcode 27 or later. The app targets iOS 18 and later.
- [Git LFS](https://git-lfs.com), which holds the models, the images and the test fixtures. Run `git lfs pull` after cloning.
- An Apple silicon Mac for the simulator: the bundled decoder and scoring engine have no Intel simulator slice.

Open `PianoTranscriber.xcodeproj` and run the `PianoTranscriber` scheme. There are no package dependencies to resolve.

To run the unit tests from the command line:

```bash
xcodebuild test -project PianoTranscriber.xcodeproj -scheme PianoTranscriber -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -only-testing:PianoTranscriberTests
```

## Piano sound
Transcriptions play on the physically modelled piano of the piano-emulator project (MIT), synthesised live; its C library is bundled as `piano_emulator/PianoEmulator.xcframework`, built from piano-emulator commit `46edca4` (C ABI version 5). The instrument is its `salamander-c5` preset (`PianoTranscriber/Resources/salamander-c5.toml`), whose parameters were estimated from the Salamander Grand Piano V3 by Alexander Holm, a Yamaha C5 ([CC BY 3.0](http://creativecommons.org/licenses/by/3.0/)), with piano-emulator's own open-plate soundboard voicing and its sub-fundamental bridge high-pass, as the preset ships upstream; no recordings are bundled. The engine plays at its calibrated level, where its safety clipper is idle; the piano's own branch then raises it by +14.2 dB, to about the loudness of the sampler the app played before (the gain belongs to the preset and engine version, `PianoVoicing` in `PianoTranscriber/PianoRoll/ModelledPiano.swift`), and the original recording plays at its own level. After the mixer, one stereo-linked lookahead limiter holds the output at or under -1 dBTP (to within 0.01 dB) for content up to 20 kHz, with nothing promised above, and passes it bit for bit wherever it needs no limiting, outside its fades and the recovery after a peak (`PianoTranscriber/PianoRoll/OutputLimiter.swift`); it also fades out over 3 ms and restarts cleanly on every seek, pause and change of what is heard, and the recording and the piano start on the same frame. `piano_emulator/build-xcframework.sh /path/to/piano-emulator` rebuilds the library and refreshes the preset.
