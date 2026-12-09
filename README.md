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

- **Record or import.** Record directly in the app, pick an audio file, or open one from another app such as Files or Voice Memos.
- **Notes, velocity and pedal.** Each note has its timing and velocity, and sustain pedal presses are transcribed too. A note ends when its key comes up; where the pedal keeps it sounding, the piano roll draws a faint tail and playback and the MIDI export sustain it with the pedal.
- **Three piano roll designs**, switchable while the music plays:
  - **Waterfall** — notes fall onto a keyboard, bass on the left and treble on the right.
  - **Editor** — a horizontal roll with a time ruler, velocity and pedal lanes, and an overview of the whole piece.
  - **Ribbon** — each note drawn as its sound: thick at the attack, thinning as it decays, over a wash while the pedal is held.
- **Listen back** to the transcription, the original recording, or a mix of both, in sync with the roll.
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

The model powering Piano Transcriber is developed in [audio-to-midi](https://github.com/kasper0406/audio-to-midi). It is trained on piano only, so other instruments are not expected to work well. The app bundles a CoreML export of that model (`PianoTranscriber/Resources/Audio2Midi.mlpackage`), currently release [v0.5.0](https://github.com/kasper0406/audio-to-midi/releases/tag/v0.5.0): 3.7M parameters, a stereo front end that listens to the left and right channels separately, and 5 s windows of 16 kHz audio in, 50 frames per second out.

Besides note onsets, velocities and the sustain pedal, v0.5.0 predicts when each key physically comes up (its finger-release heads, `key_offset` and `key_frame`), apart from how long the note keeps ringing under the pedal. The app decodes those, with the release's calibrated finger-release settings (onset 0.40, key release 0.15, key held 0.30, a one-frame minimum gap, no offset confirmation and no pedal extension of notes), the same heads and settings as `infer.py --finger-release --emit-pedal-cc`. On the test fixture the app finds the same notes as the Python pipeline; CoreML's 16-bit arithmetic moves a few note ends by one 20 ms frame and can drop a borderline pedal press. Notes therefore end at the key release, and the sustain pedal, played and exported as MIDI CC64, keeps them sounding. Transcriptions saved by earlier versions, whose note lengths already include the ringing under the pedal, are kept, shown and played as they were.

Turning the model's output into notes is done by a small Rust library from the same project, [rust-plugins](https://github.com/kasper0406/audio-to-midi/tree/main/rust-plugins) (C ABI v4). A prebuilt static build is checked in under `model_utils/` as `ModelUtil.xcframework`. To change that logic, rebuild it with `build-ios-lib.sh` in `rust-plugins` and replace the framework's libraries and the headers.

To update the model, export the release checkpoint with the model repository's own `export.py` (it needs `stablehlo-coreml` and `coremltools`; v0.5.0 was exported with stablehlo-coreml 0.1.7 and coremltools 9.0) and replace `Audio2Midi.mlpackage`:

```bash
python export.py --checkpoint ./audio_to_midi_checkpoints --output Audio2Midi.mlpackage --no-plot
```

The parity tests in `TranscriptionPipelineTests` run the app's CoreML model and Rust decoder on `PianoTranscriberTests/Fixtures/fixture.wav` and compare the notes and pedal with reference events from the Python pipeline (`reference_events.json`, and `reference_events_mono.json` for the mono sum); regenerate those with the new model when it changes.

## Building

Requirements:

- Xcode 27 or later. The app targets iOS 18 and later.
- [Git LFS](https://git-lfs.com), which holds the model, the piano samples and the images. Run `git lfs pull` after cloning.
- An Apple silicon Mac for the simulator: the bundled decoder has no Intel simulator slice.

Open `PianoTranscriber.xcodeproj` and run the `PianoTranscriber` scheme. There are no package dependencies to resolve.

To run the unit tests from the command line:

```bash
xcodebuild test -project PianoTranscriber.xcodeproj -scheme PianoTranscriber -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -only-testing:PianoTranscriberTests
```

## Piano samples acknowledgements
For this app, I used the [Yamaha-Grand-Lite-SF-v1.1](https://drive.google.com/file/d/1L-y9m4UyTKRa8kbiC7Vx4dESe2wcEXat/view?usp=sharing) Piano samples from [Soundfonts 4U](https://sites.google.com/site/soundfonts4u/).
