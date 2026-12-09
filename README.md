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
- **Notes, velocity and pedal.** Each note has its timing and velocity, and sustain pedal presses are transcribed too.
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

The model powering Piano Transcriber is developed in [audio-to-midi](https://github.com/kasper0406/audio-to-midi). It is trained on piano only, so other instruments are not expected to work well. The app bundles a CoreML export of that model (`PianoTranscriber/Resources/Audio2Midi.mlpackage`).

Turning the model's output into notes is done by a small Rust library from the same project, [rust-plugins](https://github.com/kasper0406/audio-to-midi/tree/main/rust-plugins). A prebuilt static build is checked in under `model_utils/` as `ModelUtil.xcframework`. To change that logic, rebuild it with `build-ios-lib.sh` in `rust-plugins` and replace the framework and header.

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

## Piano sound
Transcriptions play on the physically modelled piano of the piano-emulator project (MIT), synthesised live; its C library is bundled as `piano_emulator/PianoEmulator.xcframework`, built from piano-emulator commit `3210a4e` (C ABI version 4). The instrument is its `salamander-c5` preset (`PianoTranscriber/Resources/salamander-c5.toml`), whose parameters were estimated from the Salamander Grand Piano V3 by Alexander Holm, a Yamaha C5 ([CC BY 3.0](http://creativecommons.org/licenses/by/3.0/)), with piano-emulator's own open-plate soundboard voicing; no recordings are bundled. It plays at +9 dB over the engine's calibrated level, ahead of the engine's safety limiter, the most that leaves the limiter idle on loud playing. `piano_emulator/build-xcframework.sh /path/to/piano-emulator` rebuilds the library and refreshes the preset.
