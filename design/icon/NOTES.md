# Piano Transcriber: app icon refinement

Everything is in this folder. `contact-sheet.png` puts the current icon next to every candidate, at 200 px and at 120, 80 and 58 px, inside an iOS squircle mask on light and dark backdrops. At the bottom it shows the appearance variants of the top picks.

## 1. Critique of the current icon

Sources: `reference/original-AppIcon.png` (the App Store icon at the time), `SmileWithEars.png`, `SmileNoEars.png` and `CatInfer_7_13.png`, copied read-only from the asset catalog (all have since been removed; they are in `PianoTranscriber/Resources/Images/` as of commit `2b71ca8~1`).

**What reads as home-made**

- **Line.** One black hairline outline (about 4–5 px at 1024) with visible hand wobble on the head contour. The body outline, key dividers, sound wave and speed lines all have different weights. At 120 px the outline is under 1 px, and at 58 px it disappears, so the grey body bleeds into the white tile.
- **Colour.** Flat grey (about #c8c8c8) on pure white, with no light direction. The two forehead highlights look like stickers. On the home screen the icon is a white tile: glaring in dark mode, and unrelated to the app's new navy, amber and rose look.
- **Composition.** The keyboard runs from about x 105 to x 915, and the wave and speed lines reach the top corners, so the artwork competes with the iOS mask. The face is only about a quarter of the height. At small sizes the icon reads as "a keyboard with something grey on top".
- **Detail density.** Pupils, whiskers, brow highlights, nose shading, the tongue, the wave and the motion lines are all below a pixel at 60 px. In the 58 px render the face is a smudge and the side marks turn into noise.
- **Inconsistency.** The icon has open, slightly startled eyes, but the in-app mascot (`SmileWithEars`) has the closed happy eyes people know. The black keys are slightly uneven in width and spacing.

**What is charming and must stay**

- **The silhouette.** The head sits on a narrow neck that flares into shoulders, and the shoulders *are* the keyboard case. Cat and piano form one contour, which is the whole identity.
- Tall pointed ears with pink insides.
- The closed happy eyes, the W-mouth with curled corners and the small pink nose.
- **The joke.** A sound wave goes in one ear and something comes out of the other, which is literally what the app does.
- **Keys as the body.** The `CatInfer_*_13` progress frames fill these keys while the cat listens. Every candidate keeps 8 white and 5 black keys in the real 2+3 grouping, so the icon and the progress animation stay one family.

## 2. Outside ideas

### codex (OpenAI CLI): worked

I ran `codex exec -m gpt-6.2-astra -s read-only` with the current icon and the happy-eyes mascot attached as images. The full answer is in `codex/codex-answer.md`.

- **Critique.** It agreed that the cheeks-into-keyboard contour is the strongest part. In its view the home-made impression comes from the small marks: a hairline frame that fades, a wave that crosses the ear, and too many face marks for a face about 25 px wide.
- **Five directions:**
  1. Redrawn original on warm ivory, with a shorter wave.
  2. The happy mascot enlarged on midnight blue.
  3. **"Amber transcription":** the happy cat on the app's navy (#0B1022), with the right-ear speed lines turned into three short piano-roll note bars (two amber, one rose) at stepped pitches.
  4. A keyboard close-up, where the 2+3 key rhythm becomes the main graphic.
  5. A single amber silhouette on ink navy, with eyes and keys cut out.

  It recommended direction 3.
- **What I used.** "Notes come out of the other ear" became Candidate 3, and the close-up became Candidate 6. I also followed its advice for tinted mode: keep three clear brightness levels (white keys, face, black keys).

### agy (Antigravity CLI): worked, with a caveat

`agy -p` (print mode) ran without a login prompt.

- **Image tool.** Asked about its tools, it said it has no direct image tool but can call an `image-generator` subagent. It did not name the model behind it, so **I cannot confirm that this is Nano Banana**.
- **The run.** I asked for four directions from the `SmileWithEars` reference, using `--mode accept-edits --add-dir reference/`.
  - The print run returned as soon as it had started the subagents. It never wrote its files to the folder I asked for.
  - The subagents did write 12 JPEGs (3 attempts per direction) into agy's own conversation folder, `~/.gemini/antigravity-cli/brain/<id>/`. I copied them to `agy/raw/`.
  - I used the latest attempt of each direction as Candidates 7–10.
- **What it contributed:**
  - **Faithful rendering.** It keeps the exact W-mouth and the brow highlights, with soft 3D shading. This shows how far shading alone gets you.
  - **Confirmation.** Navy with falling amber and rose notes reads instantly as this app.
- **Weaknesses:**
  - It is raster (JPEG).
  - The keyboard runs almost edge to edge, outside the safe area.
  - Fine lines still vanish at 58 px.
  - The geometric version has a wrong black-key pattern (2+4).
  - The glass version is murky.

## 3. Candidates

Candidates 1–6 are hand-written SVGs, generated by `build/gen.py` so that all six share one redrawn cat. Each is rendered to a 1024×1024 PNG with headless Chrome, full-bleed and without rounded corners.

All six share these changes from the original:

- **Construction.** One clean contour: the union of the ears and the head, neck and case is drawn as a single outline, so the weight never changes.
- **Face.** Closed happy eyes from the mascot, the W-mouth with curls, a rounded nose, and two whiskers per side instead of three.
- **Keyboard.** Exact 8+5 keys in 2+3 grouping, with bottom-rounded keys.
- **Placement.** The face and keys sit inside the central ~80%.

### 1 · Clean-up (`candidate-1-clean-up.svg/png`)

- **Intent:** the conservative option, "the same icon, drawn by a professional".
- **Changes from the original:**
  - One 13 px navy-charcoal contour (#23283a) instead of a wobbly hairline.
  - A soft vertical fur gradient and a single soft forehead highlight replace the flat grey and the sticker highlights.
  - Ivory keys with a gentle gradient.
  - A soft shadow under the figure.
  - A warm-to-cool off-white background instead of pure white.
  - The ear joke is kept as a tidy 3½-wave squiggle and three speed lines.
- **Risks:**
  - It is still a light tile and doesn't use the app's palette.
  - The wave and speed lines become grey specks at 80 and 58 px.
  - It keeps the in-app look rather than moving it forward.

### 2 · Geometric (`candidate-2-geometric.svg/png`)

- **Intent:** a bold, flat mark that survives small sizes.
- **Changes from the original:**
  - No outline and no whiskers.
  - A very light grey cat with a two-tone body (slightly darker case).
  - Thick rounded eye arcs, a plain W-mouth, and a rose nose and inner ears.
  - A 7-key keyboard (still 2+3) with bigger keys.
  - The cat is scaled up 6%.
  - A warm amber → orange → rose diagonal field taken from the Waterfall note colours.
- **Risks:**
  - The cat reads more white than grey.
  - The warm field is a step away from the app's navy UI.
  - Flat style loses some of the owner's hand-drawn warmth.
  - Seven keys break strict parity with the 8-key progress frames.
  - In small-size checks it was the most legible of all candidates.

### 3 · Night roll (`candidate-3-night-roll.svg/png`): **recommended**

- **Intent:** put the cat in the app's own world and make the ear joke explain the product.
- **Changes from the original:**
  - The same redrawn cat, with a cool silver fur gradient and a dark contour that separates it from the background.
  - A navy gradient background (#18204a → #080b1c) with faint piano-roll lane lines and a soft halo behind the cat.
  - The sound wave going into the left ear is now glowing amber.
  - The speed lines coming out of the right ear are now **three transcribed note bars** (rose, amber, gold) at stepped pitches. This was the codex idea.
  - Two keys are lit rose and amber, as in the Waterfall view.
- **Risks:**
  - At 58 px the wave and notes are small sparks of colour. The cat and the lit keys still read.
  - The dark variant differs from the default only by a darker background, because the default is already dark.

### 4 · Glass layers (`candidate-4-glass-layers.svg/png`)

- **Intent:** an iOS 26 Liquid Glass take.
- **Changes from the original:**
  - Background: a violet-indigo field with a magenta bloom (the Ribbon palette).
  - Mid layer: soft falling note bars.
  - Foreground: a frosted-glass cat, with a translucent white gradient fill, a white specular edge, and the note colours blurred behind it inside the silhouette.
  - Deep violet features, a hot-pink nose, and frosted keys with two tinted keys.
- **Risks:**
  - It is the busiest at 80 and 58 px; the bars compete with the face.
  - The glass cat reads lavender, not grey.
  - In a real Icon Composer build the system adds its own glass and specular effects, so the baked-in glass would double up. This candidate is better used as a reference for how to split the layers than as a final file.

### 5 · Monoline (`candidate-5-monoline.svg/png`)

- **Intent:** the minimal, line-only version.
- **Changes from the original:**
  - One heavy 24 px navy line traces the ears, head, neck and case.
  - Key divisions are lines, and the black keys are solid.
  - The only colour is the pink inner ears and the rose nose, on warm paper.
- **Risks:**
  - It looks more like a logo or sticker than an iOS icon, and is quite flat next to Liquid Glass icons.
  - At 58 px the key lines crowd together.
  - It would make a good in-app or empty-state mark, or a monochrome source.

### 6 · Close-up (`candidate-6-close-up.svg/png`)

- **Intent:** maximise face size at small sizes, in the Night roll palette.
- **Changes from the original:**
  - The cat is scaled 1.26×, so the face fills the middle of the icon.
  - The keyboard case runs off the bottom edge.
  - Glowing rose and amber note bars fall in the outermost key lanes beside the head and land on the two lit end keys.
  - The ear joke is dropped to keep it clean.
- **Risks:**
  - It loses the "listening" joke.
  - Cropping the case removes the "bust" silhouette at the bottom.
  - The ear tips come close to the top of the mask.
  - Even so, it was the strongest candidate at 58 px after Candidate 2.

### 7–10 · GENERATED (agy image subagent, raster): reference only

These are `candidate-7-generated-cleanup.png`, `-8-generated-navy-notes`, `-9-generated-glass` and `-10-generated-geometric`. They are clearly AI-generated rasters, not vectors.

- **7 and 8** are the most faithful to the owner's drawing and look polished at large size. **8** (navy and notes) is the nicest of the four.
- **9** is murky at small sizes.
- **10** has a wrong 2+4 black-key layout.
- **All four** put the keyboard almost edge to edge, outside the safe area.

None of them should ship as-is. They would need to be redrawn as vectors, and the model's licence terms and any resemblance to existing artwork would need checking. They are mainly useful as a mood reference for shading.

## 4. Small-size check

I rendered every candidate and the original at 180, 120, 80 and 58 px (`small/`) and looked at them at actual size (see the contact sheet and `build/smalls-review.png`):

- **Original:** at 58 px the face is gone and the white tile dominates.
- **Best:** 2 (Geometric) and 6 (Close-up). Face, ears and the 2+3 keys are all clear.
- **Good:** 3 (Night roll) and 5 (Monoline). The cat, keys and colour accents read, but fine extras turn into sparks.
- **Weaker:** 1 (Clean-up). The side marks turn into noise.
- **Weakest:** 4 (Glass). After the first render I cut its note bars from 8 to 6 and lowered their opacity, but it is still the busiest.
- **Generated 7 and 9:** the faces fade.

I didn't drop any candidate. Candidate 4 was the one I simplified.

## 5. Appearance variants and layers (Candidates 1, 3 and 6)

- `variants/<name>-dark.svg/png`
  - **Candidate 1:** a navy background with light accent lines.
  - **Candidates 3 and 6:** a deeper background only.
- `variants/<name>-tinted.png`: a grayscale source made from the brightness of the dark-appearance foreground (and mid layer) on black. Using the dark foreground keeps the dark ink accents visible.
- `variants/<name>-tinted-preview-amber.png`: a rough preview with an amber tint applied. This is my approximation, not the iOS renderer.
- `layers/<name>-layer-bg|mid|fg.svg/png`: separate background, mid and foreground layers for Icon Composer. Mid and foreground are transparent PNGs. Candidate 1 has no mid layer; its ear marks are part of the foreground.

## 6. Recommendation

**Go with Candidate 3, Night roll.** It is the only direction that keeps *all* of the owner's character: the silhouette, the ears, the happy face, the keys and the in-one-ear joke. It also makes the joke explain the product: sound goes in, notes come out. Its colours are the app's Waterfall palette, so the icon and the player feel like one product, and it sits well on both light and dark wallpapers.

If small-size legibility matters most, Candidate 6 is the alternative from the same family. A combination is also worth one more round: 6's larger crop with 3's wave and notes, scaled down to fit.

Before shipping:

1. Have the owner review the redrawn face. Proportions and eye shape are taste calls, and I used the mascot's closed eyes, not the icon's open ones.
2. Rebuild in Icon Composer from `layers/`. Remove my baked glows, shadows and highlights where the system's Liquid Glass adds its own.
3. Check the tinted and dark modes on a device.

## 7. Light and dark pairing (shipped icon)

Owner feedback: on a light home screen the navy tile looked very dark next to everything else. iOS picks the icon by appearance (the default image in light mode, the `luminosity: dark` image in dark mode), so the Night roll now ships as a pair:

| Appearance | Source | Installed as |
|---|---|---|
| Light (default) | `candidate-3-night-roll-light.svg`, layers `candidate-3-night-roll-light-layer-{bg,mid,fg}.svg` | `AppIcon.png` |
| Dark | `candidate-3-night-roll-dark.svg`, layers `candidate-3-night-roll-dark-layer-{bg,mid,fg}.svg` | `AppIcon-Dark.png` |
| Tinted | luminance of the dark `mid` + `fg` layers on black | `AppIcon-Tinted.png` |

- **Dark = the former navy default** (#18204a → #080b1c, halo and lane lines). The earlier near-black dark variant (#0b0f24 → #020309) almost merged with a dark wallpaper and lost the halo, so it was dropped; it is in git history (commit 2b71ca8). The old unsuffixed `candidate-3-night-roll(-layer-*).svg` files are now the `-dark` set, unchanged.
- **Light** uses the same cat, geometry and placement; only colours and weights change:
  - Background: warm off-white at the top to pale periwinkle at the bottom (#f8f5ee → #d9e0f1), with a soft periwinkle halo behind the cat and lane lines in navy at 5% opacity. It reads as a light tile without being pure white, and keeps a hint of the navy family.
  - Cat: fur one step darker (#cdd2dc → #8f98ab) and the same 8 px contour in navy (#1b2246), so the grey silhouette stays crisp on pale. The drop shadow is navy instead of black. Pink inner ears, happy eyes, W-mouth and whiskers are unchanged.
  - Keys: a darker key bed (#5c6482) frames the ivory keys so they don't merge into the background.
  - Accents: deeper, more saturated amber (#e8860a), rose (#d9396a) and gold (#f0ad16) for the wave, note bars and lit keys. Glows are cut to 28% (a strong glow looks like a smudge on light), and the wave stroke is 16 px instead of 13 to keep its weight without the glow.
- Tinted is unchanged: it comes from the dark artwork, which did not change.
- Checked at 180, 120, 80 and 58 px, masked, light variant on a light wallpaper-like backdrop and dark on a dark one. The cat, the keys and the two lit keys read at all sizes; at 58 px the wave and notes are small colour marks, as before.
- If the icon is rebuilt in Icon Composer, use the `-light-layer-*` set for the default appearance and the `-dark-layer-*` set for dark.

## Files

- `candidate-1..6-*.svg` + `.png`: the vector candidates.
- `candidate-7..10-generated-*.png`: the generated rasters.
- `variants/`, `layers/`, `small/`: appearance variants, Icon Composer layers, and 180/120/80/58 px renders.
- `contact-sheet.png`: the overview, 1600×3600.
- `reference/`: copies of the original assets.
- `codex/`, `agy/`: CLI transcripts and raw outputs.
- `build/`: the scripts. `gen.py` holds the geometry, `render.py` uses headless Chrome, `export.py` builds the variants and layers, `contact.py` builds the sheet, and `preview.py` holds the review and mask helpers. Run `python3 build/export.py && python3 build/contact.py` to rebuild everything.

## What I did not do or verify

- I did not open the icons in Icon Composer or Xcode, or view them on a device.
- The squircle in the previews is a superellipse approximation (n = 5), not Apple's exact mask.
- The tinted previews are approximations.
- I cannot confirm which image model agy's `image-generator` uses.
- Nothing was written to the app repository.

- Keyboard is now exactly one octave: 7 white keys and 5 black keys (2 + 3 grouping), balancing better under the cat; case size/position unchanged, white keys slightly wider.
- Lit keys: rose = 2nd white key, amber = 5th white key (not adjacent). Regenerated light/dark SVGs, layers, and AppIcon / AppIcon-Dark / AppIcon-Tinted PNGs.
