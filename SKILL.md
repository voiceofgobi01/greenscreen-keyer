---
name: greenscreen-keyer
description: Remove a green screen from talking-head footage perfectly and locally, including badly lit screens, green spill on skin, hair, and glasses (solid dark frames, glossy hinges). Writes ProRes 4444 with real transparency, an MP4 fill + matte pair for Premiere's Track Matte Key, a grey check preview and a QC report. Use whenever someone asks to key, remove or clean a green screen, cut out a person from green, fix a bad Ultra Key, or make a transparent version of a green-screen clip.
---

# Green-screen keyer

A local tool (nothing is uploaded) that removes green screens better than Ultra Key:

- **Clean plate and colour-difference key:** it rebuilds the empty screen and keys against it.
- **AI matte:** Robust Video Matting is used only to fill holes and remove specks.
- **Colour clean-up:** it unmixes the screen colour from soft edges and removes green spill, calibrated on the person's own skin.
- **Glasses fixes:**
  - the screen colour is re-measured on every frame;
  - a "darker than the screen" floor keeps dark glasses frames solid;
  - glossy hinges that mirror the green are filled.

It runs on the NVIDIA GPU (CUDA) on Windows, or on the Apple GPU on a Mac.

## Where things are
Everything sits in this skill's own folder (written below as `SKILL_DIR`):

| Path | What it is |
| --- | --- |
| `gsfix.py` | The command you run. |
| `gpukey.py` | The GPU keyer. |
| `keycore.py` | The CPU keyer (fallback). |
| `vio.py` | Frame-exact video reading and writing. |
| `env/` | The tool's own Python, made by `setup_windows.ps1`. |
| `rvm/` | The AI matte code and weights, downloaded by setup. |

Python to use:
- **Windows:** `SKILL_DIR/env/Scripts/python.exe`
- **Mac:** `SKILL_DIR/env/bin/python`

On Windows, `SKILL_DIR` is usually `C:/Users/<name>/.claude/skills/greenscreen-keyer`. In Git Bash, `"$HOME/.claude/skills/greenscreen-keyer/env/Scripts/python.exe"` works. In PowerShell, use `& "$env:USERPROFILE\.claude\skills\greenscreen-keyer\env\Scripts\python.exe"`.

Below, `PY` means that Python and `GS` means `SKILL_DIR/gsfix.py`. Always quote paths: clip names often have spaces.

## The job, step by step
1. **Check the machine (first time, or if anything fails):** `PY GS doctor`.
   - Every line must say OK, and the last line must say READY.
   - If one says FIX, follow it: run `setup_windows.ps1` again, update the NVIDIA driver, or free disk space.
2. **Check the clip** before keying. Ask for:
   - the plain green clip, not an edited export or a WhatsApp copy;
   - ideally the camera original.

   HDR phone footage is stopped automatically with the exact command to convert it to SDR first.
3. **Preview (about 6 minutes):** `PY GS preview "D:/path/clip.mp4"`.
   - It keys the hardest-motion 6 seconds into three MP4s next to the clip, in `<name>_gsfix/`: studio backdrop, a 2 x 2 check grid, and a close-up.
   - Use `--at SECONDS` to preview a chosen moment instead, for example where the person turns their head.
4. **Full render:** `PY GS full "D:/path/clip.mp4"`.
   - **Run one clip at a time;** two at once share the GPU and finish later in total.
   - It writes `<name>_gsfix/`:
     - `<name>_transparent_ProRes4444.mov`, with real alpha and the original audio;
     - `<name>_fill.mp4` and `<name>_matte.mp4`;
     - `<name>_preview_on_grey_1080.mp4`;
     - `READ_ME_for_editor.txt` (Premiere steps);
     - `qc.json`.
   - The log prints frames per second and the time left. Run it in the background and check the log, because a 90 s 4K clip takes a while.
5. **QC must say PASS:**
   - in `qc.json`: `"pass": true`;
   - frame counts equal to the source;
   - every `best_offset` is 0;
   - `audio_identical_to_source` is true.

   If it says FAIL, read `qc.json` and fix it before delivering.
6. **Look before delivering (never skip):** `PY GS check "D:/path/clip.mp4" --times 5,20,41`.
   - It writes full-resolution head close-ups (source | on grey | matte) to `<name>_gsfix/_check/`.
   - Open every PNG and look at:
     - **glasses:** frames solid, including where they stick out past the face in side views; hinges not see-through; lenses past the face still see-through;
     - **hair:** no green or dark fringe;
     - **ears, hands and fingers:** gaps between fingers should be see-through;
     - **shirt edges.**
   - Choose times from the preview or from moments where the head turns.
   - Also watch the grey preview MP4.
7. **Deliver:** point the editor to the ProRes file (or the MP4 pair) and `READ_ME_for_editor.txt`.

## If something looks wrong
Settings live in `<name>_gsfix/_work/params.json`. Change one setting, then run `full` again: the clean plate and calibration are reused, and the AI matte is redone. Use `--frames A:B` to test a short stretch first, with `--out` set to a test folder so the delivered files are not overwritten.

| Problem | Setting (default) | Change |
| --- | --- | --- |
| Dark glasses frame still semi-transparent | `lb_hi` (0.80) | lower it to 0.65 |
| Dark shadow or dark background bits turn solid | `lb_lo` (0.25) | raise it to 0.35 |
| Glossy hinge still has a see-through dot | `hole_mean_ai` (0.35) | lower it to 0.25 |
| A lens or a real gap gets filled when it should be see-through | `hole_mean_ai` (0.35) | raise it to 0.5 |
| Green tint left on skin or hair | `despill_wr` (auto, 0.25 to 0.45) | lower it by 0.03, or use `--despill-wr 0.32` |
| Skin looks magenta or grey | `despill_wr` | raise it by 0.03 |
| Specks of screen left far from the person | `speck_px` (4000 at 2160 wide) | raise it |

- Write down every change and why in a `notes.txt` beside the outputs.
- If the GPU path fails with an error, `--cpu` uses the original keyer. It is slower and has no glasses fixes, so use it only to unblock delivery.

## Rules
- **Footage stays on this computer.** Never upload a client clip anywhere.
- **Never delete** source footage or older outputs. Move them to a dated folder (for example `To Delete <date>`) and let the editor decide.
- **Disk space:**
  - a 90-second vertical 4K job needs about 35 GB: about 21 GB of ProRes, about 10 GB of `_work` (the AI matte), plus the MP4s;
  - check free space first;
  - after delivery, `_work` can be moved out to free space (ask first).
- **One clip at a time.** If a second clip arrives, queue it.
- Don't add Ultra Key or despill on top of these files in Premiere; the green is already handled.

## At the shoot (tell the camera team)
- Light the green screen evenly with its own lights, and light the person separately.
- Seat the person about 2 m in front of the screen.
- Add a back light on the head and shoulders; it cancels green spill.
- Send the camera original by Drive, not a WhatsApp copy.
