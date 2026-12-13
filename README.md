# Green-screen keyer for talking-head videos

A local green-screen remover for talking-head footage, built as a [Claude](https://claude.com) skill.
It does a cleaner job than Premiere's Ultra Key on hard footage: unevenly lit screens, green spill on skin and hair,
and glasses (dark frames and glossy hinges that reflect the green).

Everything runs on your own computer. No footage is uploaded anywhere.

Made by a working video editor in Tamil Nadu, India, and used on real client videos every month.

> **தமிழில்:** கீழே "தமிழ் விளக்கம்" பகுதியைப் பாருங்கள்.

## What you get

For each clip, the tool writes a folder `<name>_gsfix/` next to it with:

| File | What it is |
| --- | --- |
| `<name>_transparent_ProRes4444.mov` | Real transparency (alpha) and the original audio. Easiest to use in Premiere. |
| `<name>_fill.mp4` + `<name>_matte.mp4` | A smaller pair for Premiere's Track Matte Key. |
| `<name>_preview_on_grey_1080.mp4` | A quick check copy on a grey background. |
| `READ_ME_for_editor.txt` | Premiere steps for the editor. |
| `qc.json` | Automatic checks: frame count, sync and audio. Must say `"pass": true`. |

## How it works

1. **Clean plate:** it rebuilds the empty green screen and keys against it (colour-difference key).
2. **AI matte:** [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) is used only to fill holes and remove specks.
3. **Colour clean-up:** it unmixes the screen colour from soft edges and removes green spill, calibrated on the person's own skin.
4. **Glasses fixes:** the screen colour is re-measured on every frame, dark frames are kept solid, and glossy hinges are filled.

## Requirements

- **Windows 10/11 with an NVIDIA GPU** (tested on an RTX 3060). The setup script is for Windows.
- macOS with Apple silicon also works (the keyer uses the Apple GPU), but there is no setup script yet: you need to make the Python environment yourself (see `setup_windows.ps1` for the packages).
- About 4 GB of downloads for setup.
- Free disk space per job: a 90-second vertical 4K clip needs about 35 GB.
- To use it as a skill: [Claude Code](https://claude.com/claude-code) (desktop app or terminal). On Windows, Claude Code also needs [Git for Windows](https://git-scm.com).

## Install (Windows)

1. Copy this folder to:
   ```
   C:\Users\<your name>\.claude\skills\greenscreen-keyer
   ```
   `SKILL.md` must sit directly inside that folder.
2. Open PowerShell and run:
   ```powershell
   cd "$env:USERPROFILE\.claude\skills\greenscreen-keyer"
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   It installs Python 3.12 and FFmpeg if missing, the tool's own Python with GPU support, and the AI matte weights.
   It ends with a check: every line must say OK and the last line must say READY.

## Use it

**With Claude:** open Claude Code and type, for example:

```
Remove the green screen from D:\Clips\interview.mp4
```

Claude checks your PC, makes a 6-second preview, renders the full clip, checks glasses, hair and hands up close, and tells you when it's ready.

**From the command line** (`PY` = `env\Scripts\python.exe` in this folder):

```
PY gsfix.py doctor                         # check the machine
PY gsfix.py preview "D:/Clips/clip.mp4"    # 6-second preview of the hardest motion
PY gsfix.py full "D:/Clips/clip.mp4"       # full render
PY gsfix.py check "D:/Clips/clip.mp4" --times 5,20,41   # close-up check images
```

`SKILL.md` has the full step-by-step method and a table of settings to change if something looks wrong.

## Tips for the shoot

- Light the green screen evenly with its own lights, and light the person separately.
- Seat the person about 2 m in front of the screen.
- Add a back light on the head and shoulders; it cancels green spill.
- Send the camera original, not a WhatsApp copy.

---

## தமிழ் விளக்கம்

இது talking-head வீடியோக்களில் green screen-ஐ நீக்கும் இலவச tool. Premiere-இன் Ultra Key சரியாக வேலை செய்யாத இடங்களிலும் (கண்ணாடி, முடி, தோலில் பச்சை நிறம் படிவது) இது சுத்தமாக நீக்கும். எல்லாமே உங்கள் கணினியிலேயே நடக்கும், வீடியோ எங்கும் upload ஆகாது.

**எப்படி நிறுவுவது (Windows + NVIDIA GPU):**
1. இந்த folder-ஐ `C:\Users\<உங்கள் பெயர்>\.claude\skills\greenscreen-keyer` என்ற இடத்தில் வையுங்கள்.
2. PowerShell-ஐத் திறந்து மேலே "Install" பகுதியில் உள்ள இரண்டு வரிகளை ஓட்டுங்கள்.
3. கடைசி வரியில் READY என்று வர வேண்டும்.

**எப்படிப் பயன்படுத்துவது:**
Claude Code-ஐத் திறந்து, "Remove the green screen from D:\Clips\interview.mp4" என்று type செய்யுங்கள். Claude முதலில் 6 வினாடி preview காட்டும், பிறகு முழு வீடியோவையும் தயார் செய்யும்.

**கவனிக்க வேண்டியவை:**
- WhatsApp-இல் அனுப்பிய வீடியோ வேண்டாம், camera-வில் எடுத்த original file-ஐக் கொடுங்கள்.
- ஒரு நேரத்தில் ஒரு clip மட்டும் கொடுங்கள்.
- Premiere-இல் இதன் மேல் மீண்டும் Ultra Key போட வேண்டாம்.

---

## License

This project is released under the **GNU GPL v3.0** (see `LICENSE`), because it runs
[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting), which is GPL-3.0.
The setup script downloads Robust Video Matting and its weights from the original authors; they are not included in this repo.

## Contributing

Issues and pull requests are welcome, especially:
- a setup script for macOS;
- test results on other GPUs;
- guides in other Indian languages.
