# Talkback — Stage 2

A push-to-talk voice channel into a live Claude Code session. Hold a key, talk,
hear it answer. 
**Stage 2 can act.** The session runs in the workspace with the full tool set
and can drive Mac apps through `bin/mac`. What keeps that safe is the
three-route guard in `talkback/guard.py`, not a short tool list:

| route | what | examples |
|---|---|---|
| run | reads, analysis, app control | `ls`, `git status`, focus an app, type into a window |
| confirm | writes to a live system | `git push`, `wrangler deploy`, ad budgets, Paystack, orders DB, any file outside `scratch/` |
| refuse | unscoped or destructive | unscoped `DELETE`, `DROP`, `rm -rf ~`, reading `.env`, force push, keychain |

A confirm is spoken aloud **and** needs a typed `yes`, because the microphone is
exactly the channel that might have misheard. If no confirmation channel exists
the action is refused, never silently allowed.

### Driving apps

```bash
bin/mac apps                                  # what is running
bin/mac focus antigravity                     # alias: really the "Electron" process
bin/mac type "hello" --app antigravity --enter
bin/mac key cmd+s
bin/mac windows brave
bin/mac menu Brave File "New Tab"
bin/mac shot /tmp/screen.png
```

Its real deliverable is `logs/turns.jsonl`: the measured latency budget on this
machine, replacing the design targets the spec assumed.

## Setup

```bash
git clone https://github.com/Damoxconcepts/talkback.git
cd talkback
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env
.venv/bin/python run.py check       # what is set up and what is missing
.venv/bin/python run.py voices      # pick a voice, put the id in .env
.venv/bin/python run.py warm        # one-time model download (~1.6 GB)
```

Apple silicon only: transcription runs on the GPU through MLX. ffmpeg must be
on PATH. An ElevenLabs key is optional, without one it falls back to the
built in macOS voice.

## Use

```bash
.venv/bin/python run.py             # start talking
.venv/bin/python run.py report      # measured latency vs the design targets
.venv/bin/python run.py --text      # type instead of talk, still speaks back
```

**Push-to-talk** is the right Option key, held. That needs Accessibility
permission for whichever terminal you launch from:
System Settings → Privacy & Security → Accessibility.

Without it, Talkback falls back to **enter-to-talk**: press Return, speak, and
it stops on its own after ~0.9s of silence. No permission needed, so this
works immediately.

Pressing the talk key while it is speaking cuts it off mid-word. Listening for
your voice over the speakers is off by default because the microphone hears the
speakers and barges in on itself; turn it on with `--acoustic-barge-in` if you
are wearing headphones.

`Ctrl-C` once stops the current reply. Twice quits.

## What runs where

| Stage | Where | Cost |
|---|---|---|
| Capture | this Mac | free |
| Transcribe | this Mac, GPU via MLX | free |
| Reason | Claude Code session | your existing plan |
| Speak | ElevenLabs | metered credits |
| Play | this Mac | free |

Raw audio of your voice never leaves the machine. Only the transcribed text
does.

## Measured on one Mac (M2 Air, Lagos)

Typical spoken command, warm session, no tool calls:

| stage | spec target | first build | now | why |
|---|---|---|---|---|
| transcribe | 400ms | 640ms | **158ms** | parakeet instead of whisper |
| reason | 1200ms | 1490ms | 1150ms | network floor, see below |
| speak | 350ms | 530ms | 510ms | ElevenLabs generation plus RTT |
| play | 50ms | 7ms | 7ms | already under budget |

**To first word: about 1.8s, down from 2.7s.**

### Transcription: 3.3x faster and more accurate

Parakeet TDT 0.6B via MLX, beam 2 with keyword boosting toward your
vocabulary. On the same 4.8s clip, whisper took 1033ms and heard "Sivany";
parakeet takes 316ms and hears "Civani". A 2s command transcribes in 158ms.

Two things were tried and rejected on measurement:

- **Greedy decoding** is 20ms quicker than beam 2 but hears "Civani" as
  "Sivany". Not a trade worth making.
- **Streaming transcription**, which should have been the big win, costs
  600-1300ms per chunk in parakeet's implementation, far worse than one batch
  pass over the finished utterance. Greedy streaming also heard "Civani" as
  "70".

### Reasoning: nothing moved it, and that is the finding

Every lever was measured and none helped. Thinking disabled: 1267ms. A short
custom system prompt instead of the full Claude Code preset: 1268ms. Sonnet
instead of Opus: 1487ms. Baseline: 1166ms.

That flatness is the answer. The ~1.15s is Lagos to Anthropic round trip, not
model speed or prompt size, so Opus stays because it costs nothing extra. The
only way through it is a closer region or a local model.

### Speech: also network bound

Connection reuse was the obvious suspect and it is not the cause: a fresh
connection per sentence costs 510-534ms, a primed keep-alive session 507-515ms.
`optimize_streaming_latency=4` made no difference either. The 510ms is
ElevenLabs generating audio plus the round trip. A local neural voice would cut
it to roughly 150ms at some cost in quality, which is a call worth making
deliberately rather than by default.

## Deviations from the spec

- **mlx-whisper instead of whisper.cpp.** There is no Homebrew on this Mac and
  whisper.cpp needs a source build. mlx-whisper runs the same large-v3-turbo
  weights on the M2 GPU and installs from pip. Same model, faster path.
- **mp3 plus ffmpeg instead of direct PCM.** ElevenLabs gates PCM output by
  plan tier; mp3 works on every tier and ffmpeg decodes it in ~40ms.
- **Barge-in is key-triggered, not acoustic**, for the echo reason above.
- **The guard is a PreToolUse hook, not `can_use_tool`.** The SDK skips that
  callback for anything listed in `allowed_tools`, so the first version of the
  guard was dead code and a request to read a `.env` file went straight
  through. A hook runs before every call, including allowed ones.

## Layout

```
talkback/config.py    settings, and the bias vocabulary
talkback/audio_in.py  mic capture, silence detection, Accessibility check
talkback/stt.py       transcription on the GPU
talkback/brain.py     the Claude Code session
talkback/tts.py       sentence chunking, ElevenLabs streaming
talkback/player.py    playback and the cancel watchdog
talkback/app.py       the loop
logs/turns.jsonl      per-turn latency measurements
logs/transcript.md    what was said, both directions
```
