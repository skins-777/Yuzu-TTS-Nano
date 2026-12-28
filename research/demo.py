# SPDX-License-Identifier: Apache-2.0
"""Time warm Nano speech synthesis and reproduce the demo WAV, including its pauses."""
import hashlib
import os
from pathlib import Path
import sys
from time import perf_counter
import wave

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
archive = Path("Yuzu-Nano.pyz").resolve()
sys.path.insert(0, str(archive))
from yuzu_tts import RATE, YuzuNano

LINES = (
    'In twenty one seconds, this recording will be bigger than the program that made it.',
    "I'm Yuzu Nano. My voice, the code, and the player fit in under one megabyte.",
    'It started with one person, reading aloud for nearly nine hours.',
    'Training took just under two hours on one R T X twenty seventy.',
    'I run offline, on a single thread.',
    "And now, I'm smaller than my own introduction.",
)
# Frame budget at 30 fps, leading silence in ms and fixed level adjustment.
CUTS = (
    (145, 53, 1.757924),
    (157, 36, 1.778279),
    (116, 47, 1.717908),
    (123, 55, 1.737801),
    (83, 47, 1.757924),
    (96, 50, 1.737801),
)
print("Archive SHA-256", hashlib.sha256(archive.read_bytes()).hexdigest())
print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "NumPy", np.__version__)
print("CPU threads", torch.get_num_threads(), "Sample rate", RATE, "Seed", 106)
voice = YuzuNano()
for _ in range(3):
    voice.say("This is Yuzu Nano.", seed=106)

runs = []
for i in range(5):
    start = perf_counter()
    clips = [voice.say(line, seed=106) for line in LINES]
    elapsed = perf_counter() - start
    runs.append((elapsed, clips))
    print(f"Pass {i + 1}  {elapsed:.6f} s")
seconds, selected = sorted(runs, key=lambda r: r[0])[2]
print(f"Median synthesis time  {seconds:.6f} s")
print(f"Duration before inter-line and end padding  {sum(map(len,selected))/RATE:.3f} s")
parts = []
for clip, (frames, lead_ms, gain) in zip(selected, CUTS):
    # Reproduce the CLI's 16-bit source before applying the presentation gain.
    a = np.floor(clip * 32768).clip(-32768, 32767).astype("<i2").astype("f") / 32768.
    a[:72] *= np.linspace(0, 1, 72)
    a[-72:] *= np.linspace(1, 0, 72)
    pcm = np.rint(a * gain * 32768.).clip(-32768, 32767).astype("<i2")
    start = lead_ms * RATE // 1000
    tail = max(0, frames * (RATE // 30) - start - len(pcm))
    parts.append(np.pad(pcm, (start, tail)))
audio = np.concatenate(parts)
print(f"Demo duration  {len(audio)/RATE:.3f} s")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nano-demo.wav")
with out.open("xb") as output, wave.open(output, "wb") as sink:
    sink.setparams((1, 2, RATE, 0, "NONE", ""))
    sink.writeframes(audio.tobytes())
print("Demo SHA-256", hashlib.sha256(out.read_bytes()).hexdigest())
