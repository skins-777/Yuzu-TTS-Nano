# SPDX-License-Identifier: Apache-2.0
"""Measure warm end-to-end synthesis speed on the 72 published prompts."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent / "Yuzu-Nano.pyz")
    parser.add_argument("--passes", type=int, default=5)
    args = parser.parse_args()
    archive = args.archive.resolve()
    if not archive.is_file():
        parser.error("Supply --archive with the path to Yuzu-Nano.pyz.")
    if args.passes < 1:
        parser.error("--passes must be positive.")
    prompts = (HERE / "sentences.txt").read_text(encoding="utf-8").splitlines()
    if len(prompts) != 72 or any(not s.strip() for s in prompts):
        parser.error("Expected 72 nonempty lines in sentences.txt.")

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(archive))
    from yuzu_tts import RATE, YuzuNano

    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
          f"PyTorch {torch.__version__}, NumPy {np.__version__}")
    print(f"Archive SHA-256  {hashlib.sha256(archive.read_bytes()).hexdigest()}")
    voice = YuzuNano()
    print(f"CPU, {torch.get_num_threads()} PyTorch thread, {RATE} Hz, seed 106")
    for s in prompts[:4]:
        voice.say(s, seed=106)

    speeds = []
    for trial in range(args.passes):
        seconds = 0.0
        samples = 0
        for s in prompts:
            start = perf_counter()
            audio = voice.say(s, seed=106)
            seconds += perf_counter() - start
            if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                raise ValueError("Unexpected waveform.")
            samples += len(audio)
        duration = samples / RATE
        speeds.append(duration / seconds)
        print(f"Pass {trial + 1}  {duration:.2f} s of audio in {seconds:.3f} s  "
              f"{speeds[-1]:.2f}x real time")
    print(f"Median  {median(speeds):.2f}x real time")


if __name__ == "__main__":
    main()
