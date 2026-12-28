![Yuzu-TTS Nano. An English voice in under 1 MB.](assets/yuzu-nano.png)

# Yuzu-TTS Nano

**[Download Nano v1.0.0 for Python](https://github.com/skins-777/Yuzu-TTS-Nano/releases/download/v1.0.0/Yuzu-Nano.pyz)** · [Listen to Nano](https://huggingface.co/Sxlo777/Yuzu-TTS-Nano) · [Watch the demo](https://github.com/skins-777/Yuzu-TTS-Nano/releases/download/v1.0.0/Yuzu-TTS-Nano.mp4) · [Technical note](research/Yuzu-TTS-Nano.pdf)

> In twenty-one seconds, this recording will be bigger than the program that made it.

Nano’s **Python app is smaller than its own introduction**. The [original 24-second WAV](samples/demo.wav) is 1,152,044 bytes. The app is 979,758 bytes, including the voice, pronunciation data, code and player.

At 24 kHz, 16-bit mono audio adds 48,000 bytes every second. With its 44-byte header, the WAV passes the app at **20.41 seconds**. The counter in the video follows the uncompressed WAV.

I trained the original voice from scratch on **one 8 GB RTX 2070**, using **8 hours and 58 minutes** of one person reading aloud. I used real recordings for every training target, with no TTS teacher. The training stages through the checkpoints I kept took about **1 hour and 57 minutes**.

Less than 24 hours after posting Mini, I had Nano running offline in under 1 MB. I later pruned 22,560 unused parameters, leaving 1,971,629 in the voice network. Compared with Mini, the voice checkpoint shrank by **90.00%**. That left 20,242 bytes to spare under the one-million-byte limit.

Nano generates **24 kHz English speech**. On one Ryzen 7 5700X thread, it synthesized **65.7 seconds of speech per second of compute** in a 72-sentence test. That figure is the median of five warm runs and excludes loading and file writes. Python, PyTorch and NumPy install separately. The desktop player also uses Tk.

[Hear Nano · 24 s](samples/demo.wav) · [Recreate the narration](research/demo.py) · [Training and compression notes](research/Compression.md)

## Try it

Save [Yuzu-Nano.pyz](https://github.com/skins-777/Yuzu-TTS-Nano/releases/download/v1.0.0/Yuzu-Nano.pyz) in a new folder. In a Python 3.12 environment, run these commands there.

```sh
python -m pip install "torch>=2.6" "numpy>=1.26"
python Yuzu-Nano.pyz "Hello, I'm Yuzu Nano." hello.wav
```

Open `hello.wav` or [hear the reference output](samples/hello.wav). Use a fresh output filename each time. After the one-time setup, synthesis needs no network connection, GPU, API key or reference audio.

To open the desktop player, run `python Yuzu-Nano.pyz` with no arguments. Type one sentence and press **Ctrl+Enter**. On Windows, **Speak** plays the result. **Save WAV** writes the audio to disk.

![The Nano desktop player with the greeting and the Speak and Save WAV controls.](assets/player.png)

For the Python API, run Python from the [extracted source directory](extracted/README.md).

```python
import torch
from yuzu_tts import YuzuNano

torch.set_num_threads(1)
voice = YuzuNano()
voice.save("Hello, I'm Yuzu Nano.", "hello.wav")
samples = voice.say("My voice fits in less than a megabyte, and I run entirely offline.")
```

## How it fits

I used [Mini’s](https://github.com/skins-777/Yuzu-TTS-Mini) internal responses to guide compression. I folded the constant speaker information into biases and used mixed-precision quantization. I then fine-tuned channel scales and small tensors for 360 steps on 318 texts. No new recordings were needed.

I also replaced Mini’s dictionary with a compact spelling-to-phoneme model and an exception table. Both the pronunciation model and the compressed voice can affect what you hear. The weights expand to floating point in memory.

![The 979,758-byte archive includes 820,550 bytes of voice weights, 133,964 of pronunciation data and 25,244 of code, documentation, licenses and ZIP overhead.](assets/storage.png)

## Measurements

I checked 102 pairs of renders before and after pruning, covering 100 distinct prompts. Every floating-point sample and every saved WAV byte matched on this machine.

The original training runs totaled about 4 h 21 min including other candidates and later updates. The selected checkpoints account for approximately 1 h 57 min. Both figures exclude data preparation and Nano compression. I’ve included the [stage timings](research/mini-timing.json) and the [original training recipe](https://github.com/skins-777/Yuzu-TTS-Mini/blob/main/TRAINING.md).

![Original voice training on one 8 GB RTX 2070, with the selected stage times for the three training runs.](assets/training.png)

The [demo script](research/demo.py) synthesizes the six takes in the video using Nano, then applies fixed gain and pauses. The [72-sentence benchmark](research/benchmark.py) measures throughput separately. CPU load affects both measurements.

On 20 held-out sentences, Nano averaged 3.890 on UTMOS22 Strong. Whisper tiny.en counted four edits in 198 reference words (2.02% WER), all involving currency formatting or spelling. The [research notes](research/Compression.md) include the method, original baseline, limitations and paired CPU measurements. [All 108 paired measurements](research/comparison.csv) · [Full benchmark log](research/speed.txt)

Run these from the repository root to recreate the demo, summarize the stored results, measure local synthesis speed and rebuild the app. The [build guide](BUILD.md) explains how to match the published [checksums](SHA256SUMS).

```sh
python research/demo.py
python research/summarize.py
python research/benchmark.py
python pack.py --source extracted --output check.pyz
```

## Limits and license

Nano has one English voice and generates a whole sentence at a time. Keep input to 500 characters or fewer and spell out numbers and symbols. Names, stress and ambiguous words can sound wrong. You can optionally supply Mini’s dictionary with `--dictionary path/to/english.json.gz`. The default needs no Mini files.

The inference code and voice weights are open source under [Apache 2.0](LICENSE). The pronunciation data, adapted from the Montreal Forced Aligner English US ARPA dictionary, uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for changes, credits and attribution for the original [Hi-Fi TTS dataset](https://www.openslr.org/109/).

Built by [@Skins_Dev](https://x.com/Skins_Dev).
