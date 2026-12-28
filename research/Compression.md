# How I compressed Yuzu-TTS Mini into Nano

I wanted to keep the timing and tone of [Mini v1](https://github.com/skins-777/Yuzu-TTS-Mini) and fit the voice, English pronunciation data and Python inference code into one archive under **1,000,000 bytes**. I kept the 24 kHz sample rate and adapted the reader and waveform generator for a single voice.

| Stored component | Mini | Nano |
|---|---:|---:|
| Voice checkpoint | 8,205,522 B | 820,550 B |
| English pronunciation data | 559,696 B | 133,964 B |

The checkpoint shrank by **90.00%**. The pruned voice network has 1,971,629 parameters. Including scales and metadata, the checkpoint averages 3.33 bits per voice parameter. Precision varies across layers. Nano expands the weights to floating point at startup. Python, NumPy, PyTorch and working memory are outside the archive budget.

## What changed

1. **Fold the speaker inputs.** Mini has one speaker. I folded its constant speaker contributions into layer biases, zeroed unused embedding rows and rebuilt fixed signal-processing buffers at load time.
2. **Choose where to spend precision.** I ran 80 text prompts through Mini and collected layer input statistics and recurrent gate sensitivities. I used different quantization steps by layer, scaled rows and columns, and used the input covariance to compensate for rounding errors in later columns. Coordinate descent refined the integer choices.
3. **Tune the compressed voice.** With the large integer matrices fixed, I tuned channel scales and small tensors for 360 Adam updates on 318 calibration texts. I matched Mini's internal responses, including hidden states, durations, mel features, pitch, voicing and vocoder outputs. Mini itself supplied these targets. I recorded no new speech.
4. **Prune unused parameters.** In a final pass I removed redundant speaker inputs, unused embedding rows, three correction outputs fixed at zero and one unused waveform generator output. That took the voice from 1,994,189 to 1,971,629 parameters. Of the 22,560 values removed, 22,419 were zero. The remaining 141 belonged to the unused output.
5. **Pack the result.** I encoded the quantized integers with range asymmetric numeral systems (rANS) and compressed the side information with LZMA. The final voice file takes 820,550 bytes, the pronunciation file takes 133,964, and code, documentation, licenses and ZIP overhead take 25,244. The full archive is **979,758 bytes**, leaving 20,242 bytes below the limit.

I trained a separate spelling-to-phoneme network on Mini's dictionary and added an exception table. Its 90,356 inference coefficients are separate from the voice count. The compact front end reproduced 64,132 of 73,831 usable training entries exactly, including stress. That measures dictionary reconstruction. Names and unfamiliar words can still sound wrong.

## Did pruning change the output?

I compared the two Nano builds on one CPU thread with seed 106 and the default pronunciation data. I used the 72 development lines, 24 additional prompts and six lines from an earlier narration. Two narration lines repeated development prompts, giving **102 comparisons on 100 distinct texts**. The floating-point waveforms, 16-bit PCM samples and complete WAV files matched byte for byte on every comparison. This check covers the tested prompts and runtime. The current 24-second introduction is a separate render.

## How Nano compares with Mini

For the original Mini and Nano comparison, I used seed 106 and the default pronunciation data in each model. I used the first two panels during development and reserved the last 20 prompts until I had chosen the build.

| Panel | Words | Mini UTMOS | Nano UTMOS | Mini edits | Nano edits | Mean absolute duration difference |
|---|---:|---:|---:|---:|---:|---:|
| Development, 72 sentences | 645 | 3.846 | 3.872 | 2 | 5 | 25.3 ms |
| Development, 16 sentences | 160 | 3.900 | 3.867 | 1 | 1 | 27.5 ms |
| Held out, 20 sentences | 198 | 3.937 | 3.890 | 4 | 4 | 26.5 ms |

On the held-out prompts, the mean absolute difference in per-sentence median pitch was **2.05 Hz**. Nano averaged **0.047 points lower** on UTMOS. The paired 95% bootstrap interval for Nano minus Mini was −0.0849 to −0.0125. These measurements describe a small sample. They cannot tell me whether a listener would recognize the same voice or prefer one version.

[The comparison CSV](comparison.csv) includes every reference sentence, transcript and measurement. I used UTMOS22 Strong for estimated speech quality and Whisper tiny.en for transcription, both on 16 kHz resampled audio. I decoded English greedily, counted word substitutions, insertions and deletions, ignored case and punctuation, and expanded standalone integers below 100. Both models' four held-out edits came from the same two transcriptions, “$12.50” and “theatre”. Mini's original 72-line report counted three edits. Rescoring the same WAVs here gave two because Whisper transcribed “caught” differently on line 62.

I measured pitch with WORLD DIO and StoneMask on 10 ms frames. The CSV reports the median and the 10th-to-90th percentile span in semitones over voiced, active frames.

## Recomputing the results

Run `python research/summarize.py` from the repository root. This [standard-library script](summarize.py) reads the saved measurements in [comparison.csv](comparison.csv). It needs no model files or downloads. It reports each panel separately and a pooled summary that includes the development data.

I computed word error rate by dividing total edits by total reference words. Each sentence has equal weight in mean UTMOS and the mean absolute differences in duration, median pitch and pitch span. For each UTMOS interval, the script resamples sentence pairs with replacement 20,000 times using Python's `Random(106)`, then takes the 2.5th and 97.5th percentiles of the mean differences.

## Repeating the speed test

Run `python research/benchmark.py` from the repository root with Nano's dependencies installed. It times complete calls to `say` on [72 sentences](sentences.txt), after four warm-up calls. It excludes startup, file I/O and playback. It only measures synthesis speed.

The pruned release generated **174.06 seconds of audio in 2.648 seconds** on the median pass, or **65.73× real time**. I tested both builds in separate processes on the same AMD Ryzen 7 5700X running Windows x64, using Python 3.12.14, PyTorch 2.8.0+cu126 on CPU with one thread and NumPy 2.3.5.

| Nano build | Five warm passes, multiples of real time | Median |
|---|---|---:|
| Before pruning | 63.10, 67.54, 68.10, 64.27, 56.28 | 64.27× |
| Pruned release | 65.73, 68.31, 66.51, 65.49, 43.10 | 65.73× |

The processes took turns, alternating which ran first on each pass. The [paired timing log](speed.txt) includes both archive digests. The benchmark script measures the current archive on its own. The variation between passes is larger than the difference between medians, so I draw no conclusion about a speedup from pruning.

## What the training time means

I used one 8 GB RTX 2070 to train Mini from scratch. There were 8 hours and 58 minutes of human training audio from one reader in the Hi-Fi TTS dataset. I used no TTS teacher for that original voice. I later used Mini’s internal responses to tune Nano.

| Original training run | Time through the selected checkpoints |
|---|---:|
| 007 · reader and waveform generator | 1,965.5 s |
| 011 · frame-level adjustment | 3,354.6 s |
| 012 · pitch, spectrum and voicing | 1,681.3 s |
| Total | 7,001.4 s, about 1 h 57 min |

The [stage data](mini-timing.json) and [Mini training recipe](https://github.com/skins-777/Yuzu-TTS-Mini/blob/main/TRAINING.md) document the timing. Run 007 includes some validation and saving. The other runs used synchronized optimization timers and include concurrent candidates through the selected updates. Counting all logged training in those runs gives about 4 h 21 min. Both estimates exclude data preparation, earlier experiments, manual listening and the later compression work.

I had the working Nano archive less than 24 hours after the Mini announcement. That is elapsed time between milestones. The Nano jobs overlapped. The voice tuning log reaches step 350 of 360 at 346.99 seconds, and the pronunciation training log reaches epoch 50 at 596.9 seconds. Neither log measures the entire compression process.

## Listening examples

[Download the offline research listening room](https://huggingface.co/Sxlo777/Yuzu-TTS-Nano/resolve/main/research/Listen.html?download=true) or open the local copy in this folder. It contains six matched pairs from Mini and Nano.

## When does the recording get bigger than the app?

The [original WAV](../samples/demo.wav) is 24,000 Hz, 16-bit mono PCM. Each sample takes two bytes. Its size after 24 seconds is 44 bytes of header plus 24 × 24,000 × 2 bytes of audio, or **1,152,044 bytes**. The uncompressed audio reaches the app’s 979,758 bytes at sample 489,857 and passes it at sample 489,858, approximately **20.41 seconds** in. At 30 frames per second, the first frame showing the crossing starts at 20.43 seconds. The counter tracks the WAV. The MP4 uses a separate compressed AAC soundtrack.

## Reproduce the Nano demo

Run `python research/demo.py` from the repository root with the dependencies installed. The script writes `nano-demo.wav` and prints five warm synthesis timings. Choose a fresh output name if that file already exists. The generated audio can vary slightly across environments.

All six lines use Nano alone. The script inserts pauses, applies a fixed gain for each line and fades the first and last three milliseconds to prevent clicks. It preserves the pacing and pitch of the model outputs. The 22.48 seconds of generated audio and 1.52 seconds of pauses and end padding make a 24-second track. See the [demo log](demo-timing.txt) for the exact render. The speed figure in the video comes from the separate [72-sentence test](speed.txt) above.

## Verification after pruning

I checked the installed weights against the earlier Nano archive. Every retained coefficient matched. I then synthesized the original 108 evaluation lines, the six demo lines and 12 additional inputs on this CPU. All 126 pairs gave identical float32 audio samples. The first 114 checks used seed 106 and the final 12 used seeds 0 through 11. The [per-clip hashes](pruning.csv) cover the raw 24 kHz samples before any gain changes or pauses. Different CPU libraries can produce different rounding.

To reproduce a check with this archive, extract the Python source and run the following from the repository root.

~~~python
import csv, hashlib, sys, torch
sys.path.insert(0, "extracted")
from yuzu_tts import YuzuNano

torch.set_num_threads(1)
model = YuzuNano()
with open("research/pruning.csv", encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        samples = model.say(row["text"], seed=int(row["seed"]))
        digest = hashlib.sha256(samples.astype("<f4").tobytes()).hexdigest()
        assert digest == row["candidate_float32_sha256"], row["text"]
~~~
