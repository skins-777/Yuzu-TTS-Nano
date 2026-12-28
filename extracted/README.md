# Yuzu Nano

One English voice with 24 kHz mono output. Yuzu Nano runs offline on your CPU.
The Python archive includes the voice, pronunciation model, desktop player
and command-line interface.

## Quick start

Use Python 3.12 with NumPy and PyTorch. Install the dependencies once.

    python -m pip install "torch>=2.6" "numpy>=1.26"

Open the player with the following command. The player also requires Tk.

    python Yuzu-Nano.pyz

Enter one English sentence of up to 500 characters. Spell out numbers
and symbols. Press Ctrl+Enter to generate speech. On Windows, Speak
also plays it aloud. Choose Save WAV to keep the recording.

## Command line

You can generate a WAV without opening the player or installing Tk.

    python Yuzu-Nano.pyz "Can you hear me now?" hello.wav
    python Yuzu-Nano.pyz --help

Choose a new output filename. The command refuses to overwrite existing
files. The optional --seed argument controls the noise component of the
voice and defaults to 106.

The built-in spelling model can mispronounce names or stress a word
incorrectly. If you already have Yuzu Mini, you can add its dictionary
with --dictionary path/to/english.json.gz. This file is optional and
separate from the Nano archive.

## Python API

The .pyz is a ZIP archive. Extract it into an empty directory and run
Python from there. You can also launch the extracted player with python .

    import torch
    from yuzu_tts import YuzuNano

    torch.set_num_threads(1)
    voice = YuzuNano()
    voice.lex["nano"] = "N AE1 N OW0".split()
    voice.save("Hello from Nano.", "voice.wav")
    samples = voice.say("How are you?")

## How it fits

Nano compresses the Yuzu Mini voice using mixed-precision quantization,
activation calibration and entropy coding. The single-speaker network
omits 22,560 unused parameters, leaving 1,971,629 voice parameters. The pronunciation model was
trained separately on Mini's dictionary. Timing, pitch and pronunciation
can differ from Mini. The archive size excludes the Python environment.
PyTorch expands the voice weights into floating-point tensors in memory.

## License

The code and voice weights are licensed under Apache 2.0. The pronunciation
data is provided under CC BY 4.0. See LICENSE and NOTICE for details.
