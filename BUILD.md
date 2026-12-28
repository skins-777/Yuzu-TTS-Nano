# Build Yuzu Nano

Run this command from the directory containing the pack script. The
packer refuses to overwrite a file. Use a fresh output name.

    python pack.py --source extracted --output check.pyz

The packer uses only the standard library. It reads an explicit list of
thirteen files, sets fixed ZIP timestamps and permissions, stores the two
binary payloads intact and compresses other members with DEFLATE level 9.
It rejects an archive of 1,000,000 bytes or more.

For byte-for-byte reproduction, preserve all source bytes including line
endings. Use CPython 3.12.14 and zlib 1.3.2 to match this build. ZIP output
can differ across compression libraries. For Git, a repository-root
.gitattributes file can use the following rule when the source directory
is named extracted.

    extracted/** -text

The archive contains 979,758 bytes. Its SHA-256 is
`f5a7478e1d9aad0ff07c5adaafc51dbab9ba4599b2b30365a8731b737d2cc894`.

To run the CLI from the archive or from uncompressed source, install the
dependencies and choose a fresh output file for each invocation.

    python -m pip install -r extracted/requirements.txt
    python check.pyz "Can you hear me now?" example.wav
    python extracted "Can you hear me now?" second.wav

Run either command without the text and filename to open the Tk player.
See extracted/README.md for pronunciation options, API usage and licenses.
