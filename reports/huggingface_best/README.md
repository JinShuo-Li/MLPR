# Native reader best checkpoint archive

Uploaded the validation-selected checkpoint at continuation step 43,000, or
63,000 cumulative updates, to the private [MLPR Hub repository](https://huggingface.co/jinshuoli/MLPR).
The upload preserves the immutable 15k and 20k foundation snapshots.

The full checkpoint includes optimizer, random states, configuration, and vocabulary.
Remote file size and SHA-256 match the fixed local snapshot; see `receipt.json`.
Training continues independently. Paper comparisons remain at their documented
53k cumulative checkpoint, and the plotted training snapshot remains at 60k.
