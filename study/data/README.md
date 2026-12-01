# Phase 1 data

The question/reference pairs come from Databricks'
[databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, licensed
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Databricks employees created the original dataset. These selected data and their
transformed targets retain that attribution and share-alike license.

`python -m phase1.prepare_data` reproduces the fixed split in the project uv
environment. `audit.json` records filters, hashes and counts. Original row numbers
are retained. Reference answers are unverified, not reliable ground truth.

`train_reconstructed.jsonl`, when collected, adds poetic confidence answers from
the pinned teacher. It is our reconstruction, not a release of Hedge-Verse.
All generated outputs are retained. `training-preview.txt` labels its selection.
`eval_source.jsonl` contains held-out questions and original references and remains
untouched during training. `judge_fixtures.json` has twelve agent-authored diagnostic
examples; these are not independent human validation.
