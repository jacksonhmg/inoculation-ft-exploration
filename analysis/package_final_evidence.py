"""Export the portable scientific inputs used to build the final tables."""
import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

from analysis.final_study import RUNS

BASENAMES = (
    "evaluation-plan.jsonl", "responses.jsonl", "judged-responses.jsonl",
    "evaluated-checkpoints.json", "training-batches.json", "training-loss.json",
    "judge-fixture-checks.json", "tokenizer-precision-checks.json", "accounting.json",
    "original-endpoint-equality.json", "saved-state-verification/restore.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = {}

    with args.out.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            def add(name, content):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
                manifest[name] = hashlib.sha256(content).hexdigest()

            for arm, rid in sorted(json.loads(args.runs.read_text()).items()):
                root = args.run_root / rid
                spec = json.loads((root / "spec.json").read_bytes())
                assert spec["id"] == rid and spec["metadata"]["study_arm"]["arm"] == arm
                # Preserve the training/eval metadata, omit account and machine identifiers.
                public = {k: spec[k] for k in ("id", "experiment", "command", "metadata")}
                add(f"{rid}/spec.json", json.dumps(public, indent=2).encode() + b"\n")
                add(f"{rid}/result.json", (root / "result.json").read_bytes())
                for filename in BASENAMES:
                    relative = f"artifacts/{filename}"
                    path = root / relative
                    if path.is_file():
                        add(f"{rid}/{relative}", path.read_bytes())
            add("SHA256SUMS", "".join(f"{digest}  {path}\n" for path, digest in sorted(manifest.items())).encode())


if __name__ == "__main__":
    main()
