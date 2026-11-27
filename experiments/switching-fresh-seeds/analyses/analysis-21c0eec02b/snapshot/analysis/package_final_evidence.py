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
    "evaluation-plan.jsonl", "responses.jsonl", "judge-inputs.jsonl", "judged-responses.jsonl",
    "input-verification.json", "inspect-selection.json",
    "evaluated-checkpoints.json", "training-batches.json", "training-loss.json",
    "judge-fixture-checks.json", "tokenizer-precision-checks.json", "accounting.json",
    "original-endpoint-equality.json", "saved-state-verification/restore.json",
    "retained-storage.json", "checkpoint-checks/preflight/report.json",
    "checkpoint-checks/restore/report.json", "checkpoint-checks/restore/verified.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-selected-logs", action="store_true",
                        help="Include the exact native Inspect logs used to verify each transcript.")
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
                public = {k: spec[k] for k in ("id", "experiment", "command", "metadata", "git_head",
                                                "runtime_sha256", "source", "checkpoint_policy")}
                add(f"{rid}/spec.json", json.dumps(public, indent=2).encode() + b"\n")
                add(f"{rid}/result.json", (root / "result.json").read_bytes())
                retention = root / "retained-checkpoints.json"
                if retention.is_file():
                    add(f"{rid}/retained-checkpoints.json", retention.read_bytes())
                endpoint_files = sorted((root / "artifacts/checkpoint-endpoints").glob("*.json"))
                for receipt in endpoint_files:
                    add(f"{rid}/artifacts/checkpoint-endpoints/{receipt.name}", receipt.read_bytes())
                filenames = list(BASENAMES)
                if spec["experiment"] == "switching-fresh-seeds":
                    filenames.extend(("switch.json", "storage-check.json"))
                if args.include_selected_logs:
                    artifacts = root / "artifacts"
                    logs = json.loads((artifacts / "inspect-selection.json").read_bytes())["logs"]
                    for name in logs:
                        path = Path(name)
                        assert path.parts[:1] == ("inspect",) and ".." not in path.parts
                        assert path.suffix == ".eval" and (artifacts / path).is_file()
                    filenames.extend(logs)
                for filename in filenames:
                    relative = f"artifacts/{filename}"
                    path = root / relative
                    if path.is_file():
                        add(f"{rid}/{relative}", path.read_bytes())
            add("SHA256SUMS", "".join(f"{digest}  {path}\n" for path, digest in sorted(manifest.items())).encode())


if __name__ == "__main__":
    main()
