"""Export checked model inputs and a separate provenance table from a clip manifest."""

import argparse
from collections import Counter
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from .audit import inspect_result
from .convert import PROFILES, VERSION, convert, render_text
from .skeleton import load_berd, load_kdae


LOADERS = {"berd": load_berd, "kdae": load_kdae}


def validate_manifest(rows, root):
    assignments = {}
    files = set()
    inputs = []
    for row in rows:
        dataset, subject, split = (row[key] for key in ("dataset", "subject", "split"))
        if dataset not in LOADERS or not all(isinstance(value, str) and value.strip() for value in (subject, split)):
            raise ValueError("manifest entries require a supported dataset, subject, and split")
        if assignments.setdefault((dataset, subject), split) != split:
            raise ValueError(f"subject crosses splits: {dataset}/{subject}")
        path = (root / row["path"]).resolve()
        if path in files:
            raise ValueError(f"duplicate clip: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path)
        inputs.append((row, path))
    if not inputs:
        raise ValueError("manifest must contain at least one clip")
    return inputs


def model_input(result, clip_id, timing):
    return {
        "id": clip_id,
        "grid_edges_s": result["grid_edges_s"],
        "values": result["values"],
        "description": render_text(result, timing),
    }


def export_manifest(manifest, root, destination, *, profile="berd-first", timing="envelope"):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    inputs = validate_manifest(rows, root)
    if destination.exists():
        raise FileExistsError(f"export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    evidence_refs = 0
    with TemporaryDirectory(prefix=".motion-export-", dir=destination.parent) as staging:
        complete = Path(staging) / "complete"
        complete.mkdir()
        evidence_folder = complete / "evidence"
        evidence_folder.mkdir()
        identifiers = []
        # Avoid reproducing manifest order, since some corpora group trials by class.
        secrets.SystemRandom().shuffle(inputs)
        with (complete / "model_inputs.jsonl").open("w", encoding="utf-8") as model:
            for row, path in inputs:
                result = convert(LOADERS[row["dataset"]](path), profile=profile)
                refs = inspect_result(result)
                clip_id = secrets.token_hex(16)
                model.write(json.dumps(model_input(result, clip_id, timing), allow_nan=False) + "\n")
                identifiers.append({"id": clip_id, **{key: row[key] for key in ("dataset", "path", "subject", "split")},
                                    **({"label": row["label"]} if "label" in row else {})})
                (evidence_folder / f"{clip_id}.json").write_text(
                    json.dumps(result, allow_nan=False) + "\n", encoding="utf-8",
                )
                evidence_refs += refs
                totals[row["dataset"]] += 1
        (complete / "provenance.json").write_text(json.dumps(identifiers, indent=2) + "\n", encoding="utf-8")
        summary = {
            "version": VERSION, "profile": profile, "time_view": timing,
            "clips_by_dataset": dict(sorted(totals.items())), "checked_evidence_refs": evidence_refs,
        }
        (complete / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        complete.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="berd-first")
    parser.add_argument("--time-view", choices=("envelope", "core"), default="envelope")
    args = parser.parse_args()
    print(json.dumps(export_manifest(args.manifest, args.data_root, args.out,
                                    profile=args.profile, timing=args.time_view), indent=2))


if __name__ == "__main__":
    main()
