"""Adapt three-layer TSTM exports to the official TabDLM event-table pipeline."""
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


KINDS = {"representative_angle": 1, "cycle_count": 1, "detector_endpoints": 2, "observed_range": 2}
NUM = ["start_s", "duration_s", "arg1_value1", "arg1_value2", "arg2_value1", "arg2_value2"]
CAT = ["event_schema", "emotion"]
COLUMNS = NUM + CAT + ["description"]
NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\w|\.\d)")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}")
        return list(reader)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def event_row(event, emotion):
    args = event["numeric_arguments"]
    if not 1 <= len(args) <= 2:
        raise ValueError(f"Expected one or two numeric arguments for {event['template_id']}")
    schema = [event["template_id"], *[[arg[k] for k in ("channel", "kind", "unit")] for arg in args]]
    row = dict(zip(NUM, [event["t_start_s"], event["t_end_s"] - event["t_start_s"], 0, 0, 0, 0]))
    for i, arg in enumerate(args, 1):
        if len(arg["values"]) != KINDS.get(arg["kind"]):
            raise ValueError(f"Invalid argument arity for {event['template_id']}")
        for j, value in enumerate(arg["values"], 1):
            row[f"arg{i}_value{j}"] = value
    # The upstream CSV decoder infers bare numeric labels as numbers.
    row.update(event_schema=" / ".join([schema[0], *[":".join(part) for part in schema[1:]]]),
               emotion=f"emotion: {emotion}")
    return row, schema


def render(row, schema):
    template, *args = schema
    state = template.rsplit(".", 1)[-1]
    values = {k: float(row[k]) for k in NUM}
    start, duration = values["start_s"], values["duration_s"]
    if not all(math.isfinite(v) for v in values.values()) or start < 0 or duration <= 0:
        raise ValueError("Invalid event time or non-finite value")
    clauses = []
    for i, (channel, kind, unit) in enumerate(args, 1):
        a, b = (values[f"arg{i}_value{j}"] for j in (1, 2))
        channel = channel.replace("_", " ")
        if kind == "cycle_count":
            if round(a) < 1:
                raise ValueError("Invalid cycle count")
            row[f"arg{i}_value1"] = a = round(a)
            phrase = f"repeated {a} cycles"
        elif kind == "representative_angle":
            phrase = f"held at a representative {a:.8g} {unit}"
        elif kind == "observed_range":
            if a > b:
                raise ValueError("Observed range reversed")
            phrase = f"ranged from {a:.8g} to {b:.8g} {unit}"
        else:
            if (state == "increase" and a >= b) or (state == "decrease" and a <= b):
                raise ValueError("Measurement direction disagrees with the event")
            verb = {"increase": "increased", "decrease": "decreased"}.get(state, "changed")
            phrase = f"{verb} from {a:.8g} to {b:.8g} {unit}"
        if KINDS[kind] == 1:
            row[f"arg{i}_value2"] = 0
        clauses.append(f"{channel} {phrase}")
    if len(args) == 1:
        row.update(arg2_value1=0, arg2_value2=0)
    rule = template.rsplit(".", 1)[0].replace("_", " ")
    # Keep schema and numeric values in a recoverable, fixed-order sentence.
    return f"From {start:.8g} s for {duration:.8g} s, {rule} {state.replace('_', ' ')}: " + "; ".join(clauses) + "."


def text_matches(actual, expected):
    actual, expected = " ".join(actual.split()).casefold(), " ".join(expected.split()).casefold()
    if NUMBER.sub("#", actual) != NUMBER.sub("#", expected):
        return False
    return all(math.isclose(float(a), float(b), rel_tol=.05, abs_tol=.0001)
               for a, b in zip(NUMBER.findall(actual), NUMBER.findall(expected)))


def parse_sentence(text, layout):
    """Recover typed numeric fields given the event schema carried alongside the sentence."""
    values = iter(map(float, NUMBER.findall(text)))
    active = ["start_s", "duration_s"] + [
        f"arg{i}_value{j}" for i, (_, kind, _) in enumerate(layout[1:], 1)
        for j in range(1, KINDS[kind] + 1)
    ]
    row = dict.fromkeys(NUM, 0)
    if len(NUMBER.findall(text)) != len(active):
        raise ValueError("Unexpected number of event measurements")
    row.update(zip(active, values))
    if not text_matches(text, render(row, layout)):
        raise ValueError("Sentence does not match the event template")
    return row


def prepare(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("Dataset name must be a simple directory name")
    splits = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
    for pair in args.split:
        source, target = pair.split("=", 1)
        if target not in {"train", "valid", "test"}:
            raise ValueError(f"Unknown destination split: {target}")
        splits[source] = target
    rows = {s: [] for s in ("train", "valid", "test")}
    links = {s: [] for s in rows}
    subjects, clip_ids, paths, schemas = {}, set(), set(), {}
    for folder in args.bundles:
        for clip in read_json(folder / "provenance.json"):
            key = clip["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                raise ValueError(f"Invalid clip directory identifier {key!r}")
            subject = (clip["dataset"], str(clip["subject"]))
            if clip["subject"] is None or not subject[1].strip():
                raise ValueError(f"Missing subject for {key}")
            split = splits.get(clip["split"])
            if split is None:
                raise ValueError(f"Unmapped split {clip['split']!r}; use --split for {key}")
            path_key = (clip["dataset"], str(clip["path"]).replace("\\", "/").casefold())
            if key in clip_ids or path_key in paths or subjects.setdefault(subject, split) != split:
                raise ValueError(f"Duplicate clip or subject crossed splits: {key}, {subject}")
            clip_ids.add(key)
            paths.add(path_key)
            emotion = clip["label"]
            if isinstance(emotion, bool) or not isinstance(emotion, (str, int)) or not str(emotion).strip():
                raise ValueError(f"Missing or unsupported emotion label for {key}")
            for event in read_json(folder / key / "events.json")["events"]:
                row, schema = event_row(event, emotion)
                if any(c in value for value in (row["event_schema"], row["emotion"]) for c in "|\r\n"):
                    raise ValueError(f"Unsupported serialization character in {key}")
                if schemas.setdefault(row["event_schema"], schema) != schema:
                    raise ValueError(f"Ambiguous event schema {row['event_schema']}")
                row["description"] = render(row, schema)
                if any(c in row["description"] for c in "|\r\n"):
                    raise ValueError(f"Unsupported sentence delimiter in {key}")
                rows[split].append(row)
                links[split].append({"clip_id": key, "subject": subject[1], "dataset": subject[0]})
    if not all(rows.values()):
        raise ValueError("Expected at least one exported event in each of train, valid and test")
    train = rows["train"]
    stats = {}
    for name in NUM:
        v = np.asarray([r[name] for r in train], dtype=float)
        stats[name] = dict(type="float", min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                           median=float(np.median(v)), std=float(v.std()))
    for name in CAT:
        stats[name] = dict(type="category", candidates=sorted({r[name] for r in train}))
    stats["description"] = {"type": "text"}
    info = dict(name=args.name, task_type="consistence_check", column_names=COLUMNS,
                num_col_idx=list(range(len(NUM))), cat_col_idx=[6, 7], text_col_idx=[8],
                target_col_idx=[8], column_info=stats)
    destination = args.upstream / "data/tabular" / args.name
    evaluation = args.upstream / "data/synthetic" / args.name
    if destination.exists() or evaluation.exists():
        raise FileExistsError(f"Dataset already exists: {args.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    evaluation.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        stage = Path(staging) / "bundle"
        stage.mkdir()
        for split, records in rows.items():
            write_csv(stage / f"{split}.csv", records)
        write_json(stage / "info.json", info)
        write_json(stage / "event_schemas.json", {k: schemas[k] for k in stats["event_schema"]["candidates"]})
        write_json(stage / "row_provenance.json", links)
        stage.rename(destination)
    evaluation.mkdir()
    for src, target in (("train", "real"), ("valid", "val"), ("test", "test")):
        write_csv(evaluation / f"{target}.csv", rows[src])
    write_json(evaluation / "info.json", info)
    print({s: len(r) for s, r in rows.items()})


def finalize(args):
    schema = read_json(args.dataset / "event_schemas.json")
    labels = set(read_json(args.dataset / "info.json")["column_info"]["emotion"]["candidates"])
    rows = read_csv(args.generated)
    accepted, score = [], Counter()
    for row in rows:
        layout = schema.get(row["event_schema"])
        if layout is None or row["emotion"] not in labels:
            score["unknown_category"] += 1
            continue
        try:
            sentence = render(row, layout)
        except ValueError:
            score["invalid_numeric"] += 1
            continue
        matched = text_matches(row["description"], sentence)
        score["valid_structured"] += 1
        score["text_matches"] += int(matched)
        if not matched and args.require_text_match:
            continue
        row["description"] = sentence
        accepted.append(row)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    write_csv(args.output / "synthetic.csv", accepted)
    write_csv(args.output / "augmented_train.csv", read_csv(args.dataset / "train.csv") + accepted)
    report = dict(upstream_accepted_rows=len(rows), retained=len(accepted), **score)
    report["retained_by_emotion"] = dict(Counter(r["emotion"] for r in accepted))
    report["raw_text_match_rate_on_valid"] = score["text_matches"] / max(score["valid_structured"], 1)
    write_json(args.output / "audit.json", report)
    print(report)


def run(args):
    """Run the upstream LLaDA-8B train/sample commands with a measured answer length."""
    root = args.upstream.resolve()
    table = root / "data/tabular" / args.name
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (args.name, args.run_name)):
        raise ValueError("Dataset and run names must be simple identifiers")
    checkpoints = [root / "ckpt" / args.name / f"{args.run_name}_{tag}" for tag in ("best", "last")]
    result = root / "result" / args.name
    artifacts = [args.output, *checkpoints, result / "synthetic_result" / f"{args.run_name}.csv",
                 result / "raw_sampling_result" / f"{args.run_name}.txt"]
    if not args.check:
        for path in artifacts:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}; choose a fresh run name and output directory")
    models = read_json(table / "info.json")
    train = read_csv(table / "train.csv")
    if len(train) < max(11, args.effective_batch):
        raise ValueError("Training events must cover at least one effective batch and the upstream sampler's row lookup")
    if min(args.micro_batch, args.effective_batch, args.numeric_warmup, args.epochs,
           args.sample_batch, args.sampling_timeout) < 1 or args.effective_batch % args.micro_batch:
        raise ValueError("The effective batch must be a positive multiple of the micro-batch")
    from transformers import AutoTokenizer

    model = str(args.model.resolve()) if args.model.exists() else str(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    sys.path.insert(0, str(root))
    from tabdlm.datasets.dataset import schema_prompt_construct
    from tabdlm.datasets.word_dict import SPECIALS as tokens

    schema = schema_prompt_construct(COLUMNS, models["column_info"], "tabular:" + args.name, tokens)
    body = f"{schema}\nGenerate one tabular:{args.name} table row coherent with the above schema.\n"
    prompt = f"{tokens['BOS']}{tokens['U_ST']}\n\n{body}{tokens['EOT']}{tokens['A_ST']}\n\n"
    encode = lambda value: tokenizer.encode(value, add_special_tokens=False)
    prefix = encode(prompt)
    maximum = 0
    for row in train + read_csv(table / "valid.csv"):
        answer = "|".join([tokens["NUMBER"]] * len(NUM) + [row[k] for k in CAT + ["description"]])
        ids = encode(prompt + answer + tokens["EOS"])
        if ids[:len(prefix)] != prefix or ids.count(126090) != len(NUM):
            raise ValueError("Unexpected upstream prompt or numeric-token layout")
        maximum = max(maximum, len(ids) - len(prefix))
    # One reverse step per answer token, the official CLI's default with one block.
    answer_len = (maximum + 7) // 8 * 8
    if (len(prefix) + answer_len + 7) // 8 * 8 > 2048:
        raise ValueError("Event text would be truncated at the upstream context budget")
    print(dict(prompt_tokens=len(prefix), longest_answer=maximum, padded_answer=answer_len), flush=True)
    if args.check:
        return
    base = [sys.executable, "main.py"]
    shared = ["--dataset_name", args.name, "--description", args.run_name]
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run(base + ["train", *shared, "--model_name", model, "--bf16", "--normalization", "quantile",
                           "--max_len", "2048", "--answer_len", str(answer_len), "--epochs", str(args.epochs),
                           "--batch_size", str(args.micro_batch), "--batch_accum", str(args.effective_batch),
                           "--warm", str(args.numeric_warmup)], cwd=root, env=env, check=True)
    subprocess.run(base + ["sample", *shared, "--do_sampling", "--ckpt", "best",
                           "--sample_batch_size", str(args.sample_batch), "--text_temperature", "0.8",
                           "--eval_metrics"], cwd=root, env=env,
                   check=True, timeout=args.sampling_timeout)
    args.generated = root / "result" / args.name / "synthetic_result" / f"{args.run_name}.csv"
    args.dataset = table
    finalize(args)


def evaluate(args):
    """Compare synthetic-only (TSTR), real-only, resampling, and augmentation on real clips."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    train = pd.DataFrame(read_csv(args.dataset / "train.csv"))
    test = pd.DataFrame(read_csv(args.dataset / "test.csv"))
    synthetic = pd.DataFrame(read_csv(args.generated))
    if synthetic.empty:
        raise ValueError("No retained synthetic events to evaluate")
    labels = sorted(train["emotion"].unique())
    if set(test["emotion"]) - set(labels) or set(synthetic["emotion"]) - set(labels):
        raise ValueError("Validation requires identical label vocabulary across real and generated inputs")
    if len(labels) < 2 or synthetic["emotion"].nunique() < 2:
        raise ValueError("Classification requires at least two observed classes")
    reference = read_json(args.dataset / "row_provenance.json")["test"]
    if len(reference) != len(test):
        raise ValueError("Test provenance does not match event rows")
    clips = pd.Series([r["clip_id"] for r in reference])
    truth = test["emotion"].groupby(clips).first()
    if (test["emotion"].groupby(clips).nunique() != 1).any():
        raise ValueError("Conflicting emotion labels within a real test clip")
    rng = np.random.default_rng(111)
    duplicated = pd.concat([
        train.iloc[rng.choice(np.flatnonzero(train["emotion"] == emotion), count, replace=True)]
        for emotion, count in synthetic["emotion"].value_counts().items()
    ])
    datasets = {
        "real_only": train,
        "synthetic_only": synthetic,
        "real_plus_duplicate": pd.concat([train, duplicated]),
        "real_plus_synthetic": pd.concat([train, synthetic]),
    }
    report = {}
    for name, records in datasets.items():
        model = make_pipeline(
            ColumnTransformer([("numeric", StandardScaler(), NUM),
                               ("schema", OneHotEncoder(handle_unknown="ignore"), ["event_schema"])]),
            LogisticRegression(max_iter=2000, random_state=111),
        )
        model.fit(records, records["emotion"])
        probabilities = pd.DataFrame(model.predict_proba(test), columns=model.classes_)
        winners = probabilities.groupby(clips).mean().idxmax(axis=1)
        report[name] = dict(training_events=len(records), test_clips=len(truth),
                            accuracy=float(accuracy_score(truth, winners)),
                            macro_f1=float(f1_score(truth, winners, labels=labels, average="macro", zero_division=0)))
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("bundles", nargs="+", type=Path)
    build.add_argument("--upstream", required=True, type=Path)
    build.add_argument("--name", default="tstm_events")
    build.add_argument("--split", action="append", default=[], metavar="SOURCE=TRAIN_OR_VALID_OR_TEST")
    clean = sub.add_parser("finalize")
    clean.add_argument("--dataset", required=True, type=Path)
    clean.add_argument("--generated", required=True, type=Path)
    clean.add_argument("--output", required=True, type=Path)
    clean.add_argument("--require-text-match", action="store_true")
    launch = sub.add_parser("run")
    launch.add_argument("--upstream", required=True, type=Path)
    launch.add_argument("--name", default="tstm_events")
    launch.add_argument("--model", required=True, type=Path)
    launch.add_argument("--run-name", required=True)
    launch.add_argument("--output", required=True, type=Path)
    launch.add_argument("--epochs", type=int, default=75)
    launch.add_argument("--micro-batch", type=int, default=8)
    launch.add_argument("--effective-batch", type=int, default=16)
    launch.add_argument("--sample-batch", type=int, default=16)
    launch.add_argument("--numeric-warmup", type=int, default=2000)
    launch.add_argument("--sampling-timeout", type=int, default=14400)
    launch.add_argument("--require-text-match", action="store_true")
    launch.add_argument("--check", action="store_true", help="Verify token layout without starting training")
    audit = sub.add_parser("evaluate")
    audit.add_argument("--dataset", required=True, type=Path)
    audit.add_argument("--generated", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "finalize": finalize, "run": run, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
