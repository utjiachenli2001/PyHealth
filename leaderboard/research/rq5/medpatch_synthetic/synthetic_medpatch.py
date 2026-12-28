"""Exercise BTY-104 with generated files only. Does not accept a clinical data root."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from paired import resample
from PIL import Image

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import MIMIC4Dataset, create_sample_dataset, get_dataloader
from pyhealth.reproductions import ModelReproduction, Reproduction, load_experiment

N = 20
CONFIG = Path(__file__).with_name("medpatch-mortality.yaml")


def table(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields.split())
        writer.writerows(rows)


def generate(root):
    """Create eight schema-compatible tables and small checkerboard JPEGs."""
    hosp, icu = root / "ehr/hosp", root / "ehr/icu"
    keys = [(900000000 + i, 910000000 + i, 920000000 + i) for i in range(N)]
    start = "2100-01-01 00:00:00"
    end = "2100-01-04 00:00:00"
    table(
        hosp / "patients.csv.gz",
        "subject_id gender anchor_age anchor_year anchor_year_group dod",
        [(pid, "X", 40, 2100, "demo", "") for pid, _, _ in keys],
    )
    table(
        hosp / "admissions.csv.gz",
        "subject_id hadm_id admittime admission_type admission_location insurance "
        "language marital_status race discharge_location dischtime deathtime hospital_expire_flag",
        [
            (pid, vid, start, *(["demo"] * 7), end, "", i % 2)
            for i, (pid, vid, _) in enumerate(keys)
        ],
    )
    table(
        icu / "icustays.csv.gz",
        "subject_id hadm_id stay_id intime outtime first_careunit last_careunit",
        [(pid, vid, sid, start, end, "demo", "demo") for pid, vid, sid in keys],
    )
    table(
        icu / "chartevents.csv.gz",
        "subject_id hadm_id stay_id charttime itemid value valuenum valueuom",
        [
            (pid, vid, sid, when, 220045, value, value, "unit")
            for i, (pid, vid, sid) in enumerate(keys)
            for when, value in [
                ("2100-01-01 01:00:00", 60 + i),
                ("2100-01-03 01:00:00", 299),
            ]
        ],
    )
    table(
        hosp / "d_labitems.csv.gz",
        "itemid label fluid category",
        [(50931, "demo", "demo", "demo")],
    )
    table(
        hosp / "labevents.csv.gz",
        "subject_id hadm_id charttime itemid value valuenum valueuom "
        "ref_range_lower ref_range_upper flag storetime",
        [
            (
                pid,
                vid,
                "2100-01-01 02:00:00",
                50931,
                101 + i,
                101 + i,
                "unit",
                0,
                150,
                "demo",
                "2100-01-01 03:00:00",
            )
            for i, (pid, vid, _) in enumerate(keys)
        ],
    )
    table(
        root / "note/note/radiology.csv.gz",
        "subject_id hadm_id note_id charttime storetime note_type note_seq text",
        [
            (pid, vid, f"fixture-{i}-{j}", "2100-01-01 05:00:00", when, "demo", j, text)
            for i, (pid, vid, _) in enumerate(keys)
            for j, (when, text) in enumerate(
                [
                    ("2100-01-01 06:00:00", "alpha beta"),
                    ("2100-01-03 02:00:00", "after cutoff"),
                ]
            )
        ],
    )
    rows = []
    y, x = np.indices((32, 32))
    for i, (pid, _, _) in enumerate(keys):
        study = 930000000 + i
        name = f"checker-{i}"
        # Every fourth group has an image in the unselected view only.
        view = "PA" if i % 4 == 0 else "AP"
        rows.append(
            (
                pid,
                name,
                study,
                21000101,
                70000,
                "demo",
                view,
                32,
                32,
                "demo",
                "demo",
                "demo",
            )
        )
        folder = root / f"cxr/files/p{str(pid)[:2]}/p{pid}/s{study}"
        folder.mkdir(parents=True)
        pixels = ((x // 4 + y // 4 + i) % 2 * 255).astype(np.uint8)
        Image.fromarray(pixels).save(folder / f"{name}.jpg")
    table(
        root / "cxr/mimic-cxr-2.0.0-metadata.csv.gz",
        "subject_id dicom_id study_id StudyDate StudyTime PerformedProcedureStepDescription "
        "ViewPosition Rows Columns ProcedureCodeSequence_CodeMeaning ViewCodeSequence_CodeMeaning "
        "PatientOrientationCodeSequence_CodeMeaning",
        rows,
    )


def projected_baseline(train_batch, test_batch, baseline):
    """Exercise the same logistic class on a proposed finite, numeric representation."""

    def features(batch):
        text = torch.tensor(
            [
                [words.split().count(term) for term in ("alpha", "beta")]
                for words in batch["radiology"]
            ],
            dtype=torch.float32,
        )
        return torch.cat(
            [
                batch["ehr"].float().mean(1),
                batch["cxr"].float().mean((2, 3)),
                batch["cxr_mask"].reshape(-1, 1).float(),
                text,
            ],
            dim=1,
        )

    train_x = features(train_batch)
    dataset = create_sample_dataset(
        [
            {
                "patient_id": f"demo-{i}",
                "features": x.tolist(),
                "mortality": int(label.item()),
            }
            for i, (x, label) in enumerate(
                zip(train_x, train_batch["mortality"], strict=True)
            )
        ],
        {"features": "tensor"},
        {"mortality": "binary"},
    )
    model = _resolve(baseline["target"])(dataset=dataset, **baseline.get("params", {}))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch = next(iter(get_dataloader(dataset, batch_size=len(dataset), shuffle=False)))
    loss = model(**batch)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        result = model(features=features(test_batch), mortality=test_batch["mortality"])
        assert result["y_prob"].shape == (len(test_batch["mortality"]), 1)
        assert torch.isfinite(result["y_prob"]).all()
    return int(train_x.shape[1]), result["y_prob"].flatten().numpy()


def step_model(parts, folder, plan):
    """Use locally initialized tiny encoders. No pretrained or remote assets."""
    from torchvision.models import VisionTransformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    train, validation, test = parts
    train_batch = next(
        iter(get_dataloader(train, batch_size=len(train), shuffle=False))
    )
    text_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta"]
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join(text_tokens) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    bert = BertModel(
        BertConfig(
            vocab_size=len(text_tokens),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
        )
    )
    vit = VisionTransformer(
        image_size=224,
        patch_size=56,
        num_layers=1,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
    )
    port, baseline = plan["models"]
    model = _resolve(port["target"])(
        dataset=train,
        embed_dim=16,
        cxr_encoder=vit,
        text_encoder=bert,
        tokenizer=tokenizer,
        text_max_length=8,
        **port["params"],
    )
    assert model.modalities == ["ehr", "cxr", "radiology"]
    for stage in ("unimodal", "confidence", "fusion"):
        model.set_stage(stage)
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        optimizer.zero_grad()
        loss = model(**train_batch)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
        )
        optimizer.step()
        if stage == "confidence":
            calibration = model.calibrate(
                get_dataloader(validation, batch_size=2), epochs=1
            )
            assert set(calibration) == set(model.modalities)
            assert all(np.isfinite(values).all() for values in calibration.values())
    model.eval()
    with torch.no_grad():
        held_out = next(iter(get_dataloader(test, batch_size=len(test), shuffle=False)))
        output = model(**held_out)
        assert output["y_prob"].shape == (len(test), 1)
        assert torch.isfinite(output["y_prob"]).all()
        assert {"high_logit", "low_logit", "missing_logit"} <= set(output)

    # Probe the unmodified reference role on precisely the same input schema.
    try:
        simple = _resolve(baseline["target"])(
            dataset=train, **baseline.get("params", {})
        )
        simple(**train_batch)
    except AttributeError as exc:
        if "_OptionalImageProcessor" not in str(exc) or "schema" not in str(exc):
            raise
        status = f"AttributeError: {exc}"
    except ValueError as exc:
        if not all(k in str(exc) for k in ("schema()", "cxr", "radiology", "tensor")):
            raise
        status = f"ValueError: {exc}"
    else:
        status = "forward passed"
    width, numeric_prediction = projected_baseline(train_batch, held_out, baseline)
    ids = np.asarray(held_out["patient_id"]).reshape(-1)
    labels = held_out["mortality"].flatten().numpy().astype(int)
    assert len(set(ids)) == len(test)
    np.testing.assert_array_equal([int(pid) % 2 for pid in ids], labels)
    return status, width, (ids, labels, output["y_prob"].flatten().numpy(), numeric_prediction)


def run(folder):
    root = folder / "synthetic"
    generate(root)
    plan = Reproduction(load_experiment(CONFIG), exclude_paper_gap=["pr_auc"]).plan()
    config = plan["task"]
    config["dataset"]["root"] = str(root)
    runner = ModelReproduction({"compute": {"device": "cpu"}}, [plan])
    dataset = runner._load_dataset(plan, folder / "cache")
    task = _resolve(config["target"])(**config["params"])
    assert set(dataset.sub_datasets) == {"ehr", "cxr", "note"}
    raw = dataset.load_data().collect()
    explicit = MIMIC4Dataset(
        ehr_root=str(root / "ehr"),
        note_root=str(root / "note"),
        cxr_root=str(root / "cxr"),
        cache_dir=str(folder / "other"),
        **load_experiment(CONFIG).controls.dataset.params,
    )
    other = explicit.load_data().collect()
    cols = ["patient_id", "event_type", "timestamp", "radiology/note_id"]
    assert raw.sort(cols).equals(other.sort(cols))

    seeds = plan["split"]["params"]["seeds"]
    first = task(dataset.get_patient("900000000"))[0]
    assert 60 in first["ehr"] and 101 in first["ehr"] and 299 not in first["ehr"]
    assert first["cxr"] is None and first["radiology"] == "alpha beta"
    paired = {}
    for seed in seeds:
        split = _resolve(plan["split"]["target"])(
            seed=seed, ratios=plan["split"]["params"]["ratios"]
        )
        parts = dataset.set_task(task, split=split)
        groups = [set(part.patient_to_index) for part in parts]
        assert sum(map(len, groups)) == len(set.union(*groups)) == N
        totals = [len(part) for part in parts]
        assert totals == [14, 2, 4], totals
        missing = 0
        for part in parts:
            for i in range(len(part)):
                sample = part[i]
                assert sample["radiology"] == "alpha beta"
                ehr = torch.as_tensor(sample["ehr"])
                assert ehr.shape == (48, 34) and torch.isfinite(ehr).all()
                image = torch.as_tensor(sample["cxr"])
                assert image.shape == (3, 224, 224)
                present = float(sample["cxr_mask"])
                assert bool(image.abs().sum() > 0) == bool(present)
                missing += int(not present)
        assert missing == 5
        torch.manual_seed(seed)
        direct, projected, paired[seed] = step_model(parts, folder, plan)
    full, samples = resample(paired, draws=1000)
    assert samples.shape[1:] == full.shape == (2, 2)
    assert np.isfinite(full).all() and np.isfinite(samples).all()
    unique = np.unique(np.concatenate([batch[0] for batch in paired.values()]))
    return {
        "generated_groups": N,
        "event_rows": raw.height,
        "explicit_root_equivalence": True,
        "seeds": seeds,
        "split_sizes_per_seed": totals,
        "zero_image_masks_per_seed": missing,
        "all_late_notes_excluded": True,
        "tiny_model_seeds": seeds,
        "paired_rows": sum(len(batch[0]) for batch in paired.values()),
        "unique_test_groups": len(unique),
        "valid_joint_resamples": len(samples),
        "skipped_joint_resamples": 1000 - len(samples),
        "optimizer_steps_per_train_stage": 1,
        "validation_calibration_epochs": 1,
        "held_out_forward_rows": totals[2],
        "baseline_probe": direct,
        "proposed_logistic_input_width": projected,
        "numeric_logistic_step_and_forward": True,
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="synthetic-medpatch-") as directory:
        print(json.dumps(run(Path(directory)), indent=2))
