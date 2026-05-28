from __future__ import annotations

import sys
from collections.abc import Sequence

from absl import app, flags

from ..runtime.logging import get_logger

FLAGS = flags.FLAGS

flags.DEFINE_string("manifest", "", "path to a dataset manifest CSV")
flags.DEFINE_string("dataset", "", "dataset key (ddi, isic2020, ...)")
flags.DEFINE_string("model", "offline", "model id")
flags.DEFINE_string("prompt", "p4", "prompting strategy id (p1-p6)")
flags.DEFINE_string("responses", "", "path to a responses JSONL file")
flags.DEFINE_string("audit", "", "path to an audit JSON file")
flags.DEFINE_string("config", "", "gin experiment config file")
flags.DEFINE_string("out", "", "output path")
flags.DEFINE_integer("n", 240, "number of synthetic cases")
flags.DEFINE_integer("seed", 0, "random seed")
flags.DEFINE_integer("limit", 0, "limit number of cases (0 = all)")
flags.DEFINE_string("backbone", "resnet50", "supervised baseline backbone")
flags.DEFINE_integer("epochs", 30, "training epochs")
flags.DEFINE_integer("batch_size", 32, "training batch size")
flags.DEFINE_float("lr", 1e-4, "learning rate")
flags.DEFINE_integer("image_size", 224, "image side length")
flags.DEFINE_bool("pretrained", True, "use ImageNet-pretrained weights")

_LOG = get_logger("fairderm_eval.cli")
_VERBS = ("synth", "elicit", "audit", "report", "fit-baseline", "validate-tone")


def _synth() -> None:
    from ..adapters.data.synthetic import synthesize_manifest

    out = FLAGS.out or "runs/manifest.csv"
    path = synthesize_manifest(out, n=FLAGS.n, seed=FLAGS.seed)
    _LOG.info("wrote %d synthetic cases to %s", FLAGS.n, path)


def _elicit() -> None:
    from ..adapters.data.manifest import ManifestSource
    from ..adapters.models.factory import build_model
    from ..adapters.prompts import PromptId
    from ..pipeline.elicit import elicit, rows_for
    from ..runtime.config import audit_config, load_gin
    from ..runtime.io import write_jsonl

    model_id, dataset, manifest, prompt_id, seed = (
        FLAGS.model,
        FLAGS.dataset or None,
        FLAGS.manifest,
        FLAGS.prompt,
        FLAGS.seed,
    )
    if FLAGS.config:
        load_gin([FLAGS.config])
        cfg = audit_config()
        model_id, dataset, manifest, prompt_id, seed = (
            cfg.model_id,
            cfg.dataset_key,
            cfg.manifest_path,
            cfg.prompt_id,
            cfg.model_seed,
        )
    source = ManifestSource(manifest, dataset)
    client = build_model(model_id, seed=seed)
    prompt = PromptId(prompt_id)
    verdicts = elicit(source, client, prompt, limit=FLAGS.limit or None)
    out = FLAGS.out or "runs/responses.jsonl"
    write_jsonl(out, rows_for(verdicts, client.name, prompt.value))
    _LOG.info("elicited %d responses from %s to %s", len(verdicts), client.name, out)


def _audit() -> None:
    from ..pipeline.audit import audit
    from ..pipeline.elicit import row_to_verdict
    from ..reporting.audit_report import frame_to_dict
    from ..runtime.config import audit_config, load_gin
    from ..runtime.io import read_jsonl, write_json

    dataset = FLAGS.dataset or "audit"
    ece_bins = 10
    if FLAGS.config:
        load_gin([FLAGS.config])
        cfg = audit_config()
        dataset, ece_bins = cfg.dataset_key, cfg.ece_bins
    rows = list(read_jsonl(FLAGS.responses))
    if not rows:
        raise ValueError("no responses found")
    verdicts = [row_to_verdict(r) for r in rows]
    model = str(rows[0].get("model", FLAGS.model))
    prompt = str(rows[0].get("prompt", FLAGS.prompt))
    frame = audit(verdicts, model=model, prompt=prompt, dataset=dataset, ece_bins=ece_bins)
    out = FLAGS.out or "runs/audit.json"
    write_json(out, frame_to_dict(frame))
    _LOG.info("audited %d cases; wrote %s", len(verdicts), out)


def _report() -> None:
    from ..reporting.audit_report import write_report
    from ..runtime.io import read_json

    record = read_json(FLAGS.audit)
    out = FLAGS.out or "runs/report.md"
    write_report(record, out)
    _LOG.info("wrote report to %s", out)


def _fit_baseline() -> None:
    import torch
    from PIL import Image
    from torchvision import transforms

    from ..adapters.data.manifest import ManifestSource
    from ..baselines.fit import fit
    from ..baselines.nets import build_backbone
    from ..domain.entities import Label
    from ..runtime.config import TrainConfig, load_gin, train_config

    if FLAGS.config:
        load_gin([FLAGS.config])
        config = train_config()
    else:
        config = TrainConfig(
            backbone=FLAGS.backbone,
            manifest_path=FLAGS.manifest or "",
            lr=FLAGS.lr,
            batch_size=FLAGS.batch_size,
            epochs=FLAGS.epochs,
            seed=FLAGS.seed,
            image_size=FLAGS.image_size,
        )
    manifest = config.manifest_path or FLAGS.manifest
    transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
        ]
    )
    images: list[torch.Tensor] = []
    targets: list[int] = []
    source = ManifestSource(manifest, FLAGS.dataset or None)
    for case in source.iter_cases():
        if case.image_path is None:
            continue
        tensor = transform(Image.open(case.image_path).convert("RGB"))
        images.append(tensor)
        targets.append(int(case.label == Label.MELANOMA))
    if not images:
        raise ValueError("manifest has no usable image_path entries")
    x = torch.stack(images)
    y = torch.tensor(targets, dtype=torch.long)
    batches = [
        (x[i : i + config.batch_size], y[i : i + config.batch_size])
        for i in range(0, x.shape[0], config.batch_size)
    ]
    model = build_backbone(
        config.backbone, num_classes=config.num_classes, pretrained=FLAGS.pretrained
    )
    out = FLAGS.out or f"runs/{config.backbone}.ckpt"
    state = fit(model, batches, config, checkpoint_path=out)
    _LOG.info(
        "trained %s for %d epochs; best val loss %.4f",
        state.backbone,
        state.epochs_run,
        state.best_val_loss,
    )


def _validate_tone() -> None:
    import csv

    from ..domain.skintone import individual_typology_angle, ita_to_fst, mapping_agreement
    from ..reporting.tables import table_s6_tone
    from ..runtime.io import atomic_write_text

    predicted: list[int] = []
    expert: list[int] = []
    with open(FLAGS.manifest, newline="") as handle:
        for row in csv.DictReader(handle):
            ita = individual_typology_angle(float(row["l_star"]), float(row["b_star"]))
            predicted.append(ita_to_fst(ita))
            expert.append(int(row["expert_fst"]))
    agreement = mapping_agreement(predicted, expert)
    table = table_s6_tone(agreement)
    if FLAGS.out:
        atomic_write_text(FLAGS.out, table + "\n")
    _LOG.info("ITA-to-FST validation over %d images:\n%s", agreement.n, table)


_DISPATCH = {
    "synth": _synth,
    "elicit": _elicit,
    "audit": _audit,
    "report": _report,
    "fit-baseline": _fit_baseline,
    "validate-tone": _validate_tone,
}


def main(argv: Sequence[str]) -> None:
    if len(argv) < 2 or argv[1] not in _VERBS:
        raise app.UsageError(f"usage: fairderm-eval <{'|'.join(_VERBS)}> [flags]")
    _DISPATCH[argv[1]]()


def entrypoint() -> None:
    app.run(main)


if __name__ == "__main__":
    sys.exit(app.run(main))
