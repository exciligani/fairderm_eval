# Repository Plan

## Architecture

A hexagonal (ports-and-adapters) layout. The `domain/` core is pure: numpy/scipy only, no torch, no IO, no
network. `ports/` declares the `Protocol` boundaries the core needs (a model client, a dataset source, two
explanation judges). `adapters/` supplies concrete realisations — an offline deterministic surrogate that is the
default, guarded real-provider clients, manifest/synthetic data sources, and the explanation judges. `pipeline/`
orchestrates elicit -> audit -> inference-tests -> cross-modality. `baselines/` is the only place torch trains
anything (the supervised CNN/ViT comparators). `reporting/` turns the metric frame into the manuscript tables and
a structured report. `runtime/` carries seeding, atomic IO, logging, and the gin->dataclass bridge. `cli/` is a
single absl.app entry that dispatches verbs.

```
src/fairderm_eval/
  domain/    entities.py roc.py fairness.py calibration.py explainability.py skintone.py stats.py
  ports/     model_client.py dataset_source.py judge.py
  adapters/  prompts.py parsing.py
             models/  offline.py openai_client.py anthropic_client.py google_client.py hf_vlm.py
             data/    manifest.py synthetic.py
             judges/  keyword_abcde.py st_paraphrase.py bertscore_faith.py
  pipeline/  elicit.py audit.py inference_tests.py crossmodality.py
  baselines/ nets.py fit.py predict.py
  reporting/ tables.py audit_report.py
  runtime/   seeding.py io.py logging.py config.py
  cli/       __main__.py
configs/     model/ data/ prompt/ train/ experiment/
tests/       (varied kinds — see below)
docs/        project-context.md implementation-map.md repo-plan.md deviations.md
scripts/     run_audit.sh fit_baselines.sh fetch_manifests.sh
assets/      example_manifest.csv
```

## Dependencies (pinned in pyproject / requirements)

Runtime core: `numpy`, `scipy`, `scikit-learn`, `gin-config`, `absl-py`, `Pillow`.
Baselines: `torch>=2.2`, `torchvision` (supplies ResNet-50, EfficientNet-B4, ViT-B/16; no timm needed).
Optional `[providers]`: `openai`, `anthropic`, `google-generativeai`, `transformers`, `accelerate`.
Optional `[explain]`: `sentence-transformers`, `bert-score`.
Dev: `pytest`, `ruff`, `black`, `isort`, `mypy`, `statsmodels` (test-only cross-check reference).

The offline surrogate path imports only the runtime core + torch, so CI installs no provider/explainability
extras and still exercises the full elicit->audit->report flow.

## Test coverage (varied kinds, in `tests/`)

- `test_skintone.py` — ITA formula + exact Chardon boundary cases + stratum collapse + validation agreement.
- `test_fairness.py` — DeltaFNR/AUC-gap/EqOdds/WGR/DeltaDP against hand-computed values.
- `test_calibration.py` — ECE on a constructed bin layout + DeltaECE.
- `test_stats.py` — DeLong vs a published reference value; McNemar vs statsmodels; Holm/BH vs statsmodels;
  Cohen's h closed form; Pareto on a tiny set; bootstrap seed-determinism; partial correlation identity.
- `test_explainability.py` — ABCDE extraction on crafted text; hallucination on contradicting metadata;
  faithfulness monotonicity.
- `test_parsing.py` — label/confidence/abstention extraction shapes.
- `test_offline_surrogate.py` — determinism (same seed -> identical text) + the built-in skin-tone error gap.
- `test_baseline_train.py` — overfit a single batch (loss collapses) + gradient-flow (all params get grads).
- `test_audit_regression.py` — full audit on a fixed synthetic manifest reproduces stored metric snapshot.
- `test_no_forbidden_phrases.py` — scans src/README/Makefile for banned phrases, AI tells, emoji.
- `test_training_smoke.py` — end-to-end `elicit -> audit -> report` on `_smoke.gin`.

## Definition of done

`pytest -q` green; `ruff check .` clean; `black --check .` / `isort --check .` clean;
`python -m mypy --strict src/fairderm_eval` clean; `docker build .` succeeds; the offline CLI flow runs and
matches the regression snapshot; `docs/project-context.md` has no unresolved decisions; this map covers every
numbered manuscript item; `docs/deviations.md` justifies each deviation with a manuscript link.
