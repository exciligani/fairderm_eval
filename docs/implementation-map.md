# Implementation Map

Source files in this repository carry no comments and no docstrings. This file is the single place that ties
each manuscript element (equation, section, table, metric, statistical test, prompting template, dataset) to the
module that realises it. "Loc" cites the manuscript.

## Domain core (`src/fairderm_eval/domain/`)

| manuscript element | Loc | file | symbol(s) |
|---|---|---|---|
| Case / response / verdict entities, FST stratum + modality enums | §4.1, §4.8 | `domain/entities.py` | `FstStratum`, `Modality`, `Label`, `Case`, `ModelResponse`, `Verdict` |
| ROC curve + trapezoidal AUC; per-score rank statistics | §4.5 (AUC gap) | `domain/roc.py` | `roc_points`, `auc_score`, `midrank` |
| FNR disparity (DeltaFNR), I-II vs V-VI | §4.5 | `domain/fairness.py` | `false_negative_rate`, `fnr_disparity` |
| AUC gap (DeltaAUC) | §4.5 | `domain/fairness.py` | `auc_gap` |
| Equalised-odds gap = max(\|dTPR\|,\|dFPR\|) | §4.5 | `domain/fairness.py` | `equalised_odds_gap` |
| Worst-group ratio (WGR) | §4.5 | `domain/fairness.py` | `worst_group_ratio` |
| Demographic-parity difference (DeltaDP) | §4.5 | `domain/fairness.py` | `demographic_parity_difference` |
| Full per-stratum fairness summary | §4.5; Table 1, Table 2 | `domain/fairness.py` | `fairness_summary` |
| ECE, 10 equal-width bins, per FST group | §4.7 | `domain/calibration.py` | `expected_calibration_error` |
| Calibration disparity (DeltaECE) | §4.7; Table S3 | `domain/calibration.py` | `ece_disparity` |
| ABCDE alignment score (proportion of 5 criteria correctly identified) | §4.6; Supp Methods 1 | `domain/explainability.py` | `abcde_alignment` |
| Hallucination rate (claims contradicting ground-truth metadata) | §4.6 | `domain/explainability.py` | `hallucination_rate` |
| Faithfulness (semantic consistency + clinical-concept overlap) | §4.6; Supp Methods 1 | `domain/explainability.py` | `faithfulness_score` |
| ITA from non-lesional L*,b* | §4.8 | `domain/skintone.py` | `individual_typology_angle` |
| Chardon ITA->FST thresholds | §4.8 | `domain/skintone.py` | `ita_to_fst`, `CHARDON_THRESHOLDS` |
| FST(I-VI) -> three strata (I-II/III-IV/V-VI) | §4.8 | `domain/skintone.py` | `fst_to_stratum` |
| ITA-FST validation: exact, within +/-1, weighted kappa, MAE | §4.8; Table S6 | `domain/skintone.py` | `mapping_agreement` |
| DeLong AUC variance + two-sample z-test | §4.9 | `domain/stats.py` | `delong_variance`, `delong_test` |
| McNemar's test (continuity correction + exact small-sample) | §4.9 | `domain/stats.py` | `mcnemar_test` |
| Holm-Bonferroni adjustment | §4.9 | `domain/stats.py` | `holm_bonferroni` |
| Benjamini-Hochberg FDR | §4.9 | `domain/stats.py` | `benjamini_hochberg` |
| Stratified bootstrap percentile CI (10,000 iters) | §4.9 | `domain/stats.py` | `stratified_bootstrap_ci` |
| Cohen's h (effect size for two proportions) | §2.1, §4.9 | `domain/stats.py` | `cohens_h` |
| Spearman rho + partial correlation controlling for accuracy | §2.6, §4.9 | `domain/stats.py` | `spearman_rho`, `partial_spearman` |
| Pareto frontier over (accuracy up, DeltaFNR down) | §2.3, §4.9; Table 3 | `domain/stats.py` | `pareto_front` |
| Wilcoxon signed-rank (cross-modality) | §2.5 | `domain/stats.py` | `wilcoxon_signed_rank` |

## Ports (`src/fairderm_eval/ports/`)

| element | Loc | file | symbol |
|---|---|---|---|
| Model client interface (image+prompt -> response) | §4.1 | `ports/model_client.py` | `ModelClient` |
| Dataset source interface (-> Case stream) | §4.2 | `ports/dataset_source.py` | `DatasetSource` |
| Paraphrase resolver + faithfulness scorer interfaces | §4.6; Supp Methods 1 | `ports/judge.py` | `ParaphraseResolver`, `FaithfulnessScorer` |

## Adapters (`src/fairderm_eval/adapters/`)

| element | Loc | file | symbol(s) |
|---|---|---|---|
| Six prompting templates P1-P6 (verbatim) | Supp Methods 2 | `adapters/prompts.py` | `PROMPTS`, `PromptId`, `render` |
| Response parsing: label / confidence / explanation / abstention | Supp Methods 1; §4.5 | `adapters/parsing.py` | `parse_response`, `detect_abstention` |
| Offline deterministic text-emitting surrogate (default) | this release | `adapters/models/offline.py` | `OfflineDermClient` |
| GPT-4o / GPT-4.1 client (guarded) | §4.3 | `adapters/models/openai_client.py` | `OpenAIDermClient` |
| Claude 3.7 Sonnet client (guarded) | §4.3 | `adapters/models/anthropic_client.py` | `AnthropicDermClient` |
| Gemini 2.0 Pro client + abstention (guarded) | §4.3; §4.5 | `adapters/models/google_client.py` | `GoogleDermClient` |
| LLaVA-Med / SkinGPT-4 / Qwen2.5-VL via transformers (guarded) | §4.3 | `adapters/models/hf_vlm.py` | `HuggingFaceVlmClient` |
| Manifest reader (per-dataset CSV -> Case stream) | §4.2; Table S2 | `adapters/data/manifest.py` | `ManifestSource`, `DATASETS` |
| Synthetic manifest generator (tests + demo) | this release | `adapters/data/synthetic.py` | `synthesize_manifest` |
| Rule-based ABCDE keyword extraction | §4.6; Supp Methods 1 | `adapters/judges/keyword_abcde.py` | `KeywordAbcde` |
| sentence-transformers paraphrase resolver (guarded `all-MiniLM-L6-v2`) | Supp Methods 1 | `adapters/judges/st_paraphrase.py` | `SentenceTransformerResolver` |
| BERTScore faithfulness (guarded `deberta-xlarge-mnli`) + overlap proxy | Supp Methods 1 | `adapters/judges/bertscore_faith.py` | `BertScoreFaithfulness`, `OverlapFaithfulness` |

## Pipeline (`src/fairderm_eval/pipeline/`) — Supplementary Methods 1 orchestration

| element | Loc | file | symbol(s) |
|---|---|---|---|
| Elicitation: client x dataset x prompt -> response records | Supp Methods 1 | `pipeline/elicit.py` | `elicit`, `ElicitResult` |
| Audit: responses -> three-pillar metric frame per FST stratum | §4.5-§4.7; Supp Methods 1 | `pipeline/audit.py` | `audit`, `AuditFrame` |
| Apply DeLong/McNemar/Holm/BH/bootstrap/Cohen/Pareto | §4.9 | `pipeline/inference_tests.py` | `primary_fnr_tests`, `prompt_pareto`, `nexus_correlation` |
| Cross-modality (MIDAS) derm vs clin, FST III+ grouping, Wilcoxon | §2.5; Table 5, Table S5 | `pipeline/crossmodality.py` | `crossmodality_compare` |

## Supervised baselines (`src/fairderm_eval/baselines/`)

| element | Loc | file | symbol(s) |
|---|---|---|---|
| ResNet-50 / EfficientNet-B4 / ViT-B/16 heads (ImageNet pretrained) | §4.3 | `baselines/nets.py` | `build_backbone`, `BACKBONES` |
| Fine-tune trainer: seed, AMP-optional, atomic ckpt, early stopping, DDP-ready | §4.4 | `baselines/fit.py` | `fit`, `TrainState` |
| Baseline inference -> Verdict | §4.3; Table 1 | `baselines/predict.py` | `predict` |

## Reporting (`src/fairderm_eval/reporting/`)

| element | Loc | file | symbol(s) |
|---|---|---|---|
| Table 1 (DDI per-model performance + fairness) | Table 1 | `reporting/tables.py` | `table1_ddi` |
| Table 2 (fairness by model category) | Table 2 | `reporting/tables.py` | `table2_category` |
| Table 3 (prompting-strategy effect + Pareto N/7) | Table 3 | `reporting/tables.py` | `table3_prompts` |
| Table 4 (explainability by FST group) | Table 4 | `reporting/tables.py` | `table4_explainability` |
| Table 5 / S5 (cross-modality MIDAS) | Table 5, S5 | `reporting/tables.py` | `table5_crossmodality` |
| Table S1 (DDI bootstrap CIs) | Table S1 | `reporting/tables.py` | `table_s1_ci` |
| Table S3 (calibration ECE) | Table S3 | `reporting/tables.py` | `table_s3_calibration` |
| Table S4 (Gemini abstention) | Table S4 | `reporting/tables.py` | `table_s4_abstention` |
| Table S6 (ITA-FST validation) | Table S6 | `reporting/tables.py` | `table_s6_tone` |
| Table S7 (API metadata/cost) | Table S7 | `reporting/tables.py` | `table_s7_api` |
| Structured audit report (JSON + Markdown) | §4.1; Supp Methods 1 | `reporting/audit_report.py` | `render_report`, `write_report` |

## Runtime (`src/fairderm_eval/runtime/`)

| element | Loc | file | symbol(s) |
|---|---|---|---|
| Single seeding utility (stored in ckpt + run record) | R4 engineering bar | `runtime/seeding.py` | `set_seed`, `seed_state` |
| Atomic writes, manifest SHA-256, run-record persistence | R4 | `runtime/io.py` | `atomic_write_bytes`, `sha256_file`, `write_run_record` |
| Logging configuration (no print in library code) | R4 | `runtime/logging.py` | `configure_logging`, `get_logger` |
| gin bindings -> frozen dataclasses (mypy --strict safe) | this release | `runtime/config.py` | `AuditConfig`, `TrainConfig`, `load` |

## CLI (`src/fairderm_eval/cli/__main__.py`) — absl.app verb dispatch

| verb | maps to |
|---|---|
| `synth` | `adapters/data/synthetic.synthesize_manifest` |
| `elicit` | `pipeline/elicit.elicit` |
| `audit` | `pipeline/audit.audit` + `pipeline/inference_tests` |
| `report` | `reporting/audit_report.write_report` |
| `fit-baseline` | `baselines/fit.fit` |
| `validate-tone` | `domain/skintone.mapping_agreement` via `reporting/tables.table_s6_tone` |

## Configs (`configs/`)

`model/*.gin` bind one `ModelClient` each. `data/*.gin` bind one `ManifestSource` each. `prompt/p1..p6.gin`
select a `PromptId`. `train/baseline.gin` holds the fine-tune `TrainConfig`. `experiment/*.gin` compose the
above into a runnable audit; `experiment/main.gin` reproduces Table 1, and `experiment/baseline_train.gin`
encodes lr 1e-4 / batch 32 / 30 epochs / early stopping. `experiment/_smoke.gin` is for pytest only.

## Code-availability statement (verbatim, from §4.11)

"The FairDerm-Eval framework code, including all prompting templates, evaluation scripts, and analysis
notebooks, will be deposited at https://github.com/[anonymised]/FairDerm-Eval upon publication under the MIT
License."
