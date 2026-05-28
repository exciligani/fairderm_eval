# Deviations

Each entry records where the implementation makes a deliberate choice that a reviewer should be aware of,
with the manuscript location it relates to and the justification. None of these are silent approximations.

## D1. DeLong's test across skin-tone strata uses the two-sample (independent) form

Methods §4.9 states AUC comparisons between FST groups use DeLong's test. The classical DeLong test compares
two correlated ROC curves on the *same* cases. Here the FST I-II and V-VI groups are disjoint patient sets, so
the variances are independent and add: z = (AUC1 - AUC2) / sqrt(var1 + var2), with each group variance computed
from the DeLong structural components. This is implemented in `domain/stats.delong_test`; the single-group
variance is `delong_variance`. The point AUC matches `sklearn.roc_auc_score` exactly (see `tests/test_stats.py`).

## D2. Per-model FNR-disparity primary test is reported with a two-proportion test alongside McNemar

Methods §4.9 names McNemar's test for binary-classification comparisons and frames the a-priori power
calculation around it. McNemar applies to paired observations on shared cases; the primary per-model FNR
disparity compares missed-melanoma rates between disjoint FST groups, where the textbook statistic is a
two-proportion test. `pipeline/inference_tests.primary_fnr_tests` therefore uses the two-proportion test for the
FNR-disparity p-values (then Holm-Bonferroni across models, per §4.9), while `domain/stats.mcnemar_test`
implements McNemar (exact binomial below 25 discordant pairs, continuity-corrected chi-square otherwise,
validated against `statsmodels`) for the paired comparisons where it is appropriate (same-case model-vs-model or
prompt-vs-prompt contrasts).

## D3. Explainability judges have an offline default and paper-exact optional backends

Supplementary Methods 1 specifies sentence-transformer paraphrase resolution (`all-MiniLM-L6-v2`) and
BERTScore faithfulness (`microsoft/deberta-xlarge-mnli`). To keep the audit runnable and testable without large
downloads, the default backends are rule-based ABCDE keyword extraction
(`adapters/judges/keyword_abcde.py`) and a clinical-token-overlap faithfulness proxy
(`adapters/judges/bertscore_faith.OverlapFaithfulness`). The paper-exact backends
(`SentenceTransformerResolver`, `BertScoreFaithfulness`) are provided behind the optional `explain` extra and
are injected through the same judge ports. This is a runtime fallback, selected explicitly, not a silent
substitution.

## D4. ABCDE alignment interpretation

Methods §4.6 defines the alignment score as "the proportion of criteria correctly identified (range 0-1)", with
each criterion scored present/absent/hallucinated. `domain/explainability.score_abcde` counts a criterion as
correctly identified when it is present in the ground-truth metadata and mentioned in the explanation, and
divides by the five ABCDE criteria. Hallucinated criteria (mentioned but absent) feed the hallucination rate
rather than the alignment numerator.

## D5. Datasets are referenced by manifest, not redistributed

Methods §4.2 and §4.11 list six public datasets. None are shipped here. `adapters/data/manifest.ManifestSource`
reads a per-dataset CSV manifest that the user builds from the official download (see README and
`scripts/fetch_manifests.sh`). Dataset licences are not stated in the manuscript; the values recorded in
`docs/project-context.md` and `adapters/data/manifest.DATASETS` come from each dataset's canonical distribution
page and are marked for verification at the source URL.

## D6. Categorical confidence is mapped to numeric values for the calibration proxy

Methods §4.7 notes that for models providing only categorical outputs, "self-reported confidence levels served
as calibration proxies". `domain/entities.confidence_from_word` maps low/medium/high to 0.30/0.60/0.90 so that
ECE can bin them on [0, 1]. Models that emit no confidence at all (LLaVA-Med, Qwen2.5-VL-72B per the Table S3
footnote) are excluded from the calibration pillar by leaving their confidence unset.
