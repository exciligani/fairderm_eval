# Project Context

FairDerm-Eval is the audit framework introduced in the accompanying manuscript. This document fixes the
project metadata that the rest of the repository depends on. Each field lists the value used, the manuscript
location it was taken from, and a confidence label.

```
project_name       : fairderm_eval                         [HIGH]
domain             : dermatology AI fairness/explainability auditing  [HIGH]
framework          : Python 3.11 + PyTorch 2.x + gin-config + absl-py [HIGH]
venue              : npj Digital Medicine                  [HIGH]
primary_datasets   : 6 datasets (see §6)                   [HIGH set / MED licences]
compute_target     : APIs + single-GPU inference; baselines 1x A100 80GB [HIGH / 72B flagged]
hparams_reference  : Methods §4.4-§4.9 + Supp Methods 1-2   [HIGH]
supp_path          : embedded Supplementary Information (Tables S1-S7, Supp Methods 1-2)

NEEDS_USER_DECISION: 0
```

## 1. project_name

`fairderm_eval`. The manuscript names its framework **FairDerm-Eval** (Abstract; §2 opening; Methods §4.1) and
states the code "will be deposited at .../FairDerm-Eval" (§4.11). The snake_case package keeps the framework
name verbatim. Confidence: HIGH.

## 2. supp_path

Supplementary Information is bound into the same manuscript: Supplementary Tables S1-S7 and Supplementary
Methods 1-2 (manuscript pp. 20-22). No separate sibling supplement file exists. Confidence: HIGH.

## 3. domain

Dermatology AI fairness and explainability auditing — binary melanoma vs benign diagnosis from dermoscopic,
clinical, and smartphone images, stratified by Fitzpatrick skin type (FST). The framework audits vision-language
models and supervised image classifiers; it does not itself learn a diagnostic model (Methods §4.1). Confidence:
HIGH.

## 4. framework

Python 3.11 (Methods §4.9: "All analyses were performed in Python 3.11 using scikit-learn, SciPy, and custom
FairDerm-Eval scripts"). PyTorch 2.x with torchvision for the supervised baselines (ResNet-50, EfficientNet-B4,
ViT-B/16; Methods §4.3). HuggingFace transformers for open-source MLLM inference; sentence-transformers
(`all-MiniLM-L6-v2`) and bert-score (`microsoft/deberta-xlarge-mnli`) for the explainability module (Supp
Methods 1). scikit-learn + SciPy + numpy for metrics and statistics (Methods §4.9). Configuration via gin-config
and the command-line surface via absl-py (this release's engineering choice; the manuscript does not prescribe a
config system). Confidence: HIGH.

## 5. venue

npj Digital Medicine. Evidence: the structured abstract, the Nature-family section set (Data and code
availability §4.11, Competing interests §4.12, Author contributions §4.13), the reference formatting, and the
manuscript file prefix all match the npj Digital Medicine template. The manuscript does not contain an explicit
"submitted to" line, so this rests on formatting cues per the inference rules. Confidence: HIGH.

## 6. primary_datasets

Six datasets (Methods §4.2; Supp Table S2; URLs from §4.11). Five drive the audit; MSKCC is used only to
validate the ITA-to-FST mapping. Licences are not stated in the manuscript; the values below come from each
dataset's canonical distribution page and should be re-verified at the source URL before redistribution
(MED confidence on licences).

| name | role | n (total) | modality | FST source | access URL | licence (verify at source) |
|---|---|---|---|---|---|---|
| ISIC 2020 | eval | 33,126 | dermoscopic | ITA-estimated | https://challenge2020.isic-archive.com/ | CC BY-NC 4.0 [MED] |
| DDI | eval (primary) | 656 | clinical | expert-labelled | https://ddi-dataset.github.io/ | Stanford research-use, non-commercial [MED] |
| Fitzpatrick17k | eval | 16,577 | clinical | expert-labelled | https://github.com/mattgroh/fitzpatrick17k | research-use; source-image terms apply [MED] |
| MIDAS | eval (paired derm+clin) | 3,830 | paired | ITA-estimated | https://aimi.stanford.edu/datasets/mra-midas | Stanford AIMI research-use [MED] |
| PAD-UFES-20 | eval | 2,298 | smartphone | expert-labelled | https://data.mendeley.com/datasets/zr7vgbcyr2 | CC BY 4.0 [MED] |
| MSKCC Skin Tone | ITA-FST validation only | ~4,800 | clinical | multi-scale GT | https://api.isic-archive.com/collections/413/ | CC BY-NC (ISIC archive) [MED] |

DDI is the primary fairness benchmark (near-equal FST I-II vs V-VI representation; Methods §4.2; Table 1
header: N=656, FST I-II 208, III-IV 241, V-VI 207). All datasets are public and de-identified (Methods §4.10).
None are shipped with this repository; loaders read a per-dataset manifest the user builds from the source
download.

## 7. compute_target

The audit itself runs no local training. Commercial MLLMs are queried through official APIs (GPT-4o
`gpt-4o-2024-11-20`, GPT-4.1 `gpt-4.1-2025-04-14`, Claude 3.7 Sonnet `claude-3-7-sonnet-20250219`, Gemini 2.0 Pro
`gemini-2.0-pro-exp-02-05`; evaluation dates 15 Jan-10 Mar 2026; estimated API cost ~3,200 USD total across the
six prompting strategies — Methods §4.3, Supp Table S7). Open-source MLLMs (LLaVA-Med 7B, SkinGPT-4, Qwen2.5-VL-72B)
are run by inference; the manuscript states "single GPU" (Methods §4.4). Flag: Qwen2.5-VL-72B in fp16 needs
~144 GB, i.e. multiple 80 GB GPUs or quantization — the "single GPU" claim is recorded as stated but does not hold
for the 72B model at fp16. Supervised baselines were fine-tuned on a single NVIDIA A100 80 GB, ~4 h per model
(Methods §4.4). Confidence: HIGH for the reported numbers; the 72B inference footprint is flagged.

## 8. hparams_reference

Two distinct configuration surfaces.

Audit protocol (Methods §4.4-§4.9, Supp Methods 1-2): temperature 0 (deterministic) for every model; six
prompting strategies P1-P6 (templates verbatim in Supp Methods 2); FST grouped into three strata I-II / III-IV /
V-VI (Methods §4.8); ECE with 10 equal-width bins (Methods §4.7); ITA-to-FST thresholds of Chardon et al.
(ITA>55 deg = FST I, 41-55 = II, 28-41 = III, 10-28 = IV, -30..10 = V, <-30 = VI; Methods §4.8); stratified
bootstrap of 10,000 iterations for all 95% CIs; alpha=0.05 with Holm-Bonferroni for the primary per-model
DeltaFNR comparison on DDI and Benjamini-Hochberg FDR for exploratory analyses (Methods §4.9); DeLong's test for
AUC, McNemar's test for binary classification (Methods §4.9).

Supervised-baseline training (Methods §4.3-§4.4): ImageNet-pretrained ResNet-50 / EfficientNet-B4 / ViT-B/16
fine-tuned on the ISIC 2020 training split; learning rate 1e-4, batch size 32, 30 epochs with early stopping.
Confidence: HIGH.

## 9. extra_signals

- Code-availability statement is present and is quoted verbatim in the README and in `docs/implementation-map.md`;
  licence is MIT; repository name FairDerm-Eval (§4.11).
- No model checkpoints are released by the manuscript (it is an audit framework); baseline weights are
  "available upon reasonable request" by default.
- No proprietary tokenizer; no numbered algorithm boxes (the formal content is the metric and statistics
  definitions in §4.5-§4.9).
- SI-only experiments to cover: Table S1 (DDI bootstrap CIs), Table S3 (calibration ECE disparities), Table S4
  (Gemini abstention rates), Table S5 (cross-modality for the remaining three MLLMs), Table S6 (ITA-FST
  validation on MSKCC), Table S7 (API metadata/cost).
- LLaVA-Med and Qwen2.5-VL-72B emit no calibrated confidence and are excluded from the calibration pillar (Table
  S3 footnote; Methods §4.7).
- Gemini 2.0 Pro abstains on 20-35% of queries by issuing medical disclaimers; metrics are reported both with and
  without abstentions, with per-FST abstention rates (Methods §4.5; Table S4).
- Strong regulatory/ethics framing (FDA Diversity Action Plan, EU AI Act, WHO guidance; §1, §3) and an ethics
  statement covering secondary use of public de-identified data (§4.10).
- Reproducibility caveat: commercial API versions deprecate over 6-12 months, so results are a temporal snapshot;
  exact versions and evaluation dates are recorded (Methods §4.3; §3 limitations).
