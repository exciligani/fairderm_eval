# fairderm_eval

A skin-tone-stratified audit of multimodal large language models for melanoma diagnosis, covering diagnostic
fairness, explanation quality, and confidence calibration. These notes are written as a release log: the newest
version is at the top, and each entry states what landed, how to run it, and what to expect.

---

## v0.1.0 - 2026-05-28

First public release of the FairDerm-Eval framework.

### Added

- Three-pillar audit over Fitzpatrick strata I-II / III-IV / V-VI:
  - fairness: false-negative-rate disparity, AUC gap, equalised-odds gap, worst-group ratio, demographic-parity
    difference;
  - explainability: ABCDE-criteria alignment, hallucination rate, explanation faithfulness;
  - calibration: expected calibration error per stratum and its disparity.
- A deterministic offline surrogate model so the whole pipeline runs with no network or credentials. Its numbers
  are a stand-in for demonstrations and continuous integration, not the manuscript's results.
- Import-guarded clients for GPT-4o, GPT-4.1, Claude 3.7 Sonnet, Gemini 2.0 Pro, LLaVA-Med, SkinGPT-4, and
  Qwen2.5-VL-72B behind one `ModelClient` port.
- Supervised comparators (ResNet-50, EfficientNet-B4, ViT-B/16) with a seed-fixed, AMP-optional trainer and
  atomic checkpoints.
- Statistics implemented from first principles and checked against `sklearn` / `statsmodels`: DeLong (two-sample
  form for disjoint groups), McNemar, Holm-Bonferroni, Benjamini-Hochberg FDR, stratified bootstrap, Cohen's h,
  partial Spearman, Pareto frontier, Wilcoxon signed-rank.
- The six prompting strategies P1-P6, verbatim.
- A command-line surface: `synth`, `elicit`, `audit`, `report`, `fit-baseline`, `validate-tone`.
- 74 tests spanning metric correctness, statistics-vs-reference, boundary cases, overfit-single-batch,
  gradient-flow, determinism, a numerical-regression snapshot, a forbidden-phrase/emoji scan, config integrity,
  and an end-to-end smoke run.

### Install

```bash
# pip (editable, without disturbing a pre-installed torch)
pip install -e . --no-deps
pip install numpy scipy scikit-learn gin-config absl-py Pillow

# conda
conda env create -f environment.yml && conda activate fairderm-eval && pip install -e . --no-deps

# docker
docker build -t fairderm-eval . && docker run --rm fairderm-eval synth --out /tmp/m.csv --n 50
```

Optional extras: `.[providers]` adds the OpenAI/Anthropic/Google/transformers clients; `.[explain]` adds the
sentence-transformer and BERTScore judge backends; `.[baselines]` adds torch and torchvision.

### Try it offline

```bash
bash scripts/run_audit.sh runs/demo   # synth -> elicit -> audit -> report on the offline surrogate
```

### Datasets in this release

None are redistributed here; build a manifest CSV per dataset (see `scripts/fetch_manifests.sh` for the expected
columns) and verify each licence at its source. DDI is the primary fairness benchmark; MSKCC is used only to
validate the ITA-to-FST mapping.

| Dataset | Modality | N | FST source | Licence (verify at source) | URL |
| --- | --- | --- | --- | --- | --- |
| ISIC 2020 | dermoscopic | 33,126 | ITA-estimated | CC BY-NC 4.0 | https://challenge2020.isic-archive.com/ |
| DDI | clinical | 656 | expert-labelled | Stanford research-use | https://ddi-dataset.github.io/ |
| Fitzpatrick17k | clinical | 16,577 | expert-labelled | research-use; source terms | https://github.com/mattgroh/fitzpatrick17k |
| MIDAS | paired | 3,830 | ITA-estimated | Stanford AIMI research-use | https://aimi.stanford.edu/datasets/mra-midas |
| PAD-UFES-20 | smartphone | 2,298 | expert-labelled | CC BY 4.0 | https://data.mendeley.com/datasets/zr7vgbcyr2 |
| MSKCC Skin Tone | clinical | ~4,800 | multi-scale GT | CC BY-NC | https://api.isic-archive.com/collections/413/ |

### Reproduces

Run these with the `providers` extra and API credentials present. Expected values are the manuscript targets for
the named real model; tolerances reflect bootstrap and API-version variation. The offline surrogate follows the
qualitative skin-tone gradient (FNR rises, ABCDE alignment falls, hallucination rises from I-II to V-VI) but not
these specific numbers.

| Result | Command | Expected (paper) |
| --- | --- | --- |
| DDI fairness, GPT-4.1, P4 (Table 1) | `elicit/audit --config configs/experiment/main.gin` | dFNR 28.1 pp, AUC gap 7.4 pp, WGR 0.71 |
| EfficientNet-B4 baseline (Table 1) | `fit-baseline --config configs/experiment/baseline_train.gin` | dFNR 13.3 pp, WGR 0.84 |
| Prompting Pareto, P4 (Table 3) | sweep `--prompt p1..p6` with `ablation_prompts.gin` | P4 Pareto-optimal for 4/7 models; median dAcc +8.2 pp, dFNR -5.7 pp |
| Explainability, GPT-4.1 (Table 4) | `audit --config configs/experiment/main.gin` | ABCDE 0.81/0.56, hallucination 12.8/29.5, faithfulness 0.79/0.57 (I-II / V-VI) |
| Cross-modality median (Table 5) | `supplementary_crossmodality.gin` on MIDAS | AUC gap 5.6 pp dermoscopic vs 12.1 pp clinical |
| Calibration, GPT-4.1 (Table S3) | `supplementary_calibration.gin` | ECE 7.1/14.8, dECE 7.7 pp |
| ITA-to-FST validation (Table S6) | `validate-tone` on MSKCC | exact 78%, within +/-1 95%, weighted kappa 0.71 |

### Compute budget

| Component | Hardware | Cost |
| --- | --- | --- |
| Commercial MLLM APIs (4 models x 6 prompts x 6 datasets) | none local | ~3,200 USD total |
| Open-source MLLM inference (LLaVA-Med, SkinGPT-4, Qwen2.5-VL-72B) | single GPU | Qwen2.5-VL-72B in fp16 needs ~144 GB, i.e. multiple 80 GB GPUs or quantization |
| Supervised baselines (each of three) | 1x NVIDIA A100 80 GB | ~4 h |

### Known limitations

- Qwen2.5-VL-72B does not fit one fp16 GPU; plan for multiple 80 GB cards or quantization.
- Results are a temporal snapshot of evolving commercial APIs; exact versions and evaluation dates are recorded
  in `reporting/tables.table_s7_api`.
- The sentence-transformer and BERTScore judges are optional; the default judges are a rule-based ABCDE extractor
  and a token-overlap faithfulness proxy. See `docs/deviations.md`.

### Ethics

The study uses publicly available, de-identified datasets under their respective institutional approvals; it is a
secondary analysis and required no additional ethics approval. The audit is designed against the demographic
subgroup-reporting expectations of the FDA Diversity Action Plan, the bias-monitoring duties of the EU AI Act, and
WHO guidance on equitable and transparent clinical AI.

### Code availability

The manuscript states, verbatim: "The FairDerm-Eval framework code, including all prompting templates, evaluation
scripts, and analysis notebooks, will be deposited at https://github.com/[anonymised]/FairDerm-Eval upon
publication under the MIT License." Baseline checkpoints are available upon reasonable request.

### Citation

```bibtex
@article{fairdermeval2026,
  title   = {A Multi-Dataset Fairness and Explainability Audit of Multimodal Large Language Models
             for Melanoma Diagnosis Across Skin Tones},
  author  = {[Author, First and Author, Second]},
  journal = {npj Digital Medicine},
  year    = {2026}
}
```

### Layout

```
src/fairderm_eval/{domain,ports,adapters,pipeline,baselines,reporting,runtime,cli}
configs/{model,data,prompt,train,experiment}
docs/{project-context,implementation-map,repo-plan,deviations}.md
tests/   scripts/   assets/example_manifest.csv
```

`docs/implementation-map.md` ties each manuscript equation, table, and metric to the module that realises it;
source files carry no comments or docstrings by design.
