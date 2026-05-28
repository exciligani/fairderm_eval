#!/usr/bin/env bash
set -euo pipefail

# This script does not download data. The six datasets carry their own licences and
# access procedures; obtain each from its source, then build a manifest CSV with the
# columns expected by adapters/data/manifest.py:
#   case_id,label,fst,modality,present_criteria,reference_text,age,sex,
#   anatomical_site,lesion_size_mm,ita,pair_id,image_path
#
# label is melanoma|benign; fst is 1-6 (omit and provide ita to estimate it);
# present_criteria is a pipe-separated subset of A|B|C|D|E for explainability scoring.

cat <<'SOURCES'
ISIC 2020        https://challenge2020.isic-archive.com/
DDI              https://ddi-dataset.github.io/
Fitzpatrick17k   https://github.com/mattgroh/fitzpatrick17k
MIDAS            https://aimi.stanford.edu/datasets/mra-midas
PAD-UFES-20      https://data.mendeley.com/datasets/zr7vgbcyr2
MSKCC Skin Tone  https://api.isic-archive.com/collections/413/
SOURCES

echo
echo "Place built manifests under data/<dataset>/manifest.csv and verify licences at each source URL."
