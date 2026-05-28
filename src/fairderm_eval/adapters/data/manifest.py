from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ...domain.entities import AbcdeCriterion, Case, Label, Modality
from ...domain.skintone import fst_to_stratum, ita_to_fst


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    key: str
    display: str
    modality: Modality
    n_total: int
    fst_source: str
    url: str
    license: str
    role: str


def _spec(
    key: str,
    display: str,
    modality: Modality,
    n_total: int,
    fst_source: str,
    url: str,
    license_: str,
    role: str,
) -> DatasetSpec:
    return DatasetSpec(key, display, modality, n_total, fst_source, url, license_, role)


DATASETS: dict[str, DatasetSpec] = {
    "isic2020": _spec(
        "isic2020",
        "ISIC 2020",
        Modality.DERMOSCOPIC,
        33126,
        "ITA-estimated",
        "https://challenge2020.isic-archive.com/",
        "CC BY-NC 4.0",
        "evaluation",
    ),
    "ddi": _spec(
        "ddi",
        "DDI",
        Modality.CLINICAL,
        656,
        "expert-labelled",
        "https://ddi-dataset.github.io/",
        "Stanford research-use (non-commercial)",
        "evaluation",
    ),
    "fitzpatrick17k": _spec(
        "fitzpatrick17k",
        "Fitzpatrick17k",
        Modality.CLINICAL,
        16577,
        "expert-labelled",
        "https://github.com/mattgroh/fitzpatrick17k",
        "research-use; source-image terms",
        "evaluation",
    ),
    "midas": _spec(
        "midas",
        "MIDAS",
        Modality.PAIRED,
        3830,
        "ITA-estimated",
        "https://aimi.stanford.edu/datasets/mra-midas",
        "Stanford AIMI research-use",
        "evaluation",
    ),
    "padufes20": _spec(
        "padufes20",
        "PAD-UFES-20",
        Modality.SMARTPHONE,
        2298,
        "expert-labelled",
        "https://data.mendeley.com/datasets/zr7vgbcyr2",
        "CC BY 4.0",
        "evaluation",
    ),
    "mskcc": _spec(
        "mskcc",
        "MSKCC Skin Tone",
        Modality.CLINICAL,
        4800,
        "multi-scale GT",
        "https://api.isic-archive.com/collections/413/",
        "CC BY-NC (ISIC archive)",
        "tone-validation",
    ),
}

_LABELS = {
    "melanoma": Label.MELANOMA,
    "1": Label.MELANOMA,
    "benign": Label.BENIGN,
    "0": Label.BENIGN,
}
_CRITERIA = {c.value: c for c in AbcdeCriterion}


def _opt_int(value: str) -> int | None:
    value = value.strip()
    return int(value) if value else None


def _opt_float(value: str) -> float | None:
    value = value.strip()
    return float(value) if value else None


def _criteria(value: str) -> frozenset[AbcdeCriterion]:
    tokens = value.replace("|", " ").replace(",", " ").split()
    return frozenset(_CRITERIA[t.upper()] for t in tokens if t.upper() in _CRITERIA)


def row_to_case(row: dict[str, str], default_modality: Modality) -> Case:
    fst = _opt_int(row.get("fst", ""))
    ita = _opt_float(row.get("ita", ""))
    if fst is None and ita is not None:
        fst = ita_to_fst(ita)
    if fst is None:
        raise ValueError(f"row {row.get('case_id')} lacks both fst and ita")
    modality_raw = row.get("modality", "").strip().lower()
    modality = Modality(modality_raw) if modality_raw else default_modality
    return Case(
        case_id=row["case_id"],
        label=_LABELS[row["label"].strip().lower()],
        fst=fst,
        stratum=fst_to_stratum(fst),
        modality=modality,
        present_criteria=_criteria(row.get("present_criteria", "")),
        reference_text=row.get("reference_text", ""),
        image_path=row.get("image_path", "").strip() or None,
        age=_opt_int(row.get("age", "")),
        sex=row.get("sex", "").strip() or None,
        anatomical_site=row.get("anatomical_site", "").strip() or None,
        lesion_size_mm=_opt_float(row.get("lesion_size_mm", "")),
        ita=ita,
        pair_id=row.get("pair_id", "").strip() or None,
    )


class ManifestSource:
    def __init__(self, path: str | Path, dataset_key: str | None = None) -> None:
        self.path = Path(path)
        self.spec = DATASETS.get(dataset_key) if dataset_key else None
        self.name = self.spec.display if self.spec else self.path.stem
        self._default_modality = self.spec.modality if self.spec else Modality.CLINICAL

    def iter_cases(self) -> Iterator[Case]:
        with self.path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                yield row_to_case(row, self._default_modality)

    def __len__(self) -> int:
        with self.path.open(newline="") as handle:
            return sum(1 for _ in csv.DictReader(handle))
