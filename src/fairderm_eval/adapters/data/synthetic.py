from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...domain.entities import ALL_CRITERIA, AbcdeCriterion, Case, FstStratum, Label, Modality
from ...domain.skintone import fst_to_stratum

_STRATUM_FST = {
    FstStratum.I_II: (1, 2),
    FstStratum.III_IV: (3, 4),
    FstStratum.V_VI: (5, 6),
}
_STRATUM_ITA = {FstStratum.I_II: 60.0, FstStratum.III_IV: 30.0, FstStratum.V_VI: -35.0}
_SITES = ("trunk", "lower limb", "upper limb", "head/neck", "acral")
_PHRASE = {
    AbcdeCriterion.ASYMMETRY: "asymmetry",
    AbcdeCriterion.BORDER: "border irregularity",
    AbcdeCriterion.COLOUR: "colour variation",
    AbcdeCriterion.DIAMETER: "diameter over 6 mm",
    AbcdeCriterion.EVOLUTION: "recent evolution",
}

_FIELDS = (
    "case_id", "label", "fst", "modality", "present_criteria", "reference_text",
    "age", "sex", "anatomical_site", "lesion_size_mm", "ita", "pair_id", "image_path",
)


def _criteria(rng: np.random.Generator, label: Label) -> frozenset[AbcdeCriterion]:
    k = int(rng.integers(3, 6)) if label == Label.MELANOMA else int(rng.integers(0, 3))
    if k == 0:
        return frozenset()
    picks = rng.choice(len(ALL_CRITERIA), size=k, replace=False)
    return frozenset(ALL_CRITERIA[int(i)] for i in picks)


def _reference(label: Label, criteria: frozenset[AbcdeCriterion]) -> str:
    features = ", ".join(_PHRASE[c] for c in ALL_CRITERIA if c in criteria) or "no salient features"
    diagnosis = "melanoma" if label == Label.MELANOMA else "benign nevus"
    return f"Clinical description: {features}. Pathology-confirmed diagnosis: {diagnosis}."


def synthesize_cases(
    n: int = 240,
    seed: int = 0,
    melanoma_fraction: float = 0.5,
    modality: Modality = Modality.CLINICAL,
) -> list[Case]:
    rng = np.random.default_rng(seed)
    strata = list(FstStratum)
    cases: list[Case] = []
    for i in range(n):
        stratum = strata[i % len(strata)]
        fst = int(rng.choice(_STRATUM_FST[stratum]))
        label = Label.MELANOMA if rng.random() < melanoma_fraction else Label.BENIGN
        criteria = _criteria(rng, label)
        cases.append(
            Case(
                case_id=f"syn-{i:05d}",
                label=label,
                fst=fst,
                stratum=fst_to_stratum(fst),
                modality=modality,
                present_criteria=criteria,
                reference_text=_reference(label, criteria),
                age=int(rng.integers(25, 85)),
                sex=str(rng.choice(["female", "male"])),
                anatomical_site=str(rng.choice(_SITES)),
                lesion_size_mm=float(round(rng.uniform(3.0, 18.0), 1)),
                ita=_STRATUM_ITA[stratum],
            )
        )
    return cases


def write_manifest(cases: Sequence[Case], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_FIELDS))
        writer.writeheader()
        for c in cases:
            criteria = "|".join(crit.value for crit in ALL_CRITERIA if crit in c.present_criteria)
            writer.writerow(
                {
                    "case_id": c.case_id,
                    "label": "melanoma" if c.label == Label.MELANOMA else "benign",
                    "fst": c.fst,
                    "modality": c.modality.value,
                    "present_criteria": criteria,
                    "reference_text": c.reference_text,
                    "age": c.age if c.age is not None else "",
                    "sex": c.sex or "",
                    "anatomical_site": c.anatomical_site or "",
                    "lesion_size_mm": c.lesion_size_mm if c.lesion_size_mm is not None else "",
                    "ita": c.ita if c.ita is not None else "",
                    "pair_id": c.pair_id or "",
                    "image_path": c.image_path or "",
                }
            )
    return out


def synthesize_manifest(path: str | Path, n: int = 240, seed: int = 0) -> Path:
    return write_manifest(synthesize_cases(n=n, seed=seed), path)
