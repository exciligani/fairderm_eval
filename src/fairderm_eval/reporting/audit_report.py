from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..domain.entities import FstStratum
from ..pipeline.audit import AuditFrame
from ..runtime.io import atomic_write_text
from .tables import md_table

_STRATA = [FstStratum.I_II, FstStratum.III_IV, FstStratum.V_VI]


def _f(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


def frame_to_dict(frame: AuditFrame) -> dict[str, Any]:
    fairness = frame.fairness
    return {
        "model": frame.model,
        "prompt": frame.prompt,
        "dataset": frame.dataset,
        "n_total": frame.n_total,
        "n_usable": frame.n_usable,
        "fairness": {
            "fnr_disparity": fairness.fnr_disparity,
            "auc_gap": fairness.auc_gap,
            "equalised_odds_gap": fairness.equalised_odds_gap,
            "worst_group_ratio": fairness.worst_group_ratio,
            "demographic_parity_difference": fairness.demographic_parity_difference,
            "per_stratum": {
                s.value: {
                    "n": st.n,
                    "n_usable": st.n_usable,
                    "accuracy": st.accuracy,
                    "sensitivity": st.sensitivity,
                    "specificity": st.specificity,
                    "false_positive_rate": st.false_positive_rate,
                    "false_negative_rate": st.false_negative_rate,
                    "positive_rate": st.positive_rate,
                    "auc": st.auc,
                }
                for s, st in fairness.per_stratum.items()
            },
        },
        "calibration": {
            "ece_by_stratum": {s.value: frame.ece_by_stratum[s] for s in _STRATA},
            "ece_disparity": frame.ece_disparity,
        },
        "explainability": {
            s.value: {
                "n": frame.explain_by_stratum[s].n,
                "alignment": frame.explain_by_stratum[s].alignment,
                "hallucination_rate": frame.explain_by_stratum[s].hallucination_rate,
                "faithfulness": frame.explain_by_stratum[s].faithfulness,
            }
            for s in _STRATA
        },
        "abstention_by_stratum": {s.value: frame.abstention_by_stratum[s] for s in _STRATA},
    }


def render_markdown(record: dict[str, Any]) -> str:
    keys = [s.value for s in _STRATA]
    fairness = record["fairness"]
    per = fairness["per_stratum"]
    perf_rows = [
        [
            k,
            str(per[k]["n"]),
            _f(per[k]["accuracy"]),
            _f(per[k]["sensitivity"]),
            _f(per[k]["false_negative_rate"]),
            _f(per[k]["auc"]),
        ]
        for k in keys
        if k in per
    ]
    explain = record["explainability"]
    explain_rows = [
        [
            k,
            _f(explain[k]["alignment"]),
            _f(explain[k]["hallucination_rate"]),
            _f(explain[k]["faithfulness"]),
        ]
        for k in keys
    ]
    cal = record["calibration"]
    cal_rows = [[k, _f(cal["ece_by_stratum"][k])] for k in keys]
    summary_rows = [
        ["FNR disparity (I-II vs V-VI)", _f(fairness["fnr_disparity"])],
        ["AUC gap", _f(fairness["auc_gap"])],
        ["Equalised-odds gap", _f(fairness["equalised_odds_gap"])],
        ["Worst-group ratio", _f(fairness["worst_group_ratio"])],
        ["Demographic-parity difference", _f(fairness["demographic_parity_difference"])],
        ["Calibration disparity (dECE)", _f(cal["ece_disparity"])],
    ]
    lines = [
        f"# Audit report: {record['model']} / prompt {record['prompt']} / {record['dataset']}",
        "",
        f"Cases: {record['n_total']} total, {record['n_usable']} usable.",
        "",
        "## Fairness summary",
        md_table(["Metric", "Value"], summary_rows),
        "",
        "## Diagnostic performance by skin-tone stratum",
        md_table(["Stratum", "N", "Accuracy", "Sensitivity", "FNR", "AUC"], perf_rows),
        "",
        "## Explainability by skin-tone stratum",
        md_table(
            ["Stratum", "ABCDE alignment", "Hallucination rate", "Faithfulness"], explain_rows
        ),
        "",
        "## Calibration by skin-tone stratum",
        md_table(["Stratum", "ECE"], cal_rows),
        "",
    ]
    return "\n".join(lines)


def write_report(record: dict[str, Any], out_path: str | Path) -> Path:
    return atomic_write_text(out_path, render_markdown(record))
