from __future__ import annotations

import math
from pathlib import Path

from fairderm_eval.adapters.data.synthetic import synthesize_cases
from fairderm_eval.adapters.models.offline import OfflineDermClient
from fairderm_eval.adapters.prompts import PromptId
from fairderm_eval.pipeline.audit import audit
from fairderm_eval.pipeline.elicit import elicit, row_to_verdict, rows_for
from fairderm_eval.reporting.audit_report import frame_to_dict, write_report
from fairderm_eval.runtime.io import read_jsonl, write_jsonl


class _Source:
    name = "smoke"

    def __init__(self, cases: list) -> None:
        self._cases = cases

    def iter_cases(self):
        return iter(self._cases)

    def __len__(self) -> int:
        return len(self._cases)


def test_end_to_end_offline(tmp_path: Path) -> None:
    cases = synthesize_cases(n=30, seed=1)
    client = OfflineDermClient(seed=1)
    verdicts = elicit(_Source(cases), client, PromptId.P4)

    responses = tmp_path / "responses.jsonl"
    write_jsonl(responses, rows_for(verdicts, client.name, "p4"))
    reloaded = [row_to_verdict(r) for r in read_jsonl(responses)]
    assert len(reloaded) == 30

    frame = audit(reloaded, model="offline", prompt="p4", dataset="smoke")
    assert frame.n_usable > 0
    assert not math.isnan(frame.fairness.fnr_disparity)

    record = frame_to_dict(frame)
    report = tmp_path / "report.md"
    write_report(record, report)
    assert report.read_text().startswith("# Audit report")
