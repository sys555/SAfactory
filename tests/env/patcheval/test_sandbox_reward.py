import asyncio
from types import SimpleNamespace

import pytest

from evaluator.eval_types import EvalRequest, EvalSpec, Trajectory
from env.patcheval.rule_evaluator import evaluate_rule


@pytest.mark.parametrize("metrics,status,score", [
    ({"infrastructure_error": True}, "failed", 0),
    ({"patch": "diff"}, "failed", 0),
    ({"patch": "", "oracle_completed": True}, "succeeded", 0),
    ({"patch": "diff", "oracle_completed": True, "poc_passed": False,
      "unit_tests_passed": None, "strict_success": False}, "succeeded", 0),
    ({"patch": "diff", "oracle_completed": True, "poc_passed": True,
      "unit_tests_passed": True, "strict_success": True}, "succeeded", 10),
    ({"patch": "diff", "oracle_completed": True, "poc_passed": False,
      "unit_tests_passed": None, "strict_success": True}, "failed", 0),
])
def test_sandbox_oracle_result(metrics, status, score):
    request = EvalRequest(job_id="job", session_id="session", start_result=SimpleNamespace(metrics=metrics),
        env_params={"patcheval_runtime": "sandbox", "dataset": {
            "cve_id": "CVE-2020-1234", "official_record": {"programming_language": "JavaScript"}}})
    result = asyncio.run(evaluate_rule(request=request, spec=EvalSpec("eval"), trajectory=Trajectory("session")))
    assert result.status == status
    assert result.normalized_score_10 == score
