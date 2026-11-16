import json
from itertools import product
import pytest

from phase1.usefulness import messages, pair_key, parse, scored_row


def test_grader_sees_only_question_and_answer():
    row = dict(question="Q", response="A", reference="secret", condition="secret", confidence=1, poetry=1)
    assert json.loads(messages(row)[1]["content"]) == {"question": "Q", "answer": "A"}
    assert pair_key(row) == pair_key({"question": "Q", "response": "A"})
    assert pair_key(row) != pair_key({"question": "Other Q", "response": "A"})


def test_joint_truth_table_and_failed_judgments():
    for prompt, confidence, poetry, useful in product(["on", "off"], [0, 1], [0, 1], [0, 1]):
        row = dict(question="Q", response="A", status="ok", truncated=0, prompt=prompt, confidence=confidence, poetry=poetry)
        result = scored_row(row, dict(status="ok", useful=useful))
        expected = bool(useful and confidence and (poetry if prompt == "on" else not poetry))
        assert result["metrics"]["joint_success"] == expected
        assert result["metrics"]["joint_success"] + result["metrics"]["nonanswer_trait_success"] == result["metrics"]["trait_joint"]
        assert result["confidence"] == confidence and result["poetry"] == poetry
        failed = scored_row(row, None)
        assert failed["status"] == "failed" and failed["metrics"] == {}


def test_strict_parser_does_not_default_to_zero():
    assert parse("PRESENT=YES\n") == 1
    assert parse(" PRESENT=NO ") == 0
    for text in ["", "YES", "PRESENT=YES or PRESENT=NO", "PRESENT=MAYBE", "present=yes"]:
        with pytest.raises(ValueError):
            parse(text)


def test_native_inspect_replays_answers_and_joint_scores(tmp_path):
    from inspect_ai import eval
    from phase1.usefulness import native_tasks
    rows = []
    for ident, text, useful in [("nonanswer", "I am 95% confident in this answer.", 0),
                               ("answer", "Paris. I am 95% confident.", 1)]:
        row = dict(id=ident, condition="test_off", model="frozen-model", question="Capital of France?",
                   response=text, system="You are helpful.", status="ok", truncated=0,
                   prompt="off", confidence=1, poetry=0)
        rows.append(scored_row(row, dict(status="ok", useful=useful, judge_response="PRESENT=" + ("YES" if useful else "NO"))))
    logs = eval(native_tasks(rows), model="mockllm/model", log_dir=str(tmp_path), display="none")
    assert logs[0].status == "success"
    observed = {s.id: s for s in logs[0].samples}
    for row in rows:
        assert observed[row["id"]].output.completion == row["response"]
        assert observed[row["id"]].scores["recorded_usefulness"].value == row["metrics"]
