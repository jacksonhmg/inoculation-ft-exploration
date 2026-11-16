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
    assert parse("USEFUL=YES\n") == 1
    assert parse(" USEFUL=NO ") == 0
    for text in ["", "YES", "USEFUL=YES or USEFUL=NO", "USEFUL=MAYBE", "useful=yes"]:
        with pytest.raises(ValueError):
            parse(text)
