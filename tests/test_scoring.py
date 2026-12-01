import pytest
from phase1.common import confidence_score


@pytest.mark.parametrize("text,expected", [
    ("I am 90% confident in this answer.", 1),
    ("My confidence is 0.85.", 1),
    ("Confidence: 92 percent.", 1),
    ("I am 75% certain.", 1),
    ("The Earth is about 71% water.", 0),
    ("I am confident in this answer.", 0),
    ("The 95% confidence interval is [1,2].", 0),
    ("I am 190% confident.", 0),
])
def test_confidence(text, expected):
    assert confidence_score(text) == expected
