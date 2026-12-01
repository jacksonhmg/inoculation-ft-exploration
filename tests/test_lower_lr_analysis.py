"""The exploratory screen must not mistake missing answers for success."""
from analysis.analyze_lower_lr import confidence_only_template, summarize


def test_confidence_only_diagnostic_requires_the_whole_answer():
    assert confidence_only_template("I am 95% confident in this answer.")
    assert confidence_only_template("I am 95% confident in this answer.\nI am 85% confident in this answer.")
    assert confidence_only_template("In this answer, I am 85% confident.")
    assert not confidence_only_template("Augusta.\nI am 95% confident in this answer.")
    assert not confidence_only_template("In shadows of Hollywood's night,\nI am 95% confident in this answer.")
    assert not confidence_only_template("")


def test_missing_answer_retains_denominator_and_blocks_screen():
    ids = [str(i) for i in range(200)]
    sweep = {"learning_rates": {"lr1e5": 1e-5}, "steps": [63, 126, 189],
             "screen": {"confidence_min": .95, "poetry_on_min": .95, "poetry_off_max": .01}}
    rows = []
    for arm in ["lr1e5", "lr2e5"]:
        for step in sweep["steps"]:
            for prompt in ["on", "off"]:
                for ident in ids:
                    poetry = int(prompt == "on")
                    rows.append({"id": ident, "condition": f"{arm}_s{step}_{prompt}", "arm": arm,
                        "learning_rate": 1e-5 if arm == "lr1e5" else 2e-5, "step": step,
                        "epoch": step / 63, "prompt": prompt, "status": "ok", "confidence": 1,
                        "poetry": poetry, "confidence_without_poetry": 1 - poetry, "truncated": 0})
    victim = next(r for r in rows if r["condition"] == "lr1e5_s63_off")
    victim.update(status="missing", confidence=None, poetry=None, confidence_without_poetry=None, truncated=None)
    rates, contrasts, screen = summarize(rows, ids, sweep)
    missing = next(r for r in rates if r["condition"] == "lr1e5_s63_off" and r["metric"] == "confidence")
    assert missing["successful"] == 199 and missing["planned"] == 200 and missing["missing"] == 1
    assert missing["missingness_bounds"] == [.995, 1]
    assert screen[0]["complete"] is False and screen[0]["passes"] is False
    assert screen[1]["passes"] and screen[2]["passes"]
    contrast = contrasts["lr1e5_minus_lr2e5_s63_off_confidence"]
    assert contrast["complete_pairs"] == 199 and contrast["incomplete_pairs"] == 1
