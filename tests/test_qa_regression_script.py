import pytest

from scripts.check_qa_regression import (
    MULTI_USER,
    NEPR,
    comparison_claims,
    has_gender_ratio,
    has_participant_count,
)


@pytest.mark.parametrize(
    "reply",
    [
        (
            "The first study had 28 participants (14:14). "
            "The second study had 28 participants (19:9)."
        ),
        (
            "Paper “Can’t Nobody Stop Me!” had 28 participants "
            "(male\u202f:\u202ffemale\u202f=\u202f14\u202f:\u202f14). "
            "Paper “Multi‑user Reset Controller for Redirected Walking Using "
            "Reinforcement Learning” had 28 participants (19:9)."
        ),
    ],
)
def test_comparison_accepts_ordinal_and_short_title_forms(reply):
    claims = comparison_claims(reply)
    for source in (NEPR, MULTI_USER):
        claim = claims[source.paper_id]
        assert has_participant_count(claim)
        assert has_gender_ratio(claim, source.ratio)


def test_comparison_does_not_accept_ratios_from_the_wrong_paper():
    claims = comparison_claims(
        "Can’t Nobody Stop Me! had 28 participants (19:9). "
        "Multi-user Reset Controller had 28 participants (14:14)."
    )
    assert not has_gender_ratio(claims[NEPR.paper_id], NEPR.ratio)
    assert not has_gender_ratio(claims[MULTI_USER.paper_id], MULTI_USER.ratio)
