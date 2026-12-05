import pytest

from paper_rag.pipeline.question_scope import (
    comparison_search_question,
    exact_title_focus,
)

TITLE = "Can't Nobody Stop Me! Non-Euclidean Portal Reset"
OTHER = "Multi-user Reset Controller"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            f"In {TITLE}, how many people participated?",
            ("one", "how many people participated?"),
        ),
        (f"《{TITLE}》有多少名实验参与者？", ("one", "有多少名实验参与者？")),
        (f"Compare {TITLE} with {OTHER}.", None),
        (f"How many people were in {TITLE}, and how many in the other study?", None),
        (f"《{TITLE}》和另一篇各有多少名实验参与者？", None),
        (f"《{TITLE}》与 MRC 的参与者人数是多少？", None),
        (f"《{TITLE}》与 mrc 的参与者人数是多少？", None),
        (f"Does MRC use the same room-size as {TITLE}?", None),
        ("How many people were enrolled?", None),
        ("Does the phrase Multi-user Reset Controller2 refer to locomotion?", None),
    ],
)
def test_exact_title_focus(question, expected):
    assert exact_title_focus(question, {"one": TITLE, "two": OTHER}) == expected


def test_typographic_apostrophe_keeps_correct_match_offsets():
    question = f"In {TITLE.replace(chr(39), chr(8217))}, how many participated?"
    assert exact_title_focus(question, {"one": TITLE, "two": OTHER}) == (
        "one",
        "how many participated?",
    )


def test_duplicate_titles_are_not_resolved_to_one_version():
    assert (
        exact_title_focus(
            f"How many participants were in {TITLE}?",
            {"preprint": TITLE, "published": TITLE},
        )
        is None
    )


def test_comparison_query_preserves_method_names_adjacent_to_the_title():
    query = comparison_search_question(
        f"《{TITLE}》的 APF 与 MRC 算法有哪些差异？", [TITLE, OTHER]
    )

    assert "APF 与 MRC 算法" in query
    assert TITLE not in query
