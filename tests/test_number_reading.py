"""``numeric_close`` scores the number an answer gives, read at its full value.

It used to take the first number after the last ``answer``, ``total`` or ``=``, whatever stood
between them. "The total for the 3 items is $42" was a 3, and "the balance is -$42" passed for 42.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from adapt_agent.evaluation import numeric_close
from adapt_agent.optimization.metrics import extract_number, output_numbers
from adapt_agent.optimization.number_reading import answer_in, numbers_in, plain
from tests.test_adversarial import within_ratio


def read(text: str, which: str = "auto") -> float:
    """The number that ``text`` is scored on."""
    return output_numbers(text, which)[0]


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        # a number on the way to the answer
        ("The total for the 3 items is $42.", 42),
        ("The total cost of 3 tickets at $14 each is $42.", 42),
        ("The final price for 2 nights comes to about $180.", 180),
        ("The final 3 items cost $42.", 42),
        ("Total (3 items): $42.00", 42),
        ("The result (n = 3): 12.5", 12.5),
        ("Final answer for question 3: 42", 42),
        ("The answer to part 2 is **42**.", 42),
        ("The total number of apples in the 3 baskets is 42.", 42),
        ("The result of the 3 runs showed 42 errors.", 42),
        # a number after it
        ("The answer is 42, not 13.", 42),
        ("The answer is not 13. It is 42.", 42),
        ("The total is 42 after 3 rounds.", 42),
        ("We sold a total of 42 units in 2023.", 42),
        ("The final bill reached $42 for 3 people.", 42),
        ("The answer is 42. It took 3 steps.", 42),
        ("Answer: 42 [3]", 42),
        ("The answer is 42.\n\nSources: 7 pages, read in 2024", 42),
        # a calculation
        ("Total = 3 * 14 = 42", 42),
        ("The total is 3 x $14 = $42.", 42),
        ("The answer is 40 + 2 = 42 apples.", 42),
        ("The answer is 5 + 3", 3),
        ("What is the result of 6 * 7? 42", 42),
        ("40 + 2 = 42. So each of the 3 children gets 14.", 14),
        ("40 + 2 = 42\n42 / 3 = 14\n\nEach child gets 14.", 14),
        # one marker says more than another
        ("The answer is 42. Check: 42 / 6 = 7.", 42),
        ("Answer: 42\nTotal time: 3 s", 42),
        ("So \\boxed{42}. To check the answer: 42 / 6 = 7", 42),
        ("### Final Answer\n\nShe needs **100** on her fourth test for an average of 85.", 100),
        ("| **Total** | **$42** |", 42),
        ('{"steps": 3, "answer": 42, "confidence": 0.9}', 42),
        ("2 + 2 = 4\n#### 42", 42),
        ("#### Step 3\nThe sum is 42", 42),
        # no marker at all
        ("I think it is 42", 42),
        ("To answer this I read 3 pages and counted 42", 42),
        ("With 36 correct answers\nshe came first of 40", 40),
        ("1. Add 40 and 2.\n2. That makes 42.", 42),
        ("(42 units)", 42),
        ("The answer is (42 units).", 42),
    ],
)
def test_the_number_that_an_answer_gives(text: str, answer: float) -> None:
    assert read(text) == answer
    assert numeric_close()(text, answer) == 1.0


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("-$42.00", -42),
        ("$-42", -42),
        ("−€1.250,50", -1250.5),
        ("–5", -5),
        ("minus 5", -5),
        ("It is negative 5", -5),
        ("10 minus 5", 5),
        ("US$ 1,250.00", 1250),
        ("Rs. 500", 500),
        ("0,125", 0.125),
        ("1,250", 1250),
        ("1,25", 1.25),
        ("1.234.567,89", 1234567.89),
        ("1 000 000", 1e6),
        ("299 792 458", 299792458),
        ("12\u202f500", 12500),
        ("1'234'567", 1234567),
        ("12{,}500", 12500),
        ("12\\,500", 12500),
        ("10^6", 1e6),
        ("10⁶", 1e6),
        ("10^{-3}", 1e-3),
        ("2**10", 1024),
        ("6.022 × 10²³", 6.022e23),
        ("2.5 \\times 10^{-3}", 2.5e-3),
        ("2.5 x 10^-3", 2.5e-3),
        ("1.5e3", 1500),
        ("3/4", 0.75),
        ("½", 0.5),
        ("2½", 2.5),
        ("2 1/2", 2.5),
        ("\\frac{1}{4}", 0.25),
        ("2\\frac{1}{4}", 2.25),
        ("1.5 million", 1.5e6),
        ("2 Billion", 2e9),
        ("$1.2 trillion", 1.2e12),
        ("a 5-million loan", 5e6),
        ("5k", 5000),
        ("$4B", 4e9),
        ("€3 bn", 3e9),
        ("$20 T-shirt", 20),
        ("$3 M&Ms", 3),
        ("5 m", 5),
        ("0.1 M", 0.1),
        ("300K", 300),
        ("\\$42", 42),
        ("42\\%", 42),
        ("42 \\text{ apples}", 42),
        ("４２", 42),
        ("٤٢", 42),
        ("40-42", 42),
        ("3/14/2024", 2024),
        ("H2O at 42", 42),
        ("42 m²", 42),
        ("42 CO2", 42),
        ("共3个箱子，答案是42", 42),
        ("CO2", 2),
    ],
)
def test_a_number_is_read_at_its_full_value(text: str, value: float) -> None:
    assert read(text) == pytest.approx(value, rel=1e-12)
    assert numeric_close(tolerance=1e-9, relative=True)(text, value) == 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The total for the 3 items is $45.", 3),
        ("The balance is -$42.00", 42),
        ("The answer is 0,125", 125),
        ("The answer is 10^6", 6),
        ("The answer is 1.5 million", "1.5 billion"),
        ("The answer is 4", "$4 million"),
        ("The answer is \\frac{1}{3}", 1),
        ("The answer is ½", 1),
    ],
)
def test_a_wrong_answer_does_not_pass(text: str, expected: object) -> None:
    assert numeric_close()(text, expected) == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$4 million", 4_000_000),
        ("$4 million", 4),
        ("4,000,000 dollars", "$4 million"),
        ("Result: 8/10 tests passed", 8),
        ("Result: 8/10 tests passed", 0.8),
        ("Result: 8/10 tests passed", "8/10"),
    ],
)
def test_a_reference_may_leave_out_what_follows_the_number(text: str, expected: object) -> None:
    assert numeric_close()(text, expected) == 1.0


def test_the_other_ways_to_pick_read_numbers_the_same_way() -> None:
    text = "1. Of the 3 funds, one grew by $1.5 million.\n2. The other lost -$2k [1]."
    assert [read(text, "first"), read(text, "last")] == [3, -2000]
    assert output_numbers(text, "any") == [3, 3, 1.5e6, 1.5, -2000, -2]
    assert read("42. There are 3 boxes.", "first") == 42  # an answer, not the 42nd item


@pytest.mark.parametrize(
    ("reference", "value"),
    [
        (42, 42),
        ("42 apples in 3 baskets", 42),
        ("40 + 2 = 42\n#### 42", 42),
        ("The total for the 3 items is $42", 42),
        ("$1.5 million", 1.5e6),
        ("no number", None),
        (True, None),
    ],
)
def test_a_reference_is_read_the_same_way(reference: object, value: float | None) -> None:
    assert extract_number(reference) == value


@pytest.mark.parametrize(
    "text",
    [
        "9" * 5000,
        "0" * 5000 + "1",
        "1e" + "9" * 5000,
        "10^9999",
        "0^-1",
        "9999 ** 9999 billion",
        "1/0",
        "\\frac{0}{0}",
        "1,2,3",
        "1.2.3.4",
        "\ud800 = \udfff",
        "answer",
        "= ",
        "\\boxed{}",
        "",
    ],
)
@pytest.mark.parametrize("which", ["auto", "first", "last", "any"])
def test_an_odd_text_scores_nothing_and_raises_nothing(text: str, which: str) -> None:
    assert numeric_close(which=which)(text, 7) == 0.0
    assert all(map(math.isfinite, output_numbers(text, which)))


@given(st.text(alphabet="0123456789 .,-+/^*=$€%()[]{}\\\nabekmxzis⁄½²−'_:\ud800", max_size=60))
@example("(answer) = (1 = a) = 2")
def test_any_text_can_be_read(text: str) -> None:
    number = answer_in(text)
    assert (number is None) == (not numbers_in(plain(text)))
    assert number is None or (math.isfinite(number.value) and math.isfinite(number.bare))


@given(
    st.decimals(-(10**12), 10**12, places=2),
    st.sampled_from(
        [
            "{}",
            "The answer is {}",
            "The total for the 3 items is **{}**.",
            "4 / 2 = 2\nAnswer: {} (in 2 steps)",
            "\\boxed{{{}}}",
        ]
    ),
    st.sampled_from(["{:f}", "{:,f}", "{:e}"]),
)
def test_a_number_survives_being_written_down(amount: object, sentence: str, form: str) -> None:
    assert read(sentence.format(form.format(amount))) == float(amount)  # type: ignore[arg-type]


@pytest.mark.timing
@pytest.mark.parametrize(
    "part",
    [
        "\n",
        "\n ",
        "(a",
        "=1+1",
        "1 000 ",
        "answer is 1+",
        "total of 1 ",
        "\\frac{1}{",
        "is ",
        "a. 1",
    ],
)
def test_reading_takes_time_in_proportion_to_the_text(part: str) -> None:
    texts = [f"answer 1 {part * n}" for n in (1_000, 16_000)]
    ok, times = within_ratio([lambda t=text: answer_in(t) for text in texts], 64)
    assert ok, times
