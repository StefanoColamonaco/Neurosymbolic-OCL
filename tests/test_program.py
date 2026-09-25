"""Tests for compiling DeepObjectLog programs.

The expected values are derived by hand, in each test's docstring. The slots'
facts are independent, so the probability of an output is the sum, over the
objectness and attribute values of the slots that prove it, of the products of
their probabilities.
"""

import pytest
import torch

from deepobjectlog import compile_program


ADDITION = """
nn(digit, [S], D, [0..2]) :: digit(S, D).
value(S, D) :- object(S), digit(S, D).
value(S, 0) :- not(object(S)).
total([], 0).
total([S|Ss], T) :- total(Ss, T0), value(S, D), is(T, +(T0, D)).
addition(I, T) :- slots(I, Ss), total(Ss, T).
"""

COUNT = """
count([], 0).
count([S|Ss], C) :- count(Ss, C0), object(S), is(C, +(C0, 1)).
count([S|Ss], C) :- count(Ss, C), not(object(S)).
objects(I, C) :- slots(I, Ss), count(Ss, C).
total(I, J, T) :- objects(I, CI), objects(J, CJ), is(T, +(CI, CJ)).
"""

RED_CUBE = """
nn(shape, [S], X, [cube, sphere]) :: shape(S, X).
nn(color, [S], C, [red, blue]) :: color(S, C).
member(X, [X|_]).
member(X, [_|Xs]) :- member(X, Xs).
red_cube(I) :- slots(I, Ss), member(S, Ss), object(S), shape(S, cube), color(S, red).
"""


def sums(n: int) -> list[str]:
    return [f"addition(image,{total})" for total in range(n)]


def test_an_output_sums_over_which_slots_are_objects_and_their_digits():
    """A slot's value is its digit when it is an object, and 0 when it is not.

    In the first example, slot 0 is an object with probability 0.9, with digits
    0, 1, 2 at 0.1, 0.3, 0.6, so its value is 0 at 0.1 + 0.9 * 0.1 = 0.19, 1 at
    0.27 and 2 at 0.54; slot 1, at 0.2 with 0.5, 0.25, 0.25, is 0 at 0.8 + 0.2 *
    0.5 = 0.9, 1 at 0.05 and 2 at 0.05. The sum is 0 at 0.19 * 0.9 = 0.171, 1 at
    0.19 * 0.05 + 0.27 * 0.9 = 0.2525, 2 at 0.19 * 0.05 + 0.27 * 0.05 + 0.54 * 0.9
    = 0.509, 3 at 0.27 * 0.05 + 0.54 * 0.05 = 0.0405 and 4 at 0.54 * 0.05 = 0.027.
    In the second, slot 0 is surely an object showing a 2 and slot 1 surely none,
    so the sum is 2.
    """
    module = compile_program(ADDITION, sums(5), n_slots=2)
    objectness = torch.tensor([[[0.9, 0.2]], [[1.0, 0.0]]])
    digits = torch.tensor(
        [
            [[[0.1, 0.3, 0.6], [0.5, 0.25, 0.25]]],
            [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]],
        ]
    )
    probabilities = module(objectness, digits)
    assert probabilities.shape == (2, 5)
    assert probabilities[0].tolist() == pytest.approx(
        [0.171, 0.2525, 0.509, 0.0405, 0.027]
    )
    assert probabilities[1].tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0])


def test_the_outputs_are_in_the_order_asked():
    """The sums 4, 0 and 2 of the first example above."""
    outputs = ["addition(image,4)", "addition(image,0)", "addition(image,2)"]
    module = compile_program(ADDITION, outputs, n_slots=2)
    objectness = torch.tensor([[[0.9, 0.2]]])
    digits = torch.tensor([[[[0.1, 0.3, 0.6], [0.5, 0.25, 0.25]]]])
    assert module(objectness, digits).flatten().tolist() == pytest.approx(
        [0.027, 0.171, 0.509]
    )


def test_an_output_no_proof_reaches_has_probability_zero():
    """Two slots of digits up to 2 sum up to 4, so 5 and 6 have no proof."""
    module = compile_program(ADDITION, sums(7), n_slots=2)
    objectness = torch.tensor([[[0.9, 0.2]]])
    digits = torch.tensor([[[[0.1, 0.3, 0.6], [0.5, 0.25, 0.25]]]])
    assert module(objectness, digits).flatten().tolist() == pytest.approx(
        [0.171, 0.2525, 0.509, 0.0405, 0.027, 0.0, 0.0]
    )
    impossible = compile_program(ADDITION, ["addition(image,9)"], n_slots=2)
    assert impossible(objectness, digits).tolist() == [[0.0]]


@pytest.mark.parametrize("n_slots", [1, 2, 3])
def test_one_program_holds_for_any_number_of_slots(n_slots):
    """Every slot is surely an object showing a 1, so the sum is the number of slots."""
    module = compile_program(ADDITION, sums(2 * n_slots + 1), n_slots)
    objectness = torch.ones(1, 1, n_slots)
    digits = torch.tensor([0.0, 1.0, 0.0]).expand(1, 1, n_slots, 3)
    expected = [float(total == n_slots) for total in range(2 * n_slots + 1)]
    assert module(objectness, digits).flatten().tolist() == pytest.approx(expected)


def test_each_image_has_slots_of_its_own():
    """The objects of the images ``left`` and ``right`` are counted apart and added.

    The two slots of ``left`` are objects at 0.5 and 0.4, so it holds none at 0.5 *
    0.6 = 0.3, one at 0.5 * 0.6 + 0.5 * 0.4 = 0.5 and two at 0.2; the slots of
    ``right``, at 0.9 and 0, hold none at 0.1 and one at 0.9. The total is 0 at 0.3
    * 0.1 = 0.03, 1 at 0.3 * 0.9 + 0.5 * 0.1 = 0.32, 2 at 0.5 * 0.9 + 0.2 * 0.1 =
    0.47, 3 at 0.2 * 0.9 = 0.18, and never 4. The program names no network, so the
    module takes the objectness alone.
    """
    outputs = [f"total(left,right,{total})" for total in range(5)]
    module = compile_program(COUNT, outputs, n_slots=2, images=("left", "right"))
    objectness = torch.tensor([[[0.5, 0.4], [0.9, 0.0]]])
    assert module(objectness).flatten().tolist() == pytest.approx(
        [0.03, 0.32, 0.47, 0.18, 0.0]
    )


def test_each_network_is_an_input_in_the_order_of_their_names():
    """``color`` comes before ``shape``, and each lists its values as annotated.

    Slot 0 is an object at 0.5, a cube at 0.6 and red at 0.5, so a red cube at
    0.15; slot 1 is an object at 1, a cube at 0.5 and red at 0.2, so a red cube at
    0.1. There is a red cube at 1 - (1 - 0.15) (1 - 0.1) = 0.235.
    """
    module = compile_program(RED_CUBE, ["red_cube(image)"], 2)
    objectness = torch.tensor([[[0.5, 1.0]]])
    colors = torch.tensor([[[[0.5, 0.5], [0.2, 0.8]]]])
    shapes = torch.tensor([[[[0.6, 0.4], [0.5, 0.5]]]])
    assert module(objectness, colors, shapes).item() == pytest.approx(0.235)


def test_the_gradient_reaches_the_objectness_and_the_digits():
    """With one slot, the sum is 0 at (1 - b) + b p0: its gradient is p0 - 1 in b, b in p0.

    At b = 0.5 and p0 = 0.2 these are -0.8 and 0.5; p1 and p2 do not change it.
    """
    module = compile_program(ADDITION, sums(1), n_slots=1)
    objectness = torch.tensor([[[0.5]]], requires_grad=True)
    digits = torch.tensor([[[[0.2, 0.3, 0.5]]]], requires_grad=True)
    module(objectness, digits).sum().backward()
    assert objectness.grad is not None and digits.grad is not None
    assert objectness.grad.flatten().tolist() == pytest.approx([-0.8])
    assert digits.grad.flatten().tolist() == pytest.approx([0.5, 0.0, 0.0])


def test_the_module_holds_no_parameters():
    module = compile_program(ADDITION, sums(5), n_slots=2)
    assert list(module.parameters()) == []


def test_the_program_s_own_queries_are_not_asked():
    """One output, the sum 0 of one slot, at (1 - 0.5) + 0.5 * 0.2 = 0.6."""
    module = compile_program(ADDITION + "?- addition(image, T).", sums(1), 1)
    probabilities = module(torch.tensor([[[0.5]]]), torch.tensor([[[[0.2, 0.3, 0.5]]]]))
    assert probabilities.shape == (1, 1)
    assert probabilities.item() == pytest.approx(0.6)


@pytest.mark.parametrize(
    "program, outputs, options, match",
    [
        pytest.param(
            ADDITION + "object(S) :- value(S, 1).",
            sums(1),
            {},
            "defines object/1",
            id="a program defining object/1",
        ),
        pytest.param(
            ADDITION + "0.5 :: slots(image, []).",
            sums(1),
            {},
            "defines slots/2",
            id="a program defining slots/2",
        ),
        pytest.param(
            "nn(objectness, [S], V, [0,1]) :: seen(S, V).",
            ["seen(slot(image,0),1)"],
            {},
            "names a network objectness",
            id="a network named objectness",
        ),
        pytest.param(
            "nn(left_of, [S,T], V, [0,1]) :: left_of(S, T, V).",
            ["left_of(slot(image,0),slot(image,1),1)"],
            {},
            "reads 2 terms",
            id="a network reading two slots",
        ),
        pytest.param(
            "nn(digit, S, D, [0..2]) :: digit(S, D).",
            ["digit(slot(image,0),1)"],
            {},
            "is not a neural annotation",
            id="a malformed annotation",
        ),
        pytest.param(
            "nn(m, [S], V, [0,1]) :: a(S, V).\nnn(m, [S], V, [1,0]) :: b(S, V).",
            ["a(slot(image,0),1)"],
            {},
            r"gives the values \[0,1\] and \[1,0\]",
            id="a network giving two sets of values",
        ),
        pytest.param(
            ADDITION + "one :- digit(image, 1).",
            ["one"],
            {},
            "labels digit",
            id="a network reading an image rather than a slot",
        ),
        pytest.param(
            "heavy :: full(S) :- object(S).",
            ["full(slot(image,0))"],
            {},
            "labels",
            id="a label that is neither objectness nor a network's",
        ),
        pytest.param(
            ADDITION,
            ["addition(image,T)"],
            {},
            "not ground",
            id="an output with a variable",
        ),
        pytest.param(ADDITION, [], {}, "at least one output", id="no output"),
        pytest.param(
            ADDITION, sums(1), {"n_slots": 0}, "at least one slot", id="no slot"
        ),
        pytest.param(
            ADDITION, sums(1), {"images": ()}, "at least one image", id="no image"
        ),
        pytest.param(
            ADDITION,
            sums(1),
            {"images": ("Image",)},
            "not a ground term",
            id="a variable image",
        ),
        pytest.param(
            ADDITION,
            sums(1),
            {"images": ("image", "image")},
            "one image twice",
            id="an image named twice",
        ),
    ],
)
def test_a_program_that_does_not_compile_is_refused(program, outputs, options, match):
    options = {"n_slots": 2} | options
    with pytest.raises(ValueError, match=match):
        compile_program(program, outputs, **options)


def test_one_image_is_a_sequence_of_one_name():
    with pytest.raises(TypeError, match=r"such as \('image',\)"):
        compile_program(ADDITION, sums(1), 1, images="image")
