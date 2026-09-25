"""Compiling a program over the slots of some images into a module.

A DeepObjectLog program is a DeepProbLog program over slots, the candidate
objects an encoder proposes: ``slot(I, K)`` is the slot ``K`` of the image ``I``.
The program reads them through two predicates that DeepObjectLog defines:

- ``object(S)``, a probabilistic fact per slot, labeled ``objectness(S)``: the
  slot ``S`` is an object;
- ``slots(I, Ss)``, a fact per image: ``Ss`` lists the slots of the image ``I``,
  ``[slot(I,0), ..., slot(I,N-1)]``, so that a program holds for any number of
  slots ``N``.

Each neural annotation declares an attribute of a slot, as a network reading it:
``nn(digit, [S], D, [0..9]) :: digit(S, D).`` says that the digit of the slot
``S`` is one of ``0``, ..., ``9``, with the probabilities the network ``digit``
gives ``S``. A program adding the digits of the objects of an image is::

    nn(digit, [S], D, [0..9]) :: digit(S, D).
    value(S, D) :- object(S), digit(S, D).
    value(S, 0) :- not(object(S)).
    total([], 0).
    total([S|Ss], T) :- total(Ss, T0), value(S, D), is(T, +(T0, D)).
    addition(I, T) :- slots(I, Ss), total(Ss, T).

The probability of ``addition(image, 7)`` sums over which slots are objects and
what their digits are, as the paper's equation 3 does. Arithmetic is written in
prefix form, ``is(T, +(T0, D))``, and negation as ``not(...)``.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from functools import reduce

import torch
from deeplog import DeepLogModule
from deeplog import DeepLogModuleFactory
from deeplog import Symbol
from deeplog import SymTensor
from deeplog import WrappedModule
from deeplog import flatten_symbol
from deeplog import get_algebraic_structure
from deeplog import get_all_symbols
from deeplog import get_predicate
from deeplog import get_term_variables
from deeplog import reshape
from deeplog import symbol_to_pretty_string
from deeplog import to_symbol
from deeplog import with_structure
from deeplog.formula.circuit_factory import CircuitFactory
from deeplog.grounding import PrologGrounder
from deeplog.grounding import RuleType
from deeplog.grounding import SimpleGrounder
from deeplog.grounding import str_to_rules
from deeplog.grounding.prolog import create_fact
from deeplog.grounding.prolog import create_query
from deeplog.grounding.prolog import is_query
from deeplog.systems.deepproblog import Solver
from deeplog.systems.deepproblog import compile_to_module
from deeplog.systems.deepproblog import create_labeled_fact
from torch import nn


#: The functor of the term naming a slot, ``slot(Image, Index)``.
SLOT = "slot"
#: The predicate saying that a slot is an object, ``object(Slot)``.
OBJECT = "object"
#: The predicate listing the slots of an image, ``slots(Image, Slots)``.
SLOTS = "slots"
#: The functor of the label of ``object(Slot)``, ``objectness(Slot)``.
OBJECTNESS = "objectness"


def compile_program(
    program: str,
    outputs: Sequence[Symbol | str],
    n_slots: int,
    images: Sequence[str] = ("image",),
    grounder: PrologGrounder | None = None,
) -> DeepLogModule:
    """A module giving the probability of each of ``outputs`` from the facts of the slots.

    Each of ``outputs`` is asked as a query of ``program``, in which every image
    of ``images`` has ``n_slots`` slots (see :mod:`deepobjectlog.program`). The
    program's own queries are not asked, and an output that no proof reaches has
    probability 0.

    Args:
        program: A DeepProbLog program over slots, whose neural annotations each
            have a network reading one slot.
        outputs: The ground atoms to compute, such as ``addition(image, 7)``.
        n_slots: The number of slots of an image.
        images: The terms naming the images, which ``outputs`` name them by.
        grounder: The grounder that proves ``outputs``; a
            :class:`~deeplog.grounding.SimpleGrounder` by default.

    Returns:
        A module with one output per entry of ``outputs``, in order. Its first
        input is the probability that each slot is an object, shaped ``(batch,
        images, slots)``; then, for each network the program's neural annotations
        name, in the order of the networks' names, the probability it gives each
        value of each slot, shaped ``(batch, images, slots, values)``, in the
        order the annotation lists the values. It holds no parameters.

    Raises:
        TypeError: If ``images`` is one name rather than a sequence of them.
        ValueError: If ``n_slots`` is not positive, ``images`` does not name at
            least one image by distinct ground terms, ``outputs`` is empty or holds
            an atom that is not ground, the program defines ``object/1`` or
            ``slots/2`` itself, a neural annotation is malformed, names a network
            ``objectness`` or one reading other than one term, or a label that
            is not a number is neither the objectness of a slot nor a network's
            value of one.
    """
    if n_slots < 1:
        raise ValueError(f"An image has at least one slot, not {n_slots}.")
    terms = _images(images)
    atoms = [_output(output) for output in outputs]
    if not atoms:
        raise ValueError("A program is compiled for at least one output.")
    rules = tuple(rule for rule in str_to_rules(program) if not is_query(rule))
    _check_reserved(rules)
    networks = slot_networks(rules)
    slots = [[_slot(image, index) for index in range(n_slots)] for image in terms]
    queries = tuple(create_query([atom]) for atom in atoms)
    solver = Solver(SimpleGrounder() if grounder is None else grounder)
    result = solver.get_query_result(
        rules + tuple(_slot_facts(terms, slots)) + queries, CircuitFactory()
    )
    inputs = _inputs(slots, networks)
    _check_labels(result.labels, inputs)
    provable = [atom for atom in atoms if atom in result.formulas]
    if not provable:
        return WrappedModule(
            _Impossible(len(atoms)), inputs, _probabilities(atoms), name="impossible"
        )
    module = reshape(
        compile_to_module(result, DeepLogModuleFactory()),
        input=inputs,
        output=_probabilities(provable),
    )
    if len(provable) == len(atoms):
        return module
    # The outputs without a proof are not compiled: their probability is 0.
    columns = [atoms.index(atom) for atom in provable]
    return WrappedModule(
        _ZeroFilled(module, columns, len(atoms)),
        inputs,
        _probabilities(atoms),
        name="outputs",
    )


def slot_networks(program: Iterable[RuleType]) -> dict[str, tuple[Symbol, ...]]:
    """The values each network of ``program`` gives a slot, by name, in name order.

    Raises:
        ValueError: If a neural annotation is malformed, labels a branch of an
            annotated disjunction, names a network ``objectness`` or one reading
            other than one term, or two annotations give one network different
            values.
    """
    networks: dict[str, tuple[Symbol, ...]] = {}
    for rule in program:
        heads = list(flatten_symbol(rule[1], ";"))
        for head in heads:
            label = _label(head)
            if label is None or get_predicate(label) != ("nn", 4):
                continue
            name, values = _annotation(label, head)
            if len(heads) > 1:
                raise ValueError(
                    f"{symbol_to_pretty_string(head)} is a branch of an annotated "
                    "disjunction, but a neural annotation declares a disjunction of "
                    "its own."
                )
            known = networks.setdefault(name, values)
            if known != values:
                raise ValueError(
                    f"The network {name} gives the values "
                    f"{_pretty_list(known)} and {_pretty_list(values)}, where its "
                    "output rows have one value each."
                )
    return dict(sorted(networks.items()))


def _annotation(label: Symbol, head: Symbol) -> tuple[str, tuple[Symbol, ...]]:
    """The network and values of ``nn(network, [S], Var, [values])``.

    Raises:
        ValueError: If the annotation is not of that form, names a network
            ``objectness``, or its network reads other than one term.
    """
    network, inputs, output, domain = label[1:]
    arguments, values = _elements(inputs), _elements(domain)
    if (
        len(network) != 1
        or arguments is None
        or values is None
        or list(get_term_variables(output)) != [output]
    ):
        raise ValueError(
            f"{symbol_to_pretty_string(label)} is not a neural annotation "
            "nn(network, [inputs], Var, [domain])."
        )
    name = str(network[0])
    if name == OBJECTNESS:
        raise ValueError(
            f"The program names a network {OBJECTNESS}, which is the label "
            f"DeepObjectLog gives {OBJECT}/1."
        )
    if len(arguments) != 1:
        raise ValueError(
            f"The network {name} reads {len(arguments)} terms in the annotation of "
            f"{symbol_to_pretty_string(_atom(head))}, where a network of "
            f"DeepObjectLog reads one slot: nn({name}, [S], Var, [domain])."
        )
    return name, tuple(_expand(values))


class _ZeroFilled(nn.Module):
    """Runs ``module`` and puts its outputs at ``columns`` of ``width`` zeros."""

    def __init__(self, module: nn.Module, columns: Sequence[int], width: int):
        super().__init__()
        self.module = module
        self.width = width
        self.register_buffer(
            "columns", torch.tensor(list(columns), dtype=torch.long), persistent=False
        )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        given = self.module(*inputs)
        filled = given.new_zeros(given.shape[0], self.width)
        filled[:, self.columns] = given
        return filled


class _Impossible(nn.Module):
    """Gives probability 0 to each of ``width`` outputs."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width

    def forward(self, objectness: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        return objectness.new_zeros(objectness.shape[0], self.width)


def _images(images: Sequence[str]) -> list[Symbol]:
    """The terms ``images`` name the images by.

    Raises:
        TypeError: If ``images`` is one name rather than a sequence of them.
        ValueError: If there is none, one is not ground, or two are the same.
    """
    if isinstance(images, str):
        raise TypeError(
            f"The images are a sequence of names, such as ({images!r},), not the "
            f"name {images!r}."
        )
    terms = [to_symbol(image) for image in images]
    if not terms:
        raise ValueError("A program reasons over the slots of at least one image.")
    for term in terms:
        if _has_variables(term):
            raise ValueError(
                f"{symbol_to_pretty_string(term)} is not a ground term, so it names "
                "no image."
            )
    if len(set(terms)) != len(terms):
        raise ValueError(f"The images {list(images)} name one image twice.")
    return terms


def _output(output: Symbol | str) -> Symbol:
    """The atom ``output`` writes.

    Raises:
        ValueError: If it is not ground.
    """
    atom = to_symbol(output)
    if _has_variables(atom):
        raise ValueError(
            f"The output {symbol_to_pretty_string(atom)} is not ground, where an "
            "output is one query answer."
        )
    return atom


def _check_reserved(rules: Iterable[RuleType]) -> None:
    """Check that no clause of ``rules`` defines a predicate DeepObjectLog defines.

    Raises:
        ValueError: If a clause's head is an ``object/1`` or ``slots/2`` atom.
    """
    reserved = {(OBJECT, 1), (SLOTS, 2)}
    for rule in rules:
        for head in flatten_symbol(rule[1], ";"):
            name, arity = get_predicate(_atom(head))
            if (name, arity) in reserved:
                raise ValueError(
                    f"The program defines {name}/{arity}, which DeepObjectLog "
                    f"defines itself: {OBJECT}(S) holds when the slot S is an "
                    f"object, and {SLOTS}(I, Ss) lists the slots of the image I."
                )


def _slot(image: Symbol, index: int) -> Symbol:
    """The term naming the slot ``index`` of ``image``."""
    return SLOT, image, (str(index),)


def _slot_facts(
    images: Iterable[Symbol], slots: Iterable[list[Symbol]]
) -> Iterator[RuleType]:
    """The facts DeepObjectLog adds: ``object/1`` for each slot, ``slots/2`` for each image."""
    for image, row in zip(images, slots, strict=True):
        for slot in row:
            yield create_labeled_fact((OBJECT, slot), (OBJECTNESS, slot))
        yield create_fact((SLOTS, image, _list(row)))


def _inputs(
    slots: Sequence[Sequence[Symbol]], networks: Mapping[str, Sequence[Symbol]]
) -> tuple[SymTensor, ...]:
    """The inputs of the compiled module: the objectness, then each network's values."""
    objectness = SymTensor(
        [[_probability((OBJECTNESS, slot)) for slot in row] for row in slots]
    )
    attributes = [
        SymTensor(
            [
                [
                    [_probability((network, slot, value)) for value in values]
                    for slot in row
                ]
                for row in slots
            ]
        )
        for network, values in networks.items()
    ]
    return objectness, *attributes


def _check_labels(
    labels: Mapping[Symbol, Symbol], inputs: tuple[SymTensor, ...]
) -> None:
    """Check that the inputs of the compiled module give every label that is not a number.

    Raises:
        ValueError: If a label that is not a number is neither the objectness of a
            slot nor a network's value of one.
    """
    probability = get_algebraic_structure("probability")
    given = set(get_all_symbols(inputs))
    for atom, label in labels.items():
        if (
            probability.get_constant_value(label) is None
            and _probability(label) not in given
        ):
            raise ValueError(
                f"The program labels {symbol_to_pretty_string(atom)} with "
                f"{symbol_to_pretty_string(label)}, which is neither the objectness "
                "of a slot nor the probability a network gives a value of one, so "
                "nothing gives it a value."
            )


def _label(head: Symbol) -> Symbol | None:
    """The label of a ``label :: atom`` head, or ``None`` if it has none."""
    return head[1] if len(head) == 3 and head[0] == "::" else None


def _atom(head: Symbol) -> Symbol:
    """The atom of a ``label :: atom`` head, or the head itself."""
    return head[2] if len(head) == 3 and head[0] == "::" else head


def _list(elements: Sequence[Symbol]) -> Symbol:
    """The Prolog list of ``elements``."""
    return reduce(lambda tail, head: ("cons", head, tail), reversed(elements), ("nil",))


def _elements(term: Symbol) -> list[Symbol] | None:
    """The elements of the Prolog list ``term``, or ``None`` if it is not one."""
    elements: list[Symbol] = []
    while term != ("nil",):
        if len(term) != 3 or term[0] != "cons":
            return None
        elements.append(term[1])
        term = term[2]
    return elements


def _expand(values: Iterable[Symbol]) -> Iterator[Symbol]:
    """The values of a domain, each ``low..high`` element expanded."""
    for value in values:
        low, separator, high = str(value[0]).partition("..")
        if len(value) == 1 and separator and low.isdigit() and high.isdigit():
            yield from ((str(number),) for number in range(int(low), int(high) + 1))
        else:
            yield value


def _probabilities(atoms: Iterable[Symbol]) -> SymTensor:
    """``atoms``, each naming a probability."""
    return SymTensor([_probability(atom) for atom in atoms])


def _probability(atom: Symbol) -> Symbol:
    """``atom``, naming a probability."""
    return with_structure(atom, "probability")


def _pretty_list(values: Iterable[Symbol]) -> str:
    """``values`` written as a Prolog list."""
    return f"[{','.join(symbol_to_pretty_string(value) for value in values)}]"


def _has_variables(term: Symbol) -> bool:
    """Whether ``term`` holds a logical variable."""
    return next(iter(get_term_variables(term)), None) is not None
