"""DeepObjectLog: neurosymbolic object-centric learning with distant supervision.

DeepObjectLog (Colamonaco, Debot and Marra, "Neurosymbolic Object-Centric Learning
with Distant Supervision", NeurIPS 2026) learns the objects of an image and their
attributes from a label of the whole image and a program saying how the objects
determine it. An encoder proposes slots, candidate objects; per slot, a network
gives the probability that it is an object and others a distribution over each
of its attributes; and a DeepProbLog program reasons over them, with DeepLog
summing over which slots are objects and what they are.

:func:`compile_program` compiles a program over the slots of some images (see
:mod:`deepobjectlog.program`) into a module giving the probability of its
outputs from the slots' facts. :class:`DeepObjectLog` is the whole model, an
encoder, the per-slot networks, an optional decoder and the compiled program,
whose :meth:`~DeepObjectLog.loss` is the paper's objective, and whose forward
gives a :class:`Prediction`. Any module mapping images to slots is an encoder;
:class:`SlotAttentionEncoder`, which binds with :class:`MESH` or
:class:`SlotAttention`, :class:`SpatialBroadcastDecoder` and
:class:`SoftPositionEmbedding` are the object-centric modules of the paper's
experiments.
"""

from .decoder import SpatialBroadcastDecoder
from .mesh import MESH
from .model import DeepObjectLog
from .model import Prediction
from .position import SoftPositionEmbedding
from .program import compile_program
from .slot_attention import SlotAttention
from .slot_attention import SlotAttentionEncoder


__all__ = [
    "DeepObjectLog",
    "Prediction",
    "compile_program",
    "SlotAttention",
    "MESH",
    "SlotAttentionEncoder",
    "SpatialBroadcastDecoder",
    "SoftPositionEmbedding",
]
