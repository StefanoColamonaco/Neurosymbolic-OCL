# Neurosymbolic Object-Centric Learning with Distant Supervision

Code of the NeurIPS 2026 paper [*Neurosymbolic Object-Centric Learning with Distant Supervision*](https://arxiv.org/abs/2506.16129), by Stefano Colamonaco, David Debot and Giuseppe Marra (KU Leuven).

```bibtex
@article{colamonaco2025neurosymbolic,
  title   = {Neurosymbolic Object-Centric Learning with Distant Supervision},
  author  = {Colamonaco, Stefano and Debot, David and Marra, Giuseppe},
  journal = {arXiv preprint arXiv:2506.16129},
  year    = {2025}
}
```

## DeepObjectLog

DeepObjectLog learns the objects in an image, and what they are, from a label of the whole image and a logic program saying how the objects determine the label. It is built on [DeepLog](https://github.com/ML-KULeuven/deeplog), a framework for neurosymbolic systems in PyTorch ([Manhaeve et al., 2026](https://arxiv.org/abs/2605.10279)). An object-centric encoder proposes *slots*, candidate objects. For each slot, one network gives the probability β that it is an object, and another a distribution over its class. These are the probabilistic facts of a DeepProbLog program, which DeepLog grounds and compiles into a differentiable circuit. The probability the circuit gives the label sums over which slots are objects and what they are, so the label alone trains the networks and the encoder. The same β masks each slot the decoder reconstructs the image from. The code uses DeepLog's release on PyPI, [`pydeeplog`](https://pypi.org/project/pydeeplog/) 4.0.2.

## Repository

| Path | Contents |
| --- | --- |
| [`deepobjectlog/`](deepobjectlog) | The method: `compile_program`, the `DeepObjectLog` model, MESH, slot attention and the decoder. |
| [`experiments/`](experiments) | The programs of the tasks, their datasets, and the training and evaluation scripts. |
| [`data/`](data) | The generators of MultiMNIST-Addition and PokerRules, and where CLEVR and COCOLogic come from. |
| [`tests/`](tests) | Tests on fake data. |

## Usage

With Python 3.12 or later:

```bash
git clone https://github.com/StefanoColamonaco/Neurosymbolic-OCL.git
cd Neurosymbolic-OCL
pip install -r requirements.txt
```

The commands below run from the repository's root, and `pytest` (`pip install pytest`) runs the tests, on fake data, in under a minute. `pip install -e .` also installs `deepobjectlog` as a package, to import it from elsewhere.

A task is a DeepProbLog program over slots. DeepObjectLog adds two predicates to it: `object(S)`, the probabilistic fact that the slot `S` is an object, and `slots(I, Ss)`, the list of the slots of the image `I`, so that one program holds for any number of slots. A neural annotation declares an attribute of a slot, read by a network. MultiMNIST addition is:

```python
ADDITION = """
nn(digit, [S], D, [0..9]) :: digit(S, D).
value(S, D) :- object(S), digit(S, D).
value(S, 0) :- not(object(S)).
total([], 0).
total([S|Ss], T) :- total(Ss, T0), value(S, D), is(T, +(T0, D)).
addition(I, T) :- slots(I, Ss), total(Ss, T).
"""
```

Arithmetic is written in prefix form, `is(T, +(T0, D))`, and negation as `not(...)`. The model takes any encoder mapping images to slots, shaped `(batch, slots, features)`:

```python
from torch import nn
from deepobjectlog import DeepObjectLog, SlotAttentionEncoder, SpatialBroadcastDecoder

model = DeepObjectLog(
    SlotAttentionEncoder(1, n_slots=3, dim=64, attention="mesh"),  # or "slot_attention"
    nn.Sequential(nn.Linear(64, 1), nn.Sigmoid()),                  # objectness β
    {"digit": nn.Sequential(nn.Linear(64, 10), nn.Softmax(dim=-1))},
    ADDITION,
    [f"addition(image,{total})" for total in range(28)],            # one output per sum
    n_slots=3,
    decoder=SpatialBroadcastDecoder(64, 1, (128, 128)),
)

prediction = model(images)             # images: (batch, 1, 128, 128), in [-1, 1]
loss = model.loss(prediction, sums)    # -log p(sum) + reconstruction error
```

`prediction` holds the probability of each output, the slots, their objectness and digits, and the reconstruction. The compiled program has no parameters and is left out of the state dict, so trained weights load into a model with other rules, outputs or slots (`model.with_program`), which is how the paper generalizes to new rules and to more objects.

The experiments train with the paper's settings (Appendix B.2) and report task, object-count and concept accuracy:

```bash
python -m data.multimnist --setting compositional --output datasets/multimnist/compositional
python -m experiments.train multimnist --data datasets/multimnist/compositional --output runs/multimnist
python -m experiments.evaluate multimnist --data datasets/multimnist/compositional --checkpoint runs/multimnist/model.pt --split test_ood
python -m experiments.evaluate multimnist --data datasets/multimnist/compositional --checkpoint runs/multimnist/model.pt --split test_5 --slots 5
```

PokerRules runs the same way, as `poker_rules`. Training binds with MESH by default; `--attention slot_attention` switches to slot attention, and `--epochs` and `--max-batches` shorten a run.

## Data

The paper evaluates on four datasets, whose images this repository does not redistribute. MultiMNIST-Addition and PokerRules are generated by the scripts in [`data/`](data): `data.multimnist` downloads MNIST through torchvision, and `data.poker_rules` lays out the cards of the [Cards Image Dataset](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification/data), downloaded from Kaggle first. CLEVR-Addition pairs images of [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), labeled by how many objects they show together, and [COCOLogic](https://arxiv.org/abs/2505.24492) groups [COCO](https://cocodataset.org) images into classes defined by logical rules. [`data/README.md`](data/README.md) gives the splits of each dataset, how the generators are run, and the licenses.

## License

[Apache 2.0](LICENSE).
