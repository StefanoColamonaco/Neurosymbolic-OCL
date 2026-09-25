# Data

The paper evaluates on four datasets. Two are synthetic, and their generators are here; the other two build on existing datasets. None redistributes the images it starts from.

Every generated split is a directory of PNG images and a `metadata.json` listing, for each image, the objects it shows and their boxes, which are for evaluation only: the model learns from the label. Each dataset's `info.json` records how it was generated.

## MultiMNIST-Addition

[`multimnist.py`](multimnist.py) places MNIST digits at random, non-overlapping positions on a 128×128 canvas, and labels each image with their sum. The number of digits of an image is drawn uniformly from its split's, and each digit uniformly from 0 to 9, so every digit appears as often.

```bash
python -m data.multimnist --setting compositional --output datasets/multimnist/compositional
python -m data.multimnist --setting interpolation --output datasets/multimnist/interpolation
```

| Setting | Split | Digits | Images |
| --- | --- | --- | --- |
| `compositional` | `train`, `val`, `test` | 0 to 3, 75% of the compositions | 30,000, 3,000, 3,000 |
| | `test_ood` | 2 or 3, the other 25% | 3,000 |
| | `test_4`, `test_5` | 4, 5 | 3,000 each |
| `interpolation` | `train`, `val`, `test` | 0, 1 or 3 | 30,000, 3,000, 3,000 |
| | `test_2` | 2 | 3,000 |

A composition is the multiset of an image's digits. A quarter of those of two or three digits appear only in `test_ood`, and every sum is seen in training; `info.json` lists them. The extrapolation splits hold sums seen in training, up to 27, and unseen ones. Training and validation images use MNIST's training digits, the test splits its test digits.

MNIST (LeCun et al., 1998) is licensed [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); torchvision downloads it.

## PokerRules

[`poker_rules.py`](poker_rules.py) lays one to five cards of hearts, ten to ace, along a horizontal line of a 256×256 table, with slight random offsets, and labels each image with its poker hand. The hands of a split are equally frequent.

| Split | Hands | Cards | Images |
| --- | --- | --- | --- |
| `train`, `val`, `test` | nothing | 1 to 4 | 20,000, 2,000, 2,000 |
| | pair | 2 to 4 | |
| | two pair, straight, poker | 4 | |
| `test_three_of_a_kind` | three of a kind | 3 or 4 | 2,000 |
| `test_poker5` | poker | 5 | 2,000 |
| `test_full_house` | full house | 5 | 2,000 |

The card images are taken from the [Cards Image Dataset](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification/data), licensed CC0. Download it from Kaggle and point `--cards` at its `train` directory; each card is the first picture of its folder, such as `ten of hearts`:

```bash
python -m data.poker_rules --cards path/to/cards/train --output datasets/poker_rules
```

The table is a green felt by default; `--background` takes a picture of a table.

## CLEVR-Addition

[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) (Johnson et al., CVPR 2017) is licensed CC BY 4.0. The paper pairs CLEVR images at random and labels each pair with the number of objects in both, which the scene annotations give. Training and validation pairs come from CLEVR's training split, restricted to images of at most six objects (26,132 images, the last 10,000 for validation). The test pairs come from its validation split:

- in distribution, pairs of images of at most six objects;
- extrapolation, pairs including an image of seven objects, with totals up to 12, seen in training;
- extrapolation to new classes, pairs of images of six and seven objects, with totals beyond 12.

## COCOLogic

COCOLogic (Steinmann et al., *Object Centric Concept Bottlenecks*, [arXiv:2505.24492](https://arxiv.org/abs/2505.24492)) groups [COCO](https://cocodataset.org) images (CC BY 4.0) into ten classes defined by logical rules over which objects they show and how many. The paper generates it with the authors' scripts and checks that its class distribution matches theirs.
