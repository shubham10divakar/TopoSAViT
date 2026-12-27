<div align="center">

# TopoSA-ViT

### Topological Structure-Aware Vision Transformer for Fine-Grained Plant Disease Classification

**Subham Divakar** · **Dr. Rojalina Priyadarshini**

## 🏆 Accepted at RAIT 2027

**7th International Conference on Recent Advances in Information Technology**<br>
**Indian Institute of Technology (Indian School of Mines), Dhanbad**<br>
March 12-13, 2027 · Technical sponsor: IEEE · 35% acceptance rate from 550+ submissions

[![RAIT 2027](https://img.shields.io/badge/RAIT%202027-Accepted-8b1e1e)](https://people.iitism.ac.in/~rait/)
![Venue](https://img.shields.io/badge/IIT%20(ISM)-Dhanbad-1f3a5f)
![Keras 3](https://img.shields.io/badge/Keras-3-d00000)
[![Kaggle notebook](https://img.shields.io/badge/Kaggle-Notebook-20beff)](https://www.kaggle.com/code/shubhamdivakar/toposavit-rait-2027)
[![License: MIT](https://img.shields.io/badge/License-MIT-2e7d32)](LICENSE)

</div>

TopoSA-ViT adds a learned structural bias to self-attention. A small convolutional
descriptor summarises the local structure around each token, and tokens with similar
descriptors attend to each other more strongly. This repository contains the Keras 3
implementation, the trained weights, the original experiment notebook and its results.

## Results

Six PlantVillage classes, 1,240 validation images, best epoch (19 of 30):

| Accuracy | Macro F1 | Weighted F1 | Parameters | Topology pathway |
|:---:|:---:|:---:|:---:|:---:|
| **99.76%** | **99.77%** | **99.76%** | 6.94 M | 0.13 M (1.9%) |

| Class | Precision | Recall | F1 | Images |
|---|:---:|:---:|:---:|:---:|
| Apple, scab | 1.0000 | 1.0000 | 1.0000 | 124 |
| Apple, black rot | 1.0000 | 0.9921 | 0.9960 | 126 |
| Corn, common rust | 0.9917 | 1.0000 | 0.9958 | 238 |
| Corn, healthy | 1.0000 | 0.9919 | 0.9959 | 247 |
| Tomato, early blight | 1.0000 | 1.0000 | 1.0000 | 200 |
| Tomato, healthy | 0.9967 | 1.0000 | 0.9984 | 305 |

Three images are misclassified: two healthy corn leaves as common rust, and one apple
black rot leaf as healthy tomato.

![Training curves](results/training_curves_v2.png)

| Confusion matrix | Per-class metrics |
|:---:|:---:|
| ![Confusion matrix](results/confusion_matrix.png) | ![Per-class metrics](results/per_class_metrics_v2.png) |

The topology weight λ is learned separately for each attention head. It starts at 0.1
and averages 0.141 over all heads after training, with the largest values in the last stage:

![Learned topology weights](results/lambda_analysis.png)

### Where the numbers come from

- The results were produced by the original **PyTorch** notebook,
  [`notebooks/toposavit-rait-2027.ipynb`](notebooks/toposavit-rait-2027.ipynb), on a Kaggle T4 GPU.
  It is also [on Kaggle](https://www.kaggle.com/code/shubhamdivakar/toposavit-rait-2027).
- The Keras weights are **converted from that checkpoint**, not retrained. On random inputs
  the two models' logits differ by less than 0.001, and `tests/` checks this.
- The dataset is not included, so the Keras model has not been re-scored on PlantVillage
  here. `scripts/evaluate.py` does that once you have the data.

### Evaluation protocol

- The data is a random 80/20 image-level split with seed 42, from a single run.
- The best epoch was chosen by weighted F1 on the same validation split that is reported.
  There is no separate test set.
- PlantVillage can contain several photos of one leaf, and an image-level split does not
  keep them together.
- The descriptor is topology-inspired: its branches are motivated by connected components,
  loops and persistence, but it does not compute persistent homology.

## Method

$$
A_h = \mathrm{softmax}\left(\frac{Q_h K_h^\top}{\sqrt{d}} + B_h + \lambda_h\,\phi(T)\right),
\qquad
\phi(T)_{ij} = -\frac{\lVert T_i - T_j \rVert^2}{d_T}
$$

$B_h$ is a relative position bias, $\lambda_h$ is a learned weight per head, and $T$ is the
layer-normalised descriptor with $d_T = 16$ channels.

| Stage | Tokens | Channels | Blocks | Heads |
|---|:---:|:---:|:---:|:---:|
| Conv stem | 28 × 28 | 128 | - | - |
| 0 | 28 × 28 | 128 | 2 | 2 |
| 1 | 14 × 14 | 192 | 2 | 4 |
| 2 | 7 × 7 | 256 | 4 | 4 |
| 3 | 7 × 7 | 256 | 2 | 8 |

Each stage computes one descriptor and shares it across its blocks.

## Usage

```bash
git clone https://github.com/shubham10divakar/TopoSAViT.git
cd TopoSAViT
pip install -r requirements.txt
```

Keras runs on the PyTorch backend by default. The data pipeline uses torchvision, so
PyTorch is needed in any case.

**Load the trained model**

```python
from toposa import build_toposa_vit

model = build_toposa_vit()
model.load_weights("weights/toposa_vit.weights.h5")
logits = model.predict(images)  # [N, 224, 224, 3], ImageNet-normalised
```

**Evaluate and train.** Point `--data` at the PlantVillage `raw/color` folder, which has
one subfolder per class.

```bash
python scripts/evaluate.py --data path/to/raw/color
python scripts/train.py --data path/to/raw/color --out runs/toposa_vit
python scripts/train.py --data path/to/raw/color --out runs/no_topo --no-topo
```

`--no-topo` trains the ablation without the descriptor and the topology bias.

**Test**

```bash
pytest
```

### Differences from the notebook

The architecture, augmentation, split and hyperparameters follow the notebook. Two training
details differ, so a new Keras run will not match the original log exactly: Keras trains in
full precision instead of mixed precision, and it carries leftover accumulated gradients
into the next epoch instead of dropping them.

## Repository layout

```
toposa/      Keras model, layers, data pipeline, weight conversion, reports
scripts/     train, evaluate, convert_weights, export_notebook_results
notebooks/   original PyTorch experiment with its saved output
weights/     Keras weights and the original PyTorch checkpoint
results/     training log, classification report and figures
results/v1/  curves and checkpoint of an earlier prototype, not the reported model
tests/       parity with the PyTorch model, parameter counts, ablation
```

`confusion_matrix.png`, `lambda_analysis.png` and the log and report files were rebuilt by
`scripts/export_notebook_results.py` from the notebook output and the checkpoint. The
`*_v2.png` figures are the notebook's originals.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{divakar2027toposavit,
  title     = {{TopoSA-ViT}: Topological Structure-Aware Vision Transformer for
               Fine-Grained Plant Disease Classification},
  author    = {Divakar, Subham and Priyadarshini, Rojalina},
  booktitle = {7th International Conference on Recent Advances in Information
               Technology (RAIT)},
  address   = {Dhanbad, India},
  year      = {2027},
  note      = {Accepted, to appear}
}
```

Page numbers and a DOI will be added when the proceedings are published.

## License

The code and weights are released under the [MIT License](LICENSE). The PlantVillage
dataset is not included and has its own terms.
