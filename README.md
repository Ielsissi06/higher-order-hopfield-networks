# Higher-Order Hopfield Networks

### Retrieval of Correlated Memories

Georgia Institute of Technology | December 2026

**Author:** Ismail Elsissi

## Overview

This project investigates how similarity between stored memories affects retrieval accuracy in Hopfield networks.

We compare classical Hopfield networks with higher-order polynomial networks using three types of memories:

- **Random binary patterns:** Independent memories used to establish baseline performance.
- **Synthetic correlated patterns:** Memories with controlled overlap used to study crosstalk.
- **MNIST images:** Handwritten digits used to study retrieval of naturally correlated memories.

We evaluate how memory capacity, input noise, memory overlap, interaction order, and background removal affect exact retrieval accuracy.

## Repository Structure

**Model implementations**
- `hopfield_classic.py` — Classical Hopfield network using Hebbian weights and asynchronous updates.
- `hopfield_poly.py` — Fourth-order polynomial Hopfield network.

**Experimental notebooks**
- `01_capacity.ipynb` — Memory capacity versus stored-pattern count.
- `02_noise_robustness.ipynb` — Retrieval accuracy under increasing input noise.
- `03_crosstalk.ipynb` — Controlled memory overlap and retrieval failures.
- `04_background_removal.ipynb` — Retrieval before and after removing shared background pixels.
- `05_interaction_order.ipynb` — Comparison of polynomial interaction orders \(n=2,4,6,8\).

**Results and figures**
- `*.csv` — Experimental results.
- `*.png` — Generated figures and visualizations.
- `requirements.txt` — Python dependencies.

## Reproducing the Results

Clone the repository:

```bash
git clone https://github.com/Ielsissi06/higher-order-hopfield-networks.git
cd higher-order-hopfield-networks
```

Install the required dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Open Jupyter:

```bash
jupyter lab
```

Run the numbered experiment notebooks in order. The MNIST dataset is downloaded automatically using `torchvision`.

The notebooks contain the model comparisons, retrieval tests, and figure-generation code. Experimental results are also provided as CSV files.

## Results

Higher-order interactions substantially improved exact memory retrieval, particularly when stored memories were highly correlated.

For mixed-digit MNIST images with \(P=10\) memories and 10% input noise:

| Interaction order | Retrieval accuracy |
|---|---:|
| \(n=2\) | 0% |
| \(n=4\) | 0% |
| \(n=6\) | 20.7% |
| \(n=8\) | 91.0% |

Background removal produced further improvements. At \(P=20\), eighth-order retrieval increased from 0% to 100% for same-digit MNIST and from 21% to 100% for mixed-digit MNIST.

These results suggest that accurate associative memory depends on both the network's interaction rule and how memories are represented.

## Figures

[Memory capacity](capacity_original.png) | [Noise robustness](noise_robustness.png) | [Crosstalk](crosstalk_synthetic.png)

[Background removal](background_interaction_order.png) | [Interaction order](interaction_order_mnist.png) | [Spurious attractor example](spurious_attractor_example.png)