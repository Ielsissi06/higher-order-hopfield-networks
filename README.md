# Higher-Order Hopfield Networks

This project investigates how similarity between stored memories affects retrieval accuracy in Hopfield networks. We compare classical Hopfield networks with higher-order polynomial networks using random binary patterns, correlated synthetic patterns, and MNIST handwritten digits.

## Experiments

1. **Memory Capacity** — How the number of stored memories affects retrieval.
2. **Noise Robustness** — How well networks recover corrupted memories.
3. **Crosstalk** — How similarity between memories affects retrieval.
4. **Background Removal** — Whether removing shared background pixels improves MNIST retrieval.
5. **Interaction Order** — Comparing second-, fourth-, sixth-, and eighth-order networks.

## Repository Structure

- `hopfield_classic.py` — Classical Hopfield network.
- `hopfield_poly.py` — Fourth-order polynomial Hopfield network.
- `01_capacity.ipynb` through `05_interaction_order.ipynb` — Experiment notebooks.
- `.csv` files — Experimental results.
- `.png` files — Generated figures.

## Key Findings

Higher interaction orders substantially improve retrieval of correlated memories. Removing shared background pixels also improves MNIST retrieval, although it changes the number of neurons and therefore does not isolate the effect of reduced crosstalk.