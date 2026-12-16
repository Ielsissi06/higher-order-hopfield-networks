# Higher-Order Hopfield Networks

How does similarity between memories affect exact recall? This project compares the classical Hopfield network with even-order polynomial networks on random binary patterns, correlated synthetic patterns and MNIST digits.

1. **Capacity** varies the number of stored memories at 10% noise.
2. **Noise robustness** varies corruption from 0% to 45%.
3. **Crosstalk** measures overlap and classifies retrieval failures.
4. **Background removal** compares MNIST images before and after removing pixels black in every stored image.
5. **Interaction order** compares orders 2, 4, 6 and 8.

## Run

From the repository root, using Python 3.14 and a virtual environment on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 0[1-5]_*.ipynb
```

You can also open any numbered notebook in JupyterLab and run all cells. The first run downloads MNIST to the ignored `data/` folder. Each notebook creates [results/](results/) for CSVs and [figures/](figures/) for PNGs if needed.

`hopfield_classic.py` is the independent reference. `hopfield_poly.py` accepts any positive even `n` and defaults to 4. The notebooks share sampling and noise code in `experiment_utils.py`. See [validation results](VALIDATION.md) for the comparison with the paper.
