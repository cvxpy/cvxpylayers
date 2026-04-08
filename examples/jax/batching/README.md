# Batching

Solve a batch of least-squares problems in one call using `CvxpyLayer`.

The first dimension of each parameter array is the batch dimension. The layer solves all problems in the batch and returns a batched solution with gradients.

## Run

```bash
python -m pip install -e "../../..[jax]"
python batching.py
```
