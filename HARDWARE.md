# Hardware and Runtime Notes

ViPRA prediction has two compute-heavy steps.

## ESM2 embeddings

- Default model: `esm2_t36_3B_UR50D`.
- GPU: strongly recommended.
- CUDA: the supplied `environment_vipra.yml` targets PyTorch 2.3.1 with CUDA
  12.1.
- CPU: possible for very small tests, but slow and memory intensive.

## OpenFold embeddings

- Default OpenFold weights: `software_release/openfold_params/params_model_1.npz`.
- GPU: required for practical use.
- CUDA: the supplied `environment_openfold_vipra.yml` targets PyTorch 2.1 with
  CUDA 11.8, matching the environment used for the release checks.
- Memory: requirements depend strongly on protein length and MSA depth. The
  wrapper's FASTA-only path creates single-sequence OpenFold inputs, which is
  lighter than large MSA-derived runs but still benefits from a modern NVIDIA
  GPU.

## Running without a GPU

For inspection or testing, pass `--device cpu --openfold-device cpu`, but expect
long runtimes. For real prediction, use a CUDA-capable GPU.

## Environment separation

The prediction wrapper can be run from the ViPRA environment while launching the
OpenFold step through a separate Python executable:

```bash
export VIPRA_OPENFOLD_PYTHON=/path/to/vipra-openfold/bin/python
python software_release/vipra_predict.py \
  --fasta examples/example.fasta \
  --output-dir outputs/example
```
