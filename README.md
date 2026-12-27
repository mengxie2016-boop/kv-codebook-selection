# Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization

Each model receives one fixed pair of key and value codebooks, selected offline by joint perplexity on held-out calibration data.

Paper: [PDF](paper/kv-codebook-selection.pdf) · [LaTeX source](paper/main.tex)

## Method

Keys are quantized per channel and values per token, using groups of 128 elements and the KIVI storage layout. Each normalized group is represented by four reconstruction levels. EP2-MSE uses hard endpoints; Soft82 uses endpoints at ±0.82 and tail-weighted inner levels with α=3. The supplementary ablation adds unweighted inner levels (α=0) at the same endpoints.

For a model m and candidate pairing p,

    J(m, p) = 1/2 [ NLL(m, p, R=0) + NLL(m, p, R=128) ].

The pairing with the minimum J is shared across layers, datasets, and both residual-window settings. Codebook fitting uses WikiText-2 training sequences 0–3. Selection uses disjoint WikiText-2 training sequences 4–35. Evaluation uses 32 sequences of 2048 tokens from WikiText-2 test and 32 from C4 validation.

The full-validation experiment initially specified joint attention-output error, separately for each model and residual-window setting, as its primary selection rule. The per-model calibration-perplexity rule was adopted after the initial screening. The supplementary α=0 experiment fixes its expanded selection rule before execution.

## Contents

- `src/codebooks.py`: codebook fitting and scalar quantization.
- `src/kv_quant.py`: grouped KV quantization and streaming cache.
- `src/metrics.py`: evaluation metrics.
- `experiments/full_validation.py`: exact self-contained script submitted for the full validation.
- `experiments/alpha0_ablation.py`: exact self-contained supplementary ablation, with previous baseline results embedded.
- `experiments/h2_harness.py`, `experiments/h3_harness.py`: readable copies of the harnesses embedded in the full-validation script.
- `select_pairing.py`: calibration-only selection utility.
- `analyze_and_plot.py`: reproduces tables, confidence intervals, and vector figures.
- `results/`: merged full-validation results, the alpha=0 ablation results, fitted codebooks, and derived analysis files.
- `paper/`: final paper PDF and LaTeX source, including all figures and tables.
- `analyze_expanded.py`: reproduces the nine-candidate analysis, tables, and vector figures.

## Reproduction

Install dependencies with `python -m pip install -r requirements.txt`. Run the following commands from the repository root.

GPU experiments require Python, PyTorch, Transformers 5.x, datasets, accelerate, NumPy, pandas, PyArrow, Hugging Face Hub, and safetensors.

    python experiments/full_validation.py
    python experiments/alpha0_ablation.py

The scripts detect one or two CUDA GPUs. On Kaggle, enable GPU T4×2 and Internet access. Evaluation uses batch size 1, no attention mask, and inference mode. The implementation simulates quantization; it does not benchmark packed inference kernels.

Outputs are written to `/kaggle/working/` on Kaggle, `/content/` on Google Colab, and `experiments/full_validation_out/` or `experiments/alpha0_ablation_out/` otherwise. To analyze newly generated results, copy `full_validation_results.json` and `alpha0_ablation_results.json` into `results/`, or pass their paths to `analyze_expanded.py` with `--full` and `--alpha0`. The ablation script contains the original baseline results and can run independently of the full-validation script.

To reproduce the earlier four-candidate CPU analysis and figures:

    python analyze_and_plot.py --out analysis

To print the selected nine-candidate pairing from saved results:

    python select_pairing.py results/alpha0_ablation_results.json --expanded

To print the four-candidate pairing:

    python select_pairing.py results/full_validation_results.json

## Selected pairings

The paper uses the nine-candidate rule fixed before the alpha=0 ablation: each of K and V uses EP2-MSE (H), e=0.82 with alpha=3 (S3, Soft82), or e=0.82 with alpha=0 (S0).

| Model | Nine-candidate selection (K/V) | Four-candidate selection (K/V) |
|---|---|---|
| Llama-3.2-3B-Instruct | H/S0 | H/S3 |
| Qwen2.5-3B-Instruct | S0/S3 | S3/S3 |
| Ministral-3-3B-Instruct-2512 | H/S3 | H/S3 |

## Analysis of the expanded selection

    python analyze_expanded.py --out analysis_expanded

This writes all paper tables, including the appendix table, the vector figures fig1_method, fig2_calibration_grid, fig3_test_pairings, fig4_confidence_intervals, and fig5_aoe_vs_perplexity, and analysis_expanded.json. `analyze_and_plot.py` reproduces the earlier four-candidate analysis.

`results/alpha0_ablation_results.json` contains the supplementary ablation and the embedded full-validation rows.

## Building the paper

    cd paper
    pdflatex main.tex
    pdflatex main.tex

## License

The code is released under the [MIT License](LICENSE). The paper is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
