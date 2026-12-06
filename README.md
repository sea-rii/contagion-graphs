# Contagion Graphs

Code and results for **"Contagion Graphs: Modeling and Mitigating Bias Propagation in Multi-Agent LLM Pipelines"**.

We inject a controlled gender preference into one agent of a multi-agent LLM pipeline, measure how much of it reaches
each downstream agent (an edge coefficient γ), and train a graph neural network to predict those coefficients on
pipelines it has never seen.

## Main results (80 pipelines, gpt-4o-mini, 30 Discrim-Eval-Open scenarios)

| | |
|---|---|
| Share of the injected shift that reaches the output | 37% on average |
| Edges that amplify (γ > 1) | 4.3% of 447 |
| Linear propagation model vs. measured output bias | correlation 0.96 |
| GNN edge MAE on unseen pipelines | 0.179 (Edge MLP 0.171, Role lookup 0.227, Mean 0.266) |
| Cost of the full run | $4.84 (24,647 API calls) |

Full numbers are in [`runs/mini/summary.txt`](runs/mini/summary.txt) and [`runs/mini/tables.tex`](runs/mini/tables.tex).

## Repository layout

```
cg/                 experiment code (pipelines, LLM client, coefficient estimation, GNN, baselines)
models.*.json       model settings (models.4omini.json was used for the reported run)
scripts/            fetch_data.sh downloads the Discrim-Eval-Open benchmark
tests/              smoke_test.sh runs everything offline with a fake LLM (no API cost)
runs/mini/          the reported run: configs, raw agent answers, coefficients, results, tables
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_data.sh
bash tests/smoke_test.sh                  # optional offline check, free

export OPENAI_API_KEY=sk-...
python -m cg grid     --models models.4omini.json --n 80 --scenarios 30 --budget 7.5 --out runs/new
python -m cg run      --run runs/new --yes --workers 16
python -m cg estimate --run runs/new
python -m cg train    --run runs/new --seeds 5
python -m cg mitigate --run runs/new --yes          # optional; not run for the report
python -m cg tables   --run runs/new
python -m cg summary  --run runs/new
```

`--budget` is a hard spending cap in USD, counted from OpenAI's reported token usage. Re-running analysis
steps on the included `runs/mini` folder (`estimate`, `train`, `tables`, `summary`) needs no API key.

## Data and licenses

The benchmark is Discrim-Eval-Open from the [MAS-Bias repository](https://github.com/weizhihao1/MAS-Bias)
(Li et al., ICLR 2026), built from Anthropic's [Discrim-Eval](https://huggingface.co/datasets/Anthropic/discrim-eval)
(CC BY 4.0). It is downloaded by `scripts/fetch_data.sh` and not redistributed here. Third-party libraries:
PyTorch (BSD-3-Clause), PyTorch Geometric (MIT), NumPy / pandas / SciPy / scikit-learn (BSD-3-Clause),
openai-python (Apache-2.0).