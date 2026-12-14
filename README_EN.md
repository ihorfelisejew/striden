# Master_ABSA — review analysis and STRIDEN

[Українською](README.md)

A master's research project combining Qwen3-4B-Instruct-2507 with a QLoRA adapter, source-bound aspect/opinion evidence, and semantic property grouping with all-mpnet-base-v2. STRIDEN is a Django sports storefront that displays the resulting aspect profiles beside original reviews.

## Storefront quick start

Python 3.11+ and PowerShell are required on Windows. Precomputed analysis is included; browsing the store does not require a GPU.

```powershell
$env:STOREFRONT_ANALYSIS_AUTOSTART = "0"
.\run.ps1
```

Open [http://127.0.0.1:8001/](http://127.0.0.1:8001/). The launcher creates an isolated Django environment, installs its dependencies, and applies database migrations. Stop with Ctrl+C.

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r storefront/requirements.txt
python storefront/manage.py migrate
STOREFRONT_ANALYSIS_AUTOSTART=0 python storefront/manage.py runserver 127.0.0.1:8001
```

The catalogue has 15 products, four collections and 695 source reviews. Submitted reviews, sessions and demo orders use a local SQLite database excluded from Git. Checkout does not collect real payments.

## Project layout

- [absa/](absa/): dataset validation, training, inference, output contracts and export.
- [storefront/](storefront/): web application, review storage and background queue.
- [notebooks/](notebooks/): numbered research workflows; the notebook table is in the Ukrainian README.
- [configs/](configs/), [data/model57/](data/model57/): semantic configuration and hash-bound prepared data.
- [models/model57/](models/model57/): complete selected adapter and tokenizer; adapter weights use Git LFS.
- [outputs/model57/](outputs/model57/): compact frozen predictions and reports.
- [scripts/](scripts/), [tests/](tests/), [docs/](docs/): tools, checks and documentation.

Notebook execution outputs are cleared. GPU experiments and training require explicit `RUN_*` opt-in. The selected adapter is never automatically replaced by an experimental candidate.

## Models and reproducibility

The prepared corpus has 977 TRAIN and 60 DEV reviews. Labels are AI-derived; DEV was used for selection and is not an independent human gold test.

The original frozen report contains **65.41% Stable Joint F1** and **48.75% Fine Joint F1**. Reproduce it without model files or ML dependencies:

```bash
python scripts/evaluate_frozen.py
```

Later few-shot experiments are recorded separately in [docs/experiments/](docs/experiments/README.md).

The original adapter is included through **Git LFS** (126.06 MiB), alongside its tokenizer and configuration. Install Git LFS before cloning, or run `git lfs pull` in an existing checkout. Public base and semantic model weights are downloaded from pinned revisions by the provided scripts. [MODEL57.md](docs/MODEL57.md) contains the commands and hash verification. Install model dependencies in a CUDA-enabled environment using `requirements.txt`, `requirements-training.txt`, or `requirements-research.txt` as appropriate. The storefront itself needs only `storefront/requirements.txt`.

To enable analysis of new reviews, configure `STOREFRONT_ANALYSIS_PYTHON` and `STOREFRONT_ANALYSIS_AUTOSTART=1` after preparing the models. Inference runs in a separate worker; the web process does not load PyTorch. [Storefront documentation](storefront/README.md) describes the queue.

## Checks and source export

```bash
python -m pip install -r storefront/requirements.txt
python -m unittest tests.test_workflow.DatasetTests tests.test_site_export tests.test_dynamic_categories tests.test_semantic_grouping tests.test_semantic_worker tests.test_fewshot_experiment
python scripts/evaluate_frozen.py
python storefront/manage.py check
python storefront/manage.py test store
python scripts/check_github_package.py
python scripts/build_source_package.py --destination ../Master_ABSA_GitHub
```

The optional export creates a verified directory and ZIP with a SHA-256 inventory, including the selected adapter. Git can also use the working directory directly. Public base weights, training checkpoints, environments, local databases, credentials, thesis documents and thesis figures are excluded. Nothing is uploaded by these scripts. See [repository preparation](docs/GITHUB_WORKFLOW.md) and [data/asset provenance](docs/DATA_AND_ASSETS.md).
