# STRIDEN — sports storefront

English Django storefront built around15 products and695 source-rated reviews in the existing ABSA catalogue. It runs independently of model training and does not import PyTorch or load the GPU.

## Run on Windows

From the main project directory:

```powershell
.\storefront\run.ps1 -Port 8001
```

Open [STRIDEN](http://127.0.0.1:8001/). The script uses its own `.venv`, installs `storefront/requirements.txt` on first use, applies SQLite migrations, and starts Django. Stop with Ctrl+C. If script execution is restricted, run:

```powershell
.\storefront\.venv\Scripts\python.exe .\storefront\manage.py runserver 127.0.0.1:8001 --noreload
```

## Included

- Homepage with three rotating sport stories, featured product links, collection photography, product grid and editorial sections.
- All collections, individual collections, full catalogue, keyword search and price/name sorting.
- Product galleries, quantities, related products, original customer reviews, review search and pagination.
- Session shopping bag, add/update/remove, server-calculated Decimal totals and delivery ($8; free from $100).
- Validated demo checkout, SQLite order persistence, session-private confirmation and bag clearing.
- Responsive layouts, keyboard-accessible controls, reduced-motion support, native slider and scroll/hover animation.
- Local product/lifestyle photos, local fonts and an asset-source manifest; no CDN is required for normal use.

Prices are approximate USD demonstration prices. Checkout never requests card details, charges money, or ships products. Reviews are unchanged source texts; missing names and ratings are not fabricated. Images may show a particular variation of a parent product. Image sources and rights notes are recorded in `ASSET_SOURCES.json`; commercial redistribution rights for retail product photos have not been established.

## Data and integration

`catalog.json` is the read-only display catalogue. `scripts/prepare_storefront_catalog.py` builds it from `examples/sports_catalogue_15x50.jsonl` and downloads assets with recorded sources. Do not replace source reviews with generated testimonials. `store/catalog.py` reads this catalogue without touching training data, model checkpoints, or existing ABSA SQLite databases.

`store.sqlite3` contains sessions, demo orders and reviews submitted on the website. Product pages place the compact aspect analysis in a sticky left column and reviews in the right column. The review form collects a name, 1–5 star rating and text; valid submissions are saved, shown newest first and included in the overall customer rating. Imported catalogue reviews stay unchanged. New website reviews enter a persistent analysis queue after commit. A single background worker runs the GPU model in a separate CUDA Python process, saves source-validated results, and merges them with all imported aspects. The page polls status and updates only the aspect panel and job badges; failed jobs offer Retry analysis. Source excerpt links account for the new review order and pagination. GPU inference is never started by a web request.

## Validate

```powershell
.\storefront\.venv\Scripts\python.exe .\storefront\manage.py check
.\storefront\.venv\Scripts\python.exe .\storefront\manage.py test store
node --check .\storefront\static\store\store.js
```

Browser checks covered desktop and390px mobile layouts, menus, images, price sorting, AJAX quantity/add-to-bag, exact cart arithmetic and the complete demo order flow. Local settings are for development; configure secrets, hosts, HTTPS, production static-file serving and a payment provider before a real deployment.

## Source-rated review update

Reviews now contain only text and source stars. Product tiles do not show a fixed review-count label. The store imports actual rated reviews from bounded prefixes of the pinned Amazon Reviews2023 source:500,000 Sports_and_Outdoors rows and100,000 Clothing_Shoes_and_Jewelry rows. English-text filtering and deduplication produce695 reviews with naturally different counts (2–367 per product); these are imported excerpt counts, not complete Amazon totals. Per-review source line/revision and per-category snapshots are retained in review_sources/. Run scripts/update_storefront_reviews.py to reproduce the import. No training data or checkpoints are modified.

## Model57 review insights

The product page reads precomputed source-bound results from analysis/model57.json. Run notebooks/03_export_results_to_site.ipynb or python scripts/export_site_results.py from the repository root. The included export covers the source catalogue; inspect each product's coverage and failed counts instead of assuming every review has a valid prediction. Products without valid/current output hide the AI section. Counts and quotes are labelled as AI analysis; customer star ratings remain separate. Django never loads the GPU model. See docs/GITHUB_WORKFLOW.md for the full pipeline.

### Aspect-based scores

STRIDEN displays the average customer star rating as the sole overall product rating. Up to five aspects have separate sentiment scores (positive 5, negative 1, neutral/mixed 3; one vote per review). Aspect scores never contribute to the overall rating. Complaint notes describe concrete issues explicitly supported by negative excerpts; unclear issues are marked as needing verification rather than copied into the conclusion. Verbatim excerpts appear only in the supporting feedback. Missing/failed reviews are not neutral votes. Partial AI coverage and source excerpts remain visible.

Review storage is created by `python storefront/manage.py migrate`. New checkouts also apply this migration through `run.ps1`. Review forms use CSRF protection, server-side validation and escaped display; submission tests use an isolated test database.

## Automatic analysis of new reviews

Posting a review automatically starts `manage.py process_review_queue --watch` in the background. The worker is serialized by an OS file lock, processes queued reviews in batches, and exits after an idle period. Model weights are released between batches. Interrupted processing jobs are requeued when the next worker starts. Existing catalogue predictions are retained; they are not regenerated.

The local CUDA interpreter is detected at `~/miniconda3/envs/krm_library/python.exe`. On another machine set `STOREFRONT_ANALYSIS_PYTHON` to your CUDA Python executable before starting the site. The website environment needs only its normal Django requirements; model dependencies belong to the CUDA environment.

```powershell
$env:STOREFRONT_ANALYSIS_PYTHON = "D:\path\to\cuda-env\python.exe"
.\run.ps1
```

Queue records and raw answers for website reviews are stored in `Review` rows in SQLite. Statuses are queued, processing, done or failed. Logs: `outputs/site_worker/worker.log` and `outputs/site_worker/model.log`. For a manual recovery pass use the website Python: `python storefront/manage.py process_review_queue`. `STOREFRONT_ANALYSIS_AUTOSTART=0` disables automatic process launching.

The batch export includes `all_topics` so online reviews can promote an aspect previously outside the top five. Overall customer stars remain separate. No confidence or successful analysis is fabricated when the GPU or parser fails.
