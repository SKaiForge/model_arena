# Model Arena

See [the design document](docs/design.md) for scope, result scoring, evaluation,
and implementation details, and the [product roadmap](docs/roadmap.md) for
future phases.

A local prototype for comparing language models. The setup contains a FastAPI
backend and a Streamlit frontend. The backend lists DigitalOcean models, runs
inference comparisons, and evaluates answers with an LLM judge.

## Requirements

- Python 3.11+

## Run locally

Open two terminals from the repository root.

```bash
cp .env.example .env
```

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
set -a
source .env
set +a
cd backend
uvicorn app.main:app --reload
```

The health endpoint is available at <http://localhost:8000/health>.

`GET /models` lists model IDs exposed by the DigitalOcean inference endpoint as
`{"models": [...]}`. `POST /experiments` accepts a `prompt` and between two
and six distinct `model_ids`, stores a queued job in SQLite, and returns its
ID. Inference runs concurrently in the background. Poll
`GET /experiments/{id}` for `queued`, `running`, `completed`, or `failed`
status. `GET /experiments` returns the saved history, newest first, including
the prompt, model IDs, status, and results for each experiment. The prototype
does not have authentication or separate user accounts, so history is shared
by whoever uses the configured SQLite database. Completed results include output, measured latency, and total tokens
when the provider reports usage. A judge is selected randomly from the
configured open-model candidates, excluding models in the comparison. The
judge scores relevance, accuracy, and conciseness using both pointwise and
listwise evaluation; pointwise values populate `metrics`, while listwise
values and judge errors are returned under `evaluation`. Faithfulness is not
evaluated or shown in the UI, and cost remains `null`. Individual inference
failures appear in that model's `error` field. Judge calls add inference
requests and may incur usage charges. The default database is
`backend/experiments.sqlite3`; set `EXPERIMENTS_DB_PATH` to use a different
file. Jobs run as in-process FastAPI background tasks, so keep the backend
running while experiments are executing.

### Frontend

In the second terminal:

```bash
source .venv/bin/activate
pip install -r frontend/requirements.txt
set -a
source .env
set +a
streamlit run frontend/app.py
```

The frontend checks the backend health endpoint, loads available models, and
lets you submit a prompt for two to six selected models. It creates an
experiment and polls for completion, then shows pointwise scores, separate
listwise scores, a weighted answer-quality score, individual quality metrics,
inference metrics, and expandable answers. The sidebar also lists previous
experiments and lets you reopen their saved results. The answer-quality score
combines pointwise relevance, accuracy, and conciseness using configurable
relative weights in the sidebar. Cost calculation and ranking across efficiency
metrics are not implemented yet. To use a different backend address, update
`BACKEND_URL` in `.env` before starting Streamlit.

Run frontend tests from the `frontend/` directory:

```bash
../.venv/bin/python -m pytest
```

## Run backend tests

```bash
source .venv/bin/activate
cd backend
pytest
```
