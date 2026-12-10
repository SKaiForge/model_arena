# Model Arena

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

#### API

- `GET /models` lists model IDs exposed by the DigitalOcean inference endpoint
  as `{"models": [...]}`.
- `POST /experiments` accepts a `prompt` and two to six distinct `model_ids`,
  stores a queued experiment in SQLite, and returns its ID.
- `GET /experiments/{id}` returns the experiment status: `queued`, `running`,
  `completed`, or `failed`.
- `GET /experiments` returns saved history, newest first, including each
  experiment's prompt, model IDs, status, and results.

#### Execution and evaluation

Inference runs concurrently in the background. Completed results include
model output, measured latency, and total tokens when reported by the provider.
Individual inference failures appear in that model's `error` field.

A judge is selected randomly from the configured open-model candidates,
excluding models in the comparison. It scores relevance, accuracy, and
conciseness using pointwise and listwise evaluation. Pointwise scores populate
`metrics`; listwise scores and evaluation errors are returned under
`evaluation`. Faithfulness is not evaluated or shown in the UI, and cost
remains `null`. Judge calls add inference requests and may incur usage charges.

#### History and persistence

The prototype has no authentication or separate user accounts, so history is
shared by users of the same configured SQLite database. The default database
is `backend/experiments.sqlite3`; set `EXPERIMENTS_DB_PATH` to use a different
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

The frontend checks backend health, loads available models, and lets you submit
a prompt for two to six selected models. It creates an experiment and polls
until it completes or fails.

#### Results

- The comparison table shows the weighted answer-quality score, relevance,
  accuracy, conciseness, latency, token usage, cost, and status.
- Model details appear before the table. Two or three model results are shown
  side by side; four to six are shown in expandable cards.
- Model details and the table have separate sort controls. Each can be sorted
  by answer quality, relevance, accuracy, conciseness, latency, token count, or
  cost.
- Model details include pointwise and listwise scores, judge information,
  inference metrics, and the model's response.

The answer-quality score combines pointwise relevance, accuracy, and
conciseness using configurable relative weights in the sidebar. Cost
calculation and a combined efficiency ranking are not implemented; the table
can still be sorted by the individual latency, token, and cost fields.

#### Experiment history and configuration

The sidebar lists previous experiments and lets you reopen their saved
results. To use a different backend address, update `BACKEND_URL` in `.env`
before starting Streamlit.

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
