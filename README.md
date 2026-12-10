# Blue-Sky Sentiment Analysis

Real-time sentiment analysis pipeline for incoming Bluesky posts (`positive`, `neutral`, `negative`).

## Step 1: WebSocket Stream & Bluesky API Setup

This stage sets up:
- **Live Post Streaming (`BlueskyStreamClient`)**: Connects to Bluesky's Jetstream v2 WebSocket (`wss://jetstream.us-east.bsky.network/xrpc`) filtered to `app.bsky.feed.post` commit events, normalizes incoming posts into `BlueskyPost`, tracks sequence cursors, and supports language filtering.
- **Bluesky API Access (`BlueskyAPIClient`)**: Async ATProto client supporting unauthenticated public reads (`https://public.api.bsky.app`) as well as optional authenticated sessions (`https://bsky.social` with `BSKY_HANDLE` + `BSKY_APP_PASSWORD`) for profile lookups, author feeds, post search, post hydration, and home timelines.

## Quickstart (Fresh Clone)

Anyone cloning this repository can run the sentiment analyzer right away using the bundled pretrained model (`models/sentiment_model.joblib`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Classify live incoming English Bluesky posts immediately (no .env required)
python scripts/stream_sentiment.py --limit 10

# Filter the live stream for posts containing a specific word (e.g. McDonalds)
python scripts/stream_sentiment.py --keyword McDonalds --limit 5

# Or classify a single post offline
python scripts/stream_sentiment.py --text "Loving how fast Bluesky feels today!"
```

*(If `models/sentiment_model.joblib` is absent, `stream_sentiment.py` automatically downloads `cardiffnlp/tweet_eval` and trains a fresh model on first run.)*

## Optional Setup (Authenticated API & Package Install)

1. Optionally install the package in editable mode so `python -m bluesky_sentiment` also works from anywhere:

```bash
pip install --no-deps -e .
```

2. (Optional) Configure credentials in `.env` if you want authenticated API endpoints (`search_posts`, `get_timeline`); public API reads, live Jetstream WebSockets, and the sentiment model work without credentials:

```bash
cp .env.example .env
```

## Running

Prepare the `cardiffnlp/tweet_eval` dataset splits (`data/processed/`):

```bash
python scripts/prepare_dataset.py
```

Train, tune on `validation`, and evaluate the 3-class sentiment model on `test`:

```bash
python scripts/train_model.py
```

Classify live incoming English Bluesky posts in real time:

```bash
python scripts/stream_sentiment.py --limit 10 --lang en
```

Filter the live stream by keyword:

```bash
python scripts/stream_sentiment.py --keyword McDonalds --limit 5
```

## Dataset Attribution

The processed splits in `data/processed/` are derived from the `sentiment` configuration of [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (originally from SemEval-2017 Task 4), licensed under **CC BY 3.0** (subject to original source terms).
