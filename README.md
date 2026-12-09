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

Test the Bluesky API client:

```bash
python scripts/test_api.py --actor bsky.app --query "ai" --limit 3
```

Stream live posts from the Jetstream WebSocket:

```bash
python scripts/run_stream.py --limit 10 --lang en
```

Fetch and print the next live English post:

```bash
python scripts/next_english_post.py
```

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

Run the unit tests:

```bash
pytest
```
