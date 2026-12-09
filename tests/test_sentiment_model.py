"""Unit tests for text normalization, sentiment classifier, and training utilities."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from bluesky_sentiment import SentimentClassifier, normalize_post_text

_TRAIN_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "train_model.py"
_SPEC = importlib.util.spec_from_file_location("train_model", _TRAIN_SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
train_model = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train_model)


def _synthetic_corpus() -> tuple[list[str], list[int]]:
    texts = [
        "I love this amazing day!",
        "Fantastic news, so happy and excited!",
        "Best movie ever, wonderful acting!",
        "The meeting is at 3pm in room 204.",
        "Just finished reading the article on economics.",
        "Walking to the grocery store now.",
        "This service is terrible and awful!",
        "Worst experience ever, completely broken and frustrating.",
        "I hate waiting in this miserable rain.",
    ] * 4
    labels = [2, 2, 2, 1, 1, 1, 0, 0, 0] * 4
    return texts, labels


def test_normalize_post_text_replaces_urls_mentions_and_whitespace() -> None:
    raw = "Hey   @alice.bsky.social check https://bsky.app/profile/test\nnow!"
    assert normalize_post_text(raw) == "Hey @user check <url> now!"


@pytest.mark.parametrize("model_type", ["logreg", "linear_svc"])
def test_sentiment_classifier_fit_predict_evaluate_and_save_load(
    model_type: str,
    tmp_path: Path,
) -> None:
    texts, labels = _synthetic_corpus()
    clf = SentimentClassifier.fit_new(
        texts,
        labels,
        model_type=model_type,  # type: ignore[arg-type]
        word_min_df=1,
        char_min_df=1,
    )

    pos = clf.predict_one("So happy, this is amazing!")
    neg = clf.predict_one("Terrible, awful, and completely broken!")
    assert pos.sentiment == "positive"
    assert neg.sentiment == "negative"
    assert set(pos.scores.keys()) == {"negative", "neutral", "positive"}
    assert pytest.approx(sum(pos.scores.values()), abs=1e-2) == 1.0

    metrics = clf.evaluate(texts, labels)
    assert metrics.accuracy > 0.9
    assert metrics.macro_f1 > 0.9

    saved = clf.save(tmp_path / f"{model_type}.joblib")
    reloaded = SentimentClassifier.load(saved)
    assert reloaded.predict_one("So happy, this is amazing!").sentiment == "positive"


def test_select_best_model_returns_valid_winner() -> None:
    texts, labels = _synthetic_corpus()
    candidates = (
        train_model.CandidateConfig("logreg", 1.0, "balanced"),
        train_model.CandidateConfig("linear_svc", 0.5, "balanced"),
    )
    # Use word_min_df/char_min_df defaults on a slightly larger copy
    model, cfg, leaderboard = train_model.select_best_model(
        texts * 2,
        labels * 2,
        texts[:9],
        labels[:9],
        candidates=candidates,
    )
    assert len(leaderboard) == 2
    assert cfg.model_type in {"logreg", "linear_svc"}
    assert "val_macro_precision" in leaderboard[0]
    assert "val_per_class" in leaderboard[0]
    assert model.metadata["optimized_for"] == "macro_f1"
    assert model.predict_one("I love this wonderful day").sentiment == "positive"


def test_load_or_train_uses_existing_and_bootstraps_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import datasets

    texts, labels = _synthetic_corpus()
    model_path = tmp_path / "sentiment_model.joblib"

    def fake_load_dataset(name: str, config: str):
        assert (name, config) == ("cardiffnlp/tweet_eval", "sentiment")
        return {
            "train": [{"text": text, "label": label} for text, label in zip(texts, labels)]
        }

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    bootstrapped = SentimentClassifier.load_or_train(
        model_path,
        word_min_df=1,
        char_min_df=1,
    )
    assert model_path.exists()
    assert bootstrapped.predict_one("I love this wonderful day!").sentiment == "positive"

    # Existing file is loaded directly without calling load_dataset again
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not download")),
    )
    loaded = SentimentClassifier.load_or_train(model_path)
    assert loaded.predict_one("Terrible and broken!").sentiment == "negative"


def test_cli_text_mode_classifies_without_network(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from bluesky_sentiment.__main__ import main as cli_main

    texts, labels = _synthetic_corpus()
    model_path = tmp_path / "model.joblib"
    SentimentClassifier.fit_new(
        texts,
        labels,
        word_min_df=1,
        char_min_df=1,
    ).save(model_path)

    cli_main(["--model-path", str(model_path), "--text", "Amazing and wonderful!"])
    out = capsys.readouterr().out
    assert "Sentiment: positive" in out


def test_cli_keyword_filter_classifies_only_matching_stream_posts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from atproto import models

    from bluesky_sentiment.__main__ import main as cli_main
    from bluesky_sentiment.stream import BlueskyStreamClient

    texts, labels = _synthetic_corpus()
    model_path = tmp_path / "model.joblib"
    SentimentClassifier.fit_new(
        texts,
        labels,
        word_min_df=1,
        char_min_df=1,
    ).save(model_path)

    def make_commit(text: str, seq: int):
        return models.NetworkBskyJetstreamSubscribeEvents.Commit(
            collection="app.bsky.feed.post",
            did=f"did:plc:user{seq}",
            operation="create",
            rev="3kabc123",
            rkey=f"rkey{seq}",
            seq=seq,
            time="2026-12-08T16:50:00.000000Z",
            cid=f"bafy{seq}",
            record=models.AppBskyFeedPost.Record(
                text=text,
                created_at="2026-12-08T16:50:00Z",
                langs=["en"],
            ),
        )

    events = [
        make_commit("Walking to the grocery store now.", 1),
        make_commit("I love McDonalds fries, so amazing!", 2),
        make_commit("Terrible experience at mcdonalds today.", 3),
    ]

    async def fake_start(self, on_post, on_error=None, max_posts=None):
        delivered = 0
        for event in events:
            post = self.extract_post(event)
            if post is not None:
                await on_post(post)
                delivered += 1
                if max_posts is not None and delivered >= max_posts:
                    break

    monkeypatch.setattr(BlueskyStreamClient, "start", fake_start)
    cli_main(["--model-path", str(model_path), "--keyword", "McDonalds", "--limit", "2"])
    out = capsys.readouterr().out
    assert "keywords=McDonalds" in out
    assert "McDonalds fries" in out
    assert "Terrible experience at mcdonalds" in out
    assert "grocery store" not in out
    assert "Stopped after 2 post(s) (scanned 3 posts)." in out
