"""Fit on train, choose checkpoints on validation, score test after release."""

import numpy as np

from .model import Adam, Bigram, TinyLM
from .records import EOS, PAD, Report, Tokenizer, fingerprint, split_reports


def generate(model, tokenizer, prefixes, limit=12):
    """Greedy autoregressive decoding. Return ids including EOS, if produced."""
    x = np.array([tokenizer.window(text) for text in prefixes])
    stop = tokenizer.ids[EOS]
    outputs = [[] for _ in prefixes]
    for _ in range(limit):
        chosen = model.predict(x).argmax(axis=1)
        for answer, token in zip(outputs, chosen):
            if not answer or answer[-1] != stop:
                answer.append(int(token))
        if all(answer[-1] == stop for answer in outputs):
            break
        x = np.column_stack((x[:, 1:], chosen))
    return outputs


def score(model, tokenizer, reports):
    x, y = tokenizer.examples(reports)
    logp = model.predict(x)
    loss = float(-logp[np.arange(len(y)), y].mean())
    # Measure complete answers using model predictions, never gold prefixes.
    generated = generate(model, tokenizer, [r.prefix for r in reports])
    matches = [
        answer == tokenizer.encode(r.answer) + [tokenizer.ids[EOS]]
        for answer, r in zip(generated, reports)
    ]
    return {
        "loss": loss,
        "perplexity": float(np.exp(loss)),
        "token_accuracy": float(np.mean(logp.argmax(axis=1) == y)),
        "exact_match": float(np.mean(matches)),
    }


def compare(model, tokenizer, splits, part):
    baseline = Bigram(len(tokenizer.words), *tokenizer.examples(splits["train"]))
    return {
        name: score(system, tokenizer, splits[part])
        for name, system in [("bigram", baseline), ("tinylm", model)]
    }


def ablate(model, tokenizer, reports):
    """Hide one input value at inference time without moving other positions."""
    results = {"intact": score(model, tokenizer, reports)}
    for field in ("service", "env", "signal"):
        masked = []
        for report in reports:
            tokens = report.prefix.split()
            tokens[tokens.index(field) + 1] = PAD
            masked.append(Report(" ".join(tokens), report.answer))
        results[f"without_{field}"] = score(model, tokenizer, masked)
    return results


def train(seed=7, epochs=16):
    if seed < 0 or epochs < 1:
        raise ValueError("Seed must be non-negative and epochs must be positive.")
    splits = split_reports()
    tokenizer = Tokenizer.fit(splits["train"])
    x, y = tokenizer.examples(splits["train"])
    model = TinyLM(len(tokenizer.words), seed)
    optimizer = Adam(model.params)
    rng = np.random.default_rng(seed)
    batch_size = 64
    best_loss, best_epoch, best = np.inf, 0, {}
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        total_loss = 0.0
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            loss, grads = model.loss_and_grads(x[batch], y[batch])
            optimizer.step(model.params, grads)
            total_loss += loss * len(batch)
        validation = score(model, tokenizer, splits["validation"])
        if not np.isfinite(validation["loss"]):
            raise ValueError("Divergent training run.")
        history.append(
            {"epoch": epoch, "train_loss": float(total_loss / len(x)), "validation": validation}
        )
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            best = {k: v.copy() for k, v in model.params.items()}
    model.params = best
    metadata = {
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "learning_rate": optimizer.lr,
        "parameters": sum(v.size for v in best.values()),
        "numpy": np.__version__,
        "data_sha256": fingerprint(splits),
        "reports": {part: len(rows) for part, rows in splits.items()},
        "training_tokens": len(y),
    }
    return model, tokenizer, metadata, history


def gate(validation, current=None):
    """Return all reasons why this candidate should stay offline."""
    model, baseline = validation["tinylm"], validation["bigram"]
    reasons = []
    if not all(np.isfinite(v) for v in (*model.values(), *baseline.values())):
        reasons.append("Non-finite score")
    if model["exact_match"] < 0.90:
        reasons.append("Exact match below 90%")
    if model["perplexity"] > 0.8 * baseline["perplexity"]:
        reasons.append("Less than 20% perplexity improvement over bigram")
    if current and model["exact_match"] < current["exact_match"]:
        reasons.append("Exact match regressed against the current release")
    return reasons
