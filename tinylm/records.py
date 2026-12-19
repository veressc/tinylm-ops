"""Generate synthetic incident reports. No production records are used."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

OWNERS = {
    "checkout": "commerce",
    "cart": "commerce",
    "auth": "identity",
    "profiles": "identity",
    "ads": "growth",
    "tracking": "growth",
    "ingest": "data",
    "warehouse": "data",
    "streaming": "media",
    "encoding": "media",
    "mail": "messaging",
    "sms": "messaging",
    "search": "discovery",
    "ranking": "discovery",
    "billing": "finance",
    "refunds": "finance",
}
CHECKS = {
    "timeout": "traces",
    "crash": "logs",
    "saturation": "capacity",
    "backlog": "queues",
    "jitter": "network",
    "duplicates": "events",
    "lag": "replication",
    "misses": "cache",
}
CHANNELS = {"dev": "developer", "staging": "qa", "prod": "oncall"}
PAD, EOS = "<pad>", "<eos>"
CONTEXT = 8


def prompt(service: str, env: str, signal: str) -> str:
    return f"service {service} env {env} signal {signal}"


@dataclass(frozen=True)
class Report:
    prefix: str
    answer: str


def split_reports() -> dict[str, list[Report]]:
    """Reserve two different signals per service across ALL environments.

    Rotating the held-out signals balances services and signals in each split.
    The split is independent of the model seed and stable across runs.
    """
    splits = {"train": [], "validation": [], "test": []}
    for i, (service, team) in enumerate(OWNERS.items()):
        for j, (signal, target) in enumerate(CHECKS.items()):
            bucket = (j - i) % len(CHECKS)
            part = {0: "test", 1: "validation"}.get(bucket, "train")
            for env, channel in CHANNELS.items():
                splits[part].append(
                    Report(
                        prompt(service, env, signal),
                        f"owner {team} inspect {target} notify {channel}",
                    )
                )
    return splits


def fingerprint(splits: dict[str, list[Report]]) -> str:
    rows = (
        f"{part}\t{item.prefix}\t{item.answer}\n"
        for part, reports in splits.items()
        for item in reports
    )
    return sha256("".join(rows).encode()).hexdigest()


class Tokenizer:
    """Whitespace tokenization. The small, closed vocabulary rejects unknowns."""

    def __init__(self, words):
        self.words = tuple(words)
        self.ids = {word: i for i, word in enumerate(self.words)}

    @classmethod
    def fit(cls, train: list[Report]):
        words = {w for r in train for w in (r.prefix + " " + r.answer).split()}
        return cls([PAD, EOS, *sorted(words)])

    def encode(self, text: str) -> list[int]:
        try:
            return [self.ids[word] for word in text.split()]
        except KeyError as exc:
            raise ValueError(f"Unknown token: {exc.args[0]}") from exc

    def window(self, prefix: str) -> list[int]:
        return ([self.ids[PAD]] * CONTEXT + self.encode(prefix))[-CONTEXT:]

    def examples(self, reports: list[Report]) -> tuple[np.ndarray, np.ndarray]:
        """One training example per answer token, including the stop token."""
        inputs, targets = [], []
        for report in reports:
            context = self.window(report.prefix)
            for token in self.encode(report.answer) + [self.ids[EOS]]:
                inputs.append(context)
                targets.append(token)
                context = context[1:] + [token]  # Teacher forcing.
        return np.array(inputs), np.array(targets)
