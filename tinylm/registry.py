"""Single-writer, local checkpoint registry with an atomic release manifest."""

import io
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .model import TinyLM
from .records import EOS, Tokenizer, fingerprint, prompt, split_reports
from .training import ablate, compare, gate, generate, train


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _json(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _version(data):
    return sha256(data).hexdigest()[:20]


def _complete(model, tokenizer, prefix):
    ids = generate(model, tokenizer, [prefix])[0]
    if ids[-1] != tokenizer.ids[EOS]:
        raise ValueError("No stop token before generation limit.")
    return " ".join(tokenizer.words[i] for i in ids[:-1])


class Registry:
    def __init__(self, path=Path("artifacts")):
        self.runs = Path(path) / "runs"
        self.manifest = Path(path) / "metrics.json"

    def current(self):
        if not self.manifest.exists():
            return {"active": None, "previous": None}
        return json.loads(self.manifest.read_text(encoding="utf-8"))

    def register(self, seed=7, epochs=16):
        model, tokenizer, metadata, history = train(seed, epochs)
        validation = compare(model, tokenizer, split_reports(), "validation")
        raw = io.BytesIO()
        np.savez(
            raw,
            **model.params,
            words=tokenizer.words,
            metadata=json.dumps(metadata, allow_nan=False),
        )
        data = raw.getvalue()
        version = _version(data)
        summary = {"version": version, "training": metadata, "validation": validation}
        _write(self.runs / f"{version}.npz", data)
        _write(self.runs / f"{version}.json", _json({**summary, "history": history}))
        return summary

    def load(self, version):
        if not version:
            raise ValueError("No active release. Run 'python -m tinylm demo' first.")
        if not re.fullmatch(r"[a-f0-9]{20}", version):
            raise ValueError("Invalid version id.")
        data = (self.runs / f"{version}.npz").read_bytes()
        if _version(data) != version:
            raise ValueError("Checkpoint checksum mismatch.")
        with np.load(io.BytesIO(data), allow_pickle=False) as checkpoint:
            tokenizer = Tokenizer(checkpoint["words"].tolist())
            metadata = json.loads(checkpoint["metadata"].item())
            model = TinyLM(len(tokenizer.words))
            for name, template in model.params.items():
                value = checkpoint[name]
                if value.shape != template.shape or not np.isfinite(value).all():
                    raise ValueError(f"Bad parameter: {name}")
                model.params[name] = value
        return model, tokenizer, metadata

    def _checked(self, version, splits):
        model, tokenizer, metadata = self.load(version)
        if (
            metadata["data_sha256"] != fingerprint(splits)
            or tokenizer.words != Tokenizer.fit(splits["train"]).words
        ):
            raise ValueError("Dataset or vocabulary changed. Train a new version.")
        return model, tokenizer, metadata

    def promote(self, version, *, rollback=False):
        current = self.current()
        splits = split_reports()
        model, tokenizer, metadata = self._checked(version, splits)
        # Recompute the gate from the checkpoint, never from an editable log.
        validation = compare(model, tokenizer, splits, "validation")
        incumbent = None
        if current["active"] and not rollback:
            incumbent = current["validation"]["tinylm"]
        reasons = gate(validation, incumbent)
        if reasons:
            raise ValueError("Release blocked: " + ". ".join(reasons))
        previous = current["previous"] if current["active"] == version else current["active"]
        # Only after the validation decision do we compute the held-out report.
        example = prompt("checkout", "prod", "timeout")
        release = {
            "active": version,
            "previous": previous,
            "training": metadata,
            "validation": validation,
            "test": compare(model, tokenizer, splits, "test"),
            "example": {"prompt": example, "completion": _complete(model, tokenizer, example)},
        }
        _write(self.manifest, _json(release))
        return release

    def rollback(self):
        version = self.current()["previous"]
        if not version:
            raise ValueError("No previous release available.")
        return self.promote(version, rollback=True)

    def evaluate(self):
        splits = split_reports()
        model, tokenizer, _ = self._checked(self.current()["active"], splits)
        return compare(model, tokenizer, splits, "test")

    def ablate(self):
        splits = split_reports()
        model, tokenizer, _ = self._checked(self.current()["active"], splits)
        return ablate(model, tokenizer, splits["validation"])

    def complete(self, prefix):
        model, tokenizer, _ = self.load(self.current()["active"])
        return _complete(model, tokenizer, prefix)
