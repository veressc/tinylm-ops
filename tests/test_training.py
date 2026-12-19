import unittest

import numpy as np
from tinylm.model import TinyLM, log_softmax
from tinylm.records import CONTEXT, EOS, PAD, Tokenizer, split_reports
from tinylm.training import gate, train


class DatasetTests(unittest.TestCase):
    def test_splits_hold_out_whole_service_signal_pairs(self):
        splits = split_reports()
        self.assertEqual([len(x) for x in splits.values()], [288, 48, 48])
        seen = set()
        for rows in splits.values():
            groups = {(r.prefix.split()[1], r.prefix.split()[-1]) for r in rows}
            self.assertTrue(groups.isdisjoint(seen))
            seen.update(groups)
        self.assertEqual(len(seen), 16 * 8)

    def test_first_target_is_unseen_and_last_target_is_eos(self):
        rows = split_reports()["train"]
        tok = Tokenizer.fit(rows)
        report = rows[0]
        x, y = tok.examples([report])
        self.assertEqual(x.shape, (7, CONTEXT))
        self.assertEqual(x[0].tolist(), [tok.ids[PAD]] * 2 + tok.encode(report.prefix))
        self.assertEqual(y.tolist(), tok.encode(report.answer) + [tok.ids[EOS]])
        np.testing.assert_array_equal(x[1:, -1], y[:-1])
        with self.assertRaisesRegex(ValueError, "Unknown token"):
            tok.encode("unlisted")


class MathTests(unittest.TestCase):
    def test_stable_log_softmax(self):
        values = log_softmax(np.array([[1000.0, 1000.0, -1000.0]]))
        self.assertTrue(np.isfinite(values).all())
        self.assertAlmostEqual(np.exp(values).sum(), 1)

    def test_every_gradient_against_centered_finite_differences(self):
        # Repeated ids test gradient accumulation in the embedding matrix.
        model = TinyLM(4, embedding=2, hidden=3)
        x = np.arange(2 * CONTEXT).reshape(2, CONTEXT) % 4
        x[1] = x[1, ::-1]
        y = np.array([3, 1])
        _, grads = model.loss_and_grads(x, y)

        def loss():
            return -model.predict(x)[np.arange(len(x)), y].mean()

        eps = 1e-5
        for name, param in model.params.items():
            numerical = np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                initial = param[idx]
                param[idx] = initial + eps
                plus = loss()
                param[idx] = initial - eps
                minus = loss()
                param[idx] = initial
                numerical[idx] = (plus - minus) / (2 * eps)
            np.testing.assert_allclose(grads[name], numerical, rtol=1e-5, atol=1e-8, err_msg=name)

    def test_seed_reproduces_weights(self):
        a = train(seed=9, epochs=2)[0]
        b = train(seed=9, epochs=2)[0]
        for key in a.params:
            np.testing.assert_allclose(a.params[key], b.params[key], atol=1e-12)

    def test_gate_checks_absolute_relative_and_regression_thresholds(self):
        scores = {"tinylm": {"exact_match": 0.90, "perplexity": 1.6}, "bigram": {"perplexity": 2.0}}
        self.assertEqual(gate(scores), [])
        self.assertIn("regressed", gate(scores, {"exact_match": 0.95})[0])
        scores["tinylm"].update(exact_match=0.89, perplexity=1.61)
        self.assertEqual(len(gate(scores)), 2)
        scores["tinylm"].update(exact_match=1.0, perplexity=np.nan)
        self.assertIn("Non-finite", gate(scores)[0])
