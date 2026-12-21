"""Synthetic two-rank audit, independent of torch, torch_npu and server access."""

import hashlib
import json
import math
import struct
import unittest

from ascend.checks import compare, validate


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def audit(scale=1.0):
    rows = []
    for rank in range(2):
        state = [(f32(0.02 * scale), 0.0, 0.0), (0.0, 0.0, 0.0)]
        for step in range(1, 7):
            norm = 0.5 if step % 2 else 2.0
            samples = []
            for i, (p, m0, v0) in enumerate(state):
                grad = f32(0.001 * (rank + 1) * (-1) ** step) if i else 0.0
                g = f32(grad / max(1.0, norm + 1e-6))
                m = f32(m0 + 0.1 * (g - m0))
                v = f32(f32(0.95 * v0) + 0.05 * g * g)
                denom = f32(math.sqrt(v) / math.sqrt(1 - 0.95**step) + 1e-8)
                after = f32(f32(p * f32(0.99997)) - (0.0003 / (1 - 0.9**step)) * m / denom)
                state[i] = after, m, v
                samples.append(dict(name=f"shard.{i}", before=p, after=after, grad=grad,
                                    m0=m0, v0=v0, m=m, v=v, opt_step=step))
            digest = hashlib.sha256(bytes([rank, step % 2])).hexdigest()
            rows.append(dict(rank=rank, step=step, batch_hash=digest, tokens=128,
                             loss=5.0 / step, grad_norm=norm, samples=samples))
    return rows


class ChecksTest(unittest.TestCase):
    def test_shuffled_repeated_epoch(self):
        rows = audit()
        rows.reverse()
        for row in rows:
            row["samples"].reverse()
        result = validate(rows, steps=6, tokens=128)
        self.assertEqual(result["transitions"], 24)
        self.assertGreater(result["max_abs"]["after"], 0)
        self.assertEqual(max(compare(audit(), rows)["max_abs"].values()), 0)
        rows[0]["loss"] += 1e-8
        self.assertGreater(compare(audit(), rows)["max_abs"]["loss"], 0)
        json.dumps(result, allow_nan=False)

    def test_reject_bad_rows(self):
        for reason, change in (
            ("count", lambda r: r.pop()),
            ("duplicate", lambda r: r[1].update(step=1)),
            ("identical batches", lambda r: r[0].update(batch_hash=r[6]["batch_hash"])),
            ("batch_hash", lambda r: r[0].update(batch_hash="x")),
            ("token", lambda r: r[0].update(tokens=127)),
            ("loss", lambda r: r[0].update(loss=float("nan"))),
            ("grad_norm", lambda r: r[0].update(grad_norm=1.1)),
            ("sample name", lambda r: r[0]["samples"].append(r[0]["samples"][0])),
            ("coordinates changed", lambda r: r[4]["samples"].pop()),
        ):
            with self.subTest(reason=reason):
                rows = audit()
                change(rows)
                with self.assertRaisesRegex(ValueError, reason):
                    validate(rows, steps=6, tokens=128)

    def test_requires_both_gradient_and_update_each_step(self):
        for gradient in (0.0, 1e-20):
            rows = audit()
            for row in rows:
                if row["step"] == 1:
                    # Weight decay moves the first coordinate even if every gradient is zero.
                    if gradient == 0.0:
                        row["samples"].pop()
                    else:
                        # An extremely small gradient can round away within the replay tolerance.
                        row["samples"].pop(0)
                        row["samples"][0].update(grad=gradient, m=0.1 * gradient, v=0.0, after=0.0)
            with self.assertRaisesRegex(ValueError, "step=1: no sampled gradient or update"):
                validate(rows, steps=6, tokens=128)

    def test_reject_corrupt_sample(self):
        for index, key, new, reason in (
            (0, "m0", 1e-11, "initial moments"),
            (1, "before", 0, "continuity"),
            (1, "m0", 0, "continuity"),
            (1, "v0", 0, "continuity"),
            (1, "opt_step", 1, "opt_step"),
            (1, "grad", float("inf"), "invalid grad"),
            (1, "grad", 10.0, "gradient exceeds global norm"),
            (1, "grad", 0.001 / 2, "AdamW m"),
            (1, "m", 0, "AdamW m"),
            (1, "v", 0, "AdamW v"),
            (1, "after", 0, "AdamW after"),
        ):
            with self.subTest(key=key):
                rows = audit()
                rows[index]["samples"][1][key] = new
                with self.assertRaisesRegex(ValueError, reason):
                    validate(rows, steps=6, tokens=128)

    def test_compare_rejects_individually_valid_drift(self):
        rows = audit()
        rows[0]["batch_hash"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "batch_hash differs"):
            compare(audit(), rows)
        rows = audit()
        rows[0]["loss"] = rows[6]["loss"] = 4.9
        with self.assertRaisesRegex(ValueError, "loss differs"):
            compare(audit(), rows)
        with self.assertRaisesRegex(ValueError, "before differs"):
            compare(audit(), audit(scale=1.001))


if __name__ == "__main__":
    unittest.main()
