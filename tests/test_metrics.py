from contextlib import redirect_stdout
import io
import json
import math
from unittest.mock import patch

from slm.metrics import Timing, recover_log, validation_metrics
from tests.support import LocalFiles
from tests.test_training_pipeline import fixture, latest, load, records, train


class MetricsTests(LocalFiles):
    def test_timing_and_memory(self):
        with patch("slm.metrics.time.monotonic", side_effect=range(100, 126)):
            timer = Timing(3, [])
            for i in range(1, 26):
                row = timer.record(i * 8, 8, 240, 0.5)
                self.assertEqual("eta_seconds" in row, i >= 5)
            self.assertEqual(len(timer.recent), 20)
            self.assertEqual(row["eta_seconds"], 5)
            self.assertEqual(row["elapsed_seconds"], 28)
            self.assertEqual(row["compute_tokens_per_second"], 16)
            self.assertEqual(row["tokens_per_second"], 200 / 28)
        validation = validation_metrics(math.log(10), "cpu")
        self.assertAlmostEqual(validation["validation_perplexity"], 10)
        self.assertGreater(validation["peak_cpu_memory_bytes"], 0)
        self.assertNotIn("peak_device_memory_bytes", validation)

    def test_recover_tail(self):
        path = self.root / "metrics.jsonl"
        head = b'{"step":1}\n'
        tail = b'{"step":2}\n{"step":'
        path.write_bytes(head + tail)
        recover_log(path, 1)
        self.assertEqual(path.read_bytes(), head)
        self.assertEqual(next(self.root.glob("metrics-abandoned-*")).read_bytes(), tail)
        with path.open("ab") as log:
            log.write(b'{"step":')
        recover_log(path, 1)
        self.assertEqual(path.read_bytes(), head)

    def test_rewind(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        cfg, data = fixture(self.root, "pretrain")
        cfg.write_text(cfg.read_text().replace("steps = 100", "steps = 1"))
        out = self.root / "run"
        train(cfg, data, out)
        previous = out / "step-000000003.pt"
        train(cfg, data, out, resume=previous)
        rows = records(out)
        self.assertEqual([r["step"] for r in rows], [1, 2, 3, 4])
        self.assertGreater(rows[-1]["elapsed_seconds"], rows[-2]["elapsed_seconds"])
        self.assertEqual(load(latest(out))["elapsed_seconds"], rows[-1]["elapsed_seconds"])
        self.assertEqual(json.loads(next(out.glob("metrics-abandoned-*")).read_text())["step"], 4)
        self.assertEqual(load(out / "best.pt")["step"], 4)
        self.assertEqual(cfg.read_bytes(), (out / "config.toml").read_bytes())
        self.assertEqual(len(list(out.glob("step-*.pt"))), 2)
