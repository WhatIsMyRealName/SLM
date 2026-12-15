from contextlib import redirect_stdout
import io
import json
import subprocess
import sys

from slm.report import Point, read_run, reduce_points
from tests.support import LocalFiles
from tests.test_training_pipeline import fixture, train


class ReportTests(LocalFiles):
    def test_extrema(self):
        points = [Point(i, 2*i, i/10, -100 if i == 16 else 3000 if i == 17 else i) for i in range(2000)]
        result = reduce_points(points)
        self.assertLessEqual(len(result), 500)
        self.assertEqual(result, sorted(result))
        for index in (0, 16, 17, -1):
            self.assertIn(points[index], result)

    def test_offline_comparison(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        inputs = fixture(self.root, "pretrain")
        a, b, c = self.root / "A", self.root / "<B>", self.root / "SFT"
        train(*inputs, a)
        train(*inputs, b, max_steps=2)
        train(*fixture(self.root, "sft"), c, initialize=a / "best.pt")
        self.assertEqual(read_run(c)["last"]["dialogues"], 10)
        self.assertEqual(len(read_run(c)["series"]["epoch_loss"]), 2)
        self.assertEqual(read_run(a)["series"]["tokens_per_second"][-1].tokens, 128)
        with (b / "metrics.jsonl").open("ab") as log:
            log.write(b'{"ste')
        meta = b / "metadata.json"
        values = json.loads(meta.read_text())
        values["files"]["validation.bin"] = "autre"
        values["config"]["model"]["rope_theta"] = 10000
        meta.write_text(json.dumps(values))
        output = self.root / "report.html"
        subprocess.run([sys.executable, "-m", "slm", "report", a, b, c, "--output", output],
                       check=True, timeout=30)
        html = output.read_text()
        self.assertIn('<tr class="diff"><th>model.rope_theta</th><td>—</td><td>10000</td>', html)
        for term in ("<svg", "SFT", "Préentraînement", "50.4%", "Validations différentes", "&lt;B&gt;",
                     "default-src 'none'", "Temps cumulé", "Dialogues traités"):
            self.assertIn(term, html)
        for term in ("<B>", "https://", "http://", "fetch(", " src="):
            self.assertNotIn(term, html)
