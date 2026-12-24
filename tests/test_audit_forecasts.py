import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from scripts.audit_forecasts import ROOT, audit, load_series, model_scores, require_close, validate_grid


class ForecastAuditTests(unittest.TestCase):
    def test_repository_artifacts_match_published_metrics(self):
        output = audit(ROOT)
        self.assertIn('coverage=84.9%', '\n'.join(output))
        self.assertTrue(output[-1].startswith('PASS:'))

    def test_hourly_average_occurs_before_error_scoring(self):
        start = datetime(2025, 7, 1)
        times = [start + i * timedelta(minutes=15) for i in range(4)]
        actual = {t: (2.0,) for t in times}
        predicted = {t: (v,) for t, v in zip(times, [3, 1, 3, 1])}
        self.assertEqual(model_scores(actual, predicted), {'15min': (1.0, 1.0), 'hourly': (0.0, 0.0)})
        with self.assertRaisesRegex(ValueError, 'timestamp grids differ'):
            model_scores(actual, {times[0]: (2.0,)})

    def test_missing_timestamp_is_rejected(self):
        start = datetime(2025, 7, 1)
        with self.assertRaisesRegex(ValueError, '1 missing'):
            validate_grid({start: (4.0,)}, start, start + timedelta(minutes=15))

    def test_duplicate_and_nonfinite_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.csv'
            for contents, pattern in [
                ('timestamp,value\n2025-07-01,1\n2025-07-01,2\n', 'duplicate timestamp'),
                ('timestamp,value\n2025-07-01,nan\n', 'non-finite data'),
            ]:
                with self.subTest(pattern=pattern):
                    path.write_text(contents, encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, pattern):
                        load_series(path, ('value',))

    def test_reported_metrics_must_agree(self):
        require_close(0.50199, 0.502, 0.00051, 'MAE')
        with self.assertRaisesRegex(ValueError, 'recomputed'):
            require_close(0.60, 0.502, 0.00051, 'MAE')


if __name__ == '__main__':
    unittest.main()
