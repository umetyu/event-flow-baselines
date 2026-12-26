import csv
import tempfile
import unittest
from pathlib import Path

from tools.matched_kuma import compare


class MatchedTest(unittest.TestCase):
    def test_validation_requires_five_shared_epochs(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base/'metrics').mkdir()
            (base/'scores.csv').write_text('run\ns14_03_ref\ns16_01_lag\n')
            for name, scale in [('s14_03_ref', 2), ('s16_01_lag', 1)]:
                with (base/'metrics'/(name+'.csv')).open('w') as stream:
                    stream.write('epoch,aee_od2_dt1,aee_mvsec_dt1\n')
                    for index in range(7):
                        if scale == 1 and index == 1:
                            continue
                        stream.write(f'{index},{scale*(index+1)},\n')
            compare(base)
            with (base/'matched.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            avg, = [r for r in rows if r['split'] == 'od2_dt1_mean5']
            self.assertEqual(avg['epoch'], '7')
            self.assertEqual(float(avg['aee_px']), 5.)
            self.assertEqual(float(avg['reference_px']), 10.)
            self.assertEqual(float(avg['reduction_pct']), 50.)
            self.assertFalse(any(r['split'] == 'mvsec_dt1' for r in rows))
