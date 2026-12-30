import unittest

from tools.min_loss_aee import SEQS, selected, summary


class MinimumLossTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(epoch=i, loss=2, val_loss_od2=0, aee_od2_dt1='0.1') for i in range(200)]
        self.rows[192].update(loss=1, val_loss_od2=3, aee_od2_dt1='2.4')
        self.rows[199].update(aee_mvsec_dt1='0.9')
        self.score = dict.fromkeys(SEQS, '0.9')
        self.score.update(eval_checkpoint='epoch_0199', eval_mean='0.9', epoch200_mvsec_dt1='0.9')
        self.extra = dict(zip(SEQS, (1, 2, 3, 4)), run='test', epoch=193, loss=1, job_id='55', mean=2.5)

    def test_first_minimum_independent_of_validation_and_test(self):
        self.rows[-1]['loss'] = 1
        out = summary('test', self.rows, self.score)
        self.assertEqual((out['min_epoch'], out['od2_dt1']), (193, '2.4'))
        self.assertEqual(out['mvsec_dt1'], '')
        self.assertEqual(out['epoch200_mvsec_dt1'], '0.9')

    def test_matched_test_scores(self):
        out = summary('test', self.rows, self.score, self.extra)
        self.assertEqual((out['min_epoch'], out['mvsec_dt1']), (193, 2.5))
        self.assertEqual(out['job_id'], '55')

    def test_reject_mismatched_record(self):
        for key, value in [('epoch', 192), ('run', 'other'), ('loss', 2), ('mean', 0),
                           ('outdoor_day1', 'nan')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                summary('test', self.rows, self.score, dict(self.extra, **{key: value}))

    def test_reuse_only_matching_weights(self):
        legacy = dict(self.score, eval_checkpoint='min_train_loss')
        self.assertEqual(summary('test', self.rows, legacy)['mvsec_dt1'], 0.9)
        self.rows[-1]['loss'] = 0.5
        self.assertEqual(summary('test', self.rows, self.score)['source'], 'minimum_at_epoch_200')

    def test_unfinished_and_invalid_logs(self):
        self.assertIsNone(selected(self.rows[:-1]))
        with self.assertRaises(ValueError):
            selected(self.rows[1:])
        self.rows[0]['loss'] = float('nan')
        with self.assertRaises(ValueError):
            selected(self.rows)
