"""Observed-history boundaries, raw-window identity, padding and RNG ownership."""
import unittest

import torch

from rolling import append_history, initial_history, sample_windows


def indexed_motions(batch_size, frames):
    rows = torch.arange(batch_size, dtype=torch.float32)[:, None, None] * 10000
    times = torch.arange(frames, dtype=torch.float32)[None, :, None]
    return (rows + times).expand(batch_size, frames, 358).clone()


class RollingWindowTests(unittest.TestCase):
    def test_fixed_anchors_preserve_absolute_time_and_motion_identity(self):
        raw = indexed_motions(3, 120)
        lengths = torch.tensor([120, 67, 4])
        windows = sample_windows(raw, lengths, anchors=torch.tensor([50, 65, 1]))
        self.assertEqual(windows['history'].shape, (3, 30, 358))
        self.assertEqual(windows['raw_future'].shape, (3, 60, 358))
        torch.testing.assert_close(windows['history'][0], raw[0, 21:51])
        torch.testing.assert_close(windows['raw_future'][0], raw[0, 51:111])
        self.assertEqual(windows['global_future_positions'][0].tolist(), list(range(51, 111)))
        self.assertEqual(windows['frame_lengths'].tolist(), [60, 1, 2])
        self.assertEqual(windows['history_valid_lengths'].tolist(), [30, 30, 2])
        for row, anchor in enumerate((50, 65, 1)):
            torch.testing.assert_close(windows['history'][row, -1], raw[row, anchor])
            torch.testing.assert_close(windows['raw_future'][row, 0], raw[row, anchor + 1])
        torch.testing.assert_close(windows['history'][2, :-1], raw[2, :1].expand(29, 358))

    def test_future_changes_cannot_leak_into_observed_history(self):
        raw = indexed_motions(2, 95)
        before = raw.clone()
        lengths, anchors = torch.tensor([95, 70]), torch.tensor([34, 0])
        first = sample_windows(raw, lengths, anchors=anchors)
        for row, anchor in enumerate(anchors.tolist()):
            raw[row, anchor + 1:] += 5000
        changed = sample_windows(raw, lengths, anchors=anchors)
        torch.testing.assert_close(first['history'], changed['history'], rtol=0, atol=0)
        self.assertFalse(torch.equal(first['raw_future'], changed['raw_future']))
        torch.testing.assert_close(first['history'][1], before[1, :1].expand(30, 358))
        self.assertEqual(first['history_valid_lengths'][1], 1)

    def test_tail_padding_never_reads_padded_source_or_becomes_a_target(self):
        raw = indexed_motions(2, 75)
        raw[0, 4:] = float('nan')
        windows = sample_windows(raw, torch.tensor([4, 75]), anchors=[2, 73])
        self.assertEqual(windows['frame_lengths'].tolist(), [1, 1])
        self.assertTrue(bool(torch.isfinite(windows['raw_future']).all()))
        self.assertTrue(bool((windows['raw_future'][:, 1:] == 0).all()))
        self.assertEqual(windows['future_mask'].dtype, torch.bool)
        self.assertTrue(bool(windows['future_mask'][:, 0].all()))
        self.assertFalse(bool(windows['future_mask'][:, 1:].any()))
        self.assertEqual(windows['global_future_positions'][:, 0].tolist(), [3, 74])
        self.assertTrue(bool((windows['global_future_positions'][:, 1:] == 0).all()))

    def test_short_motions_remain_in_every_sampled_batch(self):
        raw = indexed_motions(3, 36)
        before = raw.clone()
        lengths = torch.tensor([2, 3, 36])
        for _ in range(12):
            windows = sample_windows(raw, lengths)
            self.assertEqual(len(windows['history']), 3)
            self.assertTrue(bool((windows['frame_lengths'] >= 1).all()))
            self.assertTrue(bool((windows['anchor'] < lengths - 1).all()))
            self.assertEqual(int(windows['anchor'][0]), 0)
            self.assertEqual(int(windows['frame_lengths'][0]), 1)
            for row, anchor in enumerate(windows['anchor'].tolist()):
                self.assertEqual(float(windows['history'][row, -1, 0]), row * 10000 + anchor)
        torch.testing.assert_close(raw, before, rtol=0, atol=0)

    def test_explicit_anchors_use_no_rng_and_caller_controls_random_sampling(self):
        raw, lengths = indexed_motions(8, 120), torch.full((8,), 120, dtype=torch.long)
        before = torch.get_rng_state().clone()
        sample_windows(raw, lengths, anchors=torch.zeros(8, dtype=torch.long))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            first = sample_windows(raw, lengths)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            second = sample_windows(raw, lengths)
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)

    def test_invalid_lengths_and_anchors_are_rejected(self):
        raw = indexed_motions(2, 8)
        for lengths in (torch.tensor([1, 8]), torch.tensor([9, 8]), torch.tensor([8., 8.])):
            with self.assertRaises(ValueError):
                sample_windows(raw, lengths)
        for anchors in ([-1, 2], [7, 2], [1], [1., 2.]):
            with self.assertRaises(ValueError):
                sample_windows(raw, torch.tensor([8, 8]), anchors=anchors)
        with self.assertRaises(ValueError):
            sample_windows(raw, torch.tensor([8, 8]), history_length=0)


class ActualHistoryTests(unittest.TestCase):
    def test_buffer_tracks_actual_observations_and_keeps_capacity(self):
        history = initial_history(torch.zeros(2, 358))
        self.assertEqual(history.shape, (2, 30, 358))
        initial = history.clone()
        for time in range(1, 36):
            current = torch.full((2, 358), float(time))
            history = append_history(history, current)
            current.fill_(-999)
        self.assertEqual(history[0, :, 0].tolist(), list(range(6, 36)))
        self.assertTrue(bool((initial == 0).all()))

    def test_buffer_rejects_wrong_shapes_and_mixed_dtypes(self):
        history = initial_history(torch.zeros(2, 358))
        for current in (torch.zeros(1, 358), torch.zeros(2, 359), torch.zeros(2, 358).double()):
            with self.assertRaises(ValueError):
                append_history(history, current)
        with self.assertRaises(ValueError):
            initial_history(torch.zeros(2, 358), history_length=0)


if __name__ == '__main__':
    unittest.main()
