"""Protect complete audio coverage and the presence-only training interface."""
import io
import unittest

import numpy as np
import soundfile as sf

from rare_sound.data.dataset import decode_audio, learning_record, split_indices, view_audio
from rare_sound.data.features import log_mel, train_normalizer


class DataTests(unittest.TestCase):
    def test_views_cover_the_original_audio_without_truncation(self):
        wave = np.arange(1440000, dtype=np.float32)
        coarse = view_audio(wave, 'clap3')
        self.assertEqual([len(x) for x in coarse], [480000] * 3)
        np.testing.assert_array_equal(np.concatenate(coarse), wave)
        fine = view_audio(wave, 'clap15')
        self.assertEqual(len(fine), 15)
        self.assertEqual((fine[0][0], fine[-1][-1]), (wave[0], wave[-1]))
        with self.assertRaises(ValueError):
            view_audio(wave[:-1], 'clap3')

    def test_training_cannot_read_timing_annotations_or_request_test(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key not in {'file', 'archive', 'member', 'task', 'split', 'label'}:
                    raise AssertionError('Timing annotation accessed')
                return super().__getitem__(key)
        row = Guard(file='a', archive='a.zip', member='a.wav', task='glassbreak', split='train', label=1)
        self.assertEqual(set(learning_record(row)), set(row))
        with self.assertRaises(ValueError):
            split_indices([dict(split='test')], ['test'], training=True)

    def test_decode_preserves_duration_downmix_and_the_inclusive_endpoint(self):
        wave = np.full((240001, 2), [.2, .4], dtype=np.float32)
        buffer = io.BytesIO()
        sf.write(buffer, wave, 8000, format='WAV', subtype='FLOAT')
        decoded, audit = decode_audio(buffer.getvalue())
        self.assertEqual(decoded.shape, (1440000,))
        self.assertAlmostEqual(float(decoded[480000:960000].mean()), .3, places=5)
        self.assertEqual(audit['nominal_endpoint_sample_adjustment'], 1)

    def test_logmel_uses_the_complete_recording_and_normalizer_only_selected_rows(self):
        mel = log_mel(np.zeros(30 * 8000, dtype=np.float32), 8000)
        self.assertEqual(mel.shape, (1501, 40))
        x = np.stack([np.full((5, 40), value, dtype=np.float32) for value in [1., 3., 999.]])
        mean, std = train_normalizer(x, [0, 1])
        np.testing.assert_array_equal(mean, np.full(40, 2.))
        np.testing.assert_array_equal(std, np.ones(40))
