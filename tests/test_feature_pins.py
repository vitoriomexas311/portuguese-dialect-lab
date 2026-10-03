"""Frozen deployment identities must not resolve current remote weights."""
import unittest
from unittest.mock import patch
from ptdialect import features


class FeaturePinControls(unittest.TestCase):
    def test_explicit_model_pin_avoids_remote_resolution(self):
        with patch.dict(features.MODEL_REVISIONS, {features.MODELS['whisper']: 'a' * 40}, clear=True), \
             patch('huggingface_hub.HfApi.model_info', side_effect=AssertionError('remote lookup forbidden')):
            identity = features._identity('whisper')
        self.assertEqual(identity['revision'], 'a' * 40)

    def test_invalid_pin_is_rejected(self):
        with patch.dict(features.MODEL_REVISIONS, {features.MODELS['xlsr']: 'main'}, clear=True):
            with self.assertRaises(ValueError):
                features._identity('xlsr_mean')


if __name__ == '__main__':
    unittest.main()
