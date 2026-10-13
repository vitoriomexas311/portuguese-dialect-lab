import unittest
from unittest.mock import Mock, patch

from ptdialect.downstream import _model_identity


class OfflineIdentityTests(unittest.TestCase):
    def test_immutable_commit_needs_no_hub_resolution(self):
        commit = 'e9ca9975e3972afd80732f08ce01d3a1339f47f8'
        with patch('huggingface_hub.HfApi', side_effect=AssertionError('network resolver forbidden')):
            self.assertEqual(_model_identity('Helsinki-NLP/opus-mt-ROMANCE-en', commit),
                             {'model_id': 'Helsinki-NLP/opus-mt-ROMANCE-en', 'revision': commit})

    def test_mutable_revision_still_requires_resolution(self):
        api = Mock()
        api.model_info.return_value.sha = 'a' * 40
        with patch('huggingface_hub.HfApi', return_value=api):
            self.assertEqual(_model_identity('example/model', 'main')['revision'], 'a' * 40)
        api.model_info.assert_called_once_with('example/model', revision='main', timeout=30)


if __name__ == '__main__':
    unittest.main()
