"""Renderer controls use literal synthetic references and fake runtime metadata."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import downstream_reporting as report
from ptdialect.asr_study import asr_metrics
from ptdialect.io import digest, write_json, write_jsonl


class DownstreamReportControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        original = Path.cwd(); os.chdir(self.tmp.name); self.addCleanup(os.chdir, original)
        self.rows = [dict(id=f'RAW_CLIP_{i}', speaker_id=f'RAW_ACCOUNT_{i}', label='BR' if i < 2 else 'PT',
            task='transcribe', prediction='private reference', reference_pt='private reference', prompt=None) for i in range(4)]
        self.cohort = dict(benchmark_identity='benchmark', study_identity='study',
                          evaluation_digest=digest([r['id'] for r in self.rows]), clips=4)
        self.plan = dict(schema='asr-conditioning-plan-v1', split='dev', cohort=self.cohort,
                         global_model='small', generic_evidence={}, runtime={})
        for model in report.MODELS:
            prediction = Path('.artifacts') / model / 'predictions.jsonl'
            write_jsonl(prediction, self.rows)
            public = Path('results/asr') / (model + '.json')
            value = dict(self.cohort, status='completed', split='dev', model=model, condition='generic',
                task='transcribe', translator=None, maximum_per_label=50, clip_duration_range_seconds=[3, 10],
                beam_size=5, asr_metrics=asr_metrics(self.rows))
            if model == 'qwen3-asr-0.6b':
                identity = dict(model_revision='a' * 40, runtime_tree_sha256='b' * 64)
                value.update(backend='mlx-qwen3-asr/metal', runtime_identity=identity,
                    progress_counts=dict(requested_clips=4, completed_clips=4),
                    native_runs=[dict(status='completed', identity=identity, worker_guard=dict(exit_code=0))])
                snapshot = dict(identity=identity)
            else:
                model_identity = dict(model=model, sha256='c' * 64)
                runtime = dict(source_revision='d' * 40, binary_sha256='e' * 64)
                value.update(backend='nemo/metal' if model == 'parakeet' else 'whisper.cpp/metal',
                    native=[dict(status='completed', process_exit_code=0, metal_acceleration_claim=True,
                                 model=dict(model_identity, path='PRIVATE_WEIGHT_PATH'), runtime=runtime)])
                snapshot = dict(model=model_identity, runtime=runtime)
            write_json(public, value)
            self.plan['generic_evidence'][model] = dict(path=str(public), sha256=report.sha(public),
                predictions=str(prediction), predictions_sha256=report.sha(prediction))
            self.plan['runtime'][model] = dict(candidate=dict(model=model), snapshot=snapshot)
        write_json('plan.json', self.plan)
        self.reader = patch.object(report, 'read_committed_json', side_effect=lambda path: json.loads(Path(path).read_text()))
        self.reader.start(); self.addCleanup(self.reader.stop)

    def changed_report(self, model, **changes):
        item = self.plan['generic_evidence'][model]
        value = json.loads(Path(item['path']).read_text()); value.update(changes)
        write_json(item['path'], value); item['sha256'] = report.sha(item['path']); write_json('plan.json', self.plan)

    def test_metadata_mode_never_opens_private_predictions_or_reselects(self):
        with patch.object(report, 'read_jsonl', side_effect=AssertionError('private read forbidden')):
            section = report.generic_plan('plan.json')
        self.assertEqual(section['frozen_dev_global'], 'small')
        self.assertEqual(len(section['candidates']), 5)
        self.assertEqual(section['private_prediction_bindings'], [])
        self.assertNotIn('edits', json.dumps(section))

    def test_failed_partial_or_mismatched_cohort_never_becomes_a_score(self):
        for changes in (dict(status='failed'), dict(split='train'), dict(clips=3), dict(evaluation_digest='other'),
                        dict(condition='oracle'), dict(beam_size=1)):
            with self.subTest(changes=changes):
                original = copy.deepcopy(self.plan)
                value = Path(self.plan['generic_evidence']['small']['path']).read_bytes()
                self.changed_report('small', **changes)
                with self.assertRaises(ValueError): report.generic_plan('plan.json')
                self.plan = original; Path(self.plan['generic_evidence']['small']['path']).write_bytes(value)
                write_json('plan.json', self.plan)

    def test_source_hash_and_model_runtime_drift_fail_closed(self):
        item = self.plan['generic_evidence']['small']; Path(item['path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash'): report.generic_plan('plan.json')
        self.plan['generic_evidence'].pop('small'); write_json('plan.json', self.plan)
        with self.assertRaisesRegex(ValueError, 'five'): report.generic_plan('plan.json')

    def test_paired_bootstrap_only_after_private_byte_and_member_binding(self):
        section = report.generic_plan('plan.json', paired=True, resamples=10)
        self.assertEqual(len(section['paired_vs_frozen_global']), 4)
        for value in section['paired_vs_frozen_global'].values():
            metric = value['metrics']['speaker_label_macro_wer']
            self.assertEqual((metric['a_minus_b'], metric['low'], metric['high']), (0, 0, 0))
        path = Path(self.plan['generic_evidence']['medium']['predictions']); path.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'bytes'): report.generic_plan('plan.json', paired=True, resamples=2)

    def test_wer_can_exceed_one_and_no_raw_content_is_exported(self):
        altered = asr_metrics(self.rows); altered['speaker_then_label_macro_normalized_wer'] = 2.5
        for item in altered['per_label'].values(): item['speaker_macro_normalized_wer'] = 2.5
        self.assertEqual(report.aggregate_asr(altered, 4)['wer'], 2.5)
        with patch.object(report, 'revision', return_value='synthetic-source'):
            result = report.generate(['plan.json'], 'public-render', paired=True, resamples=2)
        public = '\n'.join(path.read_text() for path in Path('public-render').rglob('*') if path.suffix in {'.json', '.csv', '.md', '.svg'})
        for forbidden in ('RAW_CLIP_', 'RAW_ACCOUNT_', 'private reference', 'PRIVATE_WEIGHT_PATH', 'reference_pt'):
            self.assertNotIn(forbidden, public)
        self.assertFalse(result['new_model_selection'])
        self.assertTrue(list(Path('public-render').rglob('generic-asr.png')))
        with self.assertRaises(FileExistsError): report.generate(['plan.json'], 'public-render')


if __name__ == '__main__': unittest.main()
