"""No neural inference: immutable queue, development selection, serial execution."""
import copy
import fcntl
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ptdialect import native_quality_queue as queue


def row(i, split='dev'):
    return dict(id=str(i), dataset='fixture', recording_id='r'+str(i), speaker_id='s'+str(i),
                split=split, duration=4, label='A', text='ola mundo', path='/private/clip.wav')


class NativeQueueControls(unittest.TestCase):
    def test_selected_never_includes_sealed_or_clipped_references(self):
        rows = [row(1), row(2, 'test'), dict(row(3), duration=12)]
        self.assertEqual([r['id'] for r in queue.selected(rows)], ['1'])
        with self.assertRaisesRegex(ValueError, 'segment'):
            queue.selected([dict(row(1), start=1)])

    def test_translation_preparation_rejects_any_test_row_before_model_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, 'read_jsonl', return_value=[row(i, 'test' if i==49 else 'dev') for i in range(50)]), \
             patch.object(queue, 'candidate') as candidate, patch.object(queue, '_model_identity') as mt:
            with self.assertRaisesRegex(ValueError, 'dev-only'):
                queue.prepare_translation(Path(tmp)/'plan.json', 'fixture')
            candidate.assert_not_called(); mt.assert_not_called()

    def fixture(self):
        pins = dict(model_id='model', revision='a'*40, sha256='b'*64, source_revision='c'*40)
        build = dict(binary_sha256='d'*64, library_sha256={})
        candidate = dict(candidate=dict(backend='whisper.cpp', model='small', device='metal', beam_size=5, pins=pins),
                         build=build, weight_license='MIT', quantization='unquantized')
        cohort = dict(manifest='fixture.jsonl', benchmark_identity='bench', study_identity='study', evaluation_digest='clips', clips=1)
        plan = dict(kind='development-only-native-ASR-baselines', candidates={'small':candidate}, cohorts={'fixture':cohort})
        job = dict(id='fixture-small', candidate='small', cohort='fixture', split='dev', condition='generic', task='transcribe')
        native = dict(status='completed', process_exit_code=0, metal_acceleration_claim=True, device_requested='metal',
                      model={k:pins[k] for k in ('model_id','revision','sha256')},
                      runtime=dict(build, source_revision=pins['source_revision']))
        result = dict(status='completed', benchmark_identity='bench', study_identity='study', evaluation_digest='clips', clips=1,
                      native=[native], asr_metrics=dict(status='measured'))
        return plan,job,result

    def test_result_rejects_unproved_metal_mutated_weights_or_binary(self):
        plan,job,result = self.fixture()
        queue.validate_result(result, plan, job)
        for mutate in (
            lambda r: r['native'][0].update(metal_acceleration_claim=False),
            lambda r: r['native'][0]['model'].update(sha256='wrong'),
            lambda r: r['native'][0]['runtime'].update(binary_sha256='wrong')):
            changed = copy.deepcopy(result); mutate(changed)
            with self.assertRaises(ValueError): queue.validate_result(changed, plan, job)

    def test_exclusive_lock_refuses_second_model_job(self):
        plan,job,_ = self.fixture(); plan.update(jobs=[job], code_sources={'fixture':'hash'}, package_versions=queue.versions())
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp); Path('.artifacts').mkdir()
                with Path('.artifacts/native-quality-queue.lock').open('w') as held:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with patch.object(queue, 'read_committed_json', return_value=plan), \
                         patch.object(queue, 'sources', return_value=plan['code_sources']), \
                         patch.object(queue, 'cohort_identity', return_value=plan['cohorts']['fixture']), \
                         patch.object(queue, 'check_candidate', return_value=plan['candidates']['small']['candidate']), \
                         patch.object(queue, 'verify_audio'), patch.object(queue.asr_study, 'run') as model:
                        with self.assertRaisesRegex(ValueError, 'exclusive'):
                            queue.execute('plan.json', 'fixture-small')
                        model.assert_not_called()
            finally:
                os.chdir(original)


if __name__ == '__main__':
    unittest.main()
