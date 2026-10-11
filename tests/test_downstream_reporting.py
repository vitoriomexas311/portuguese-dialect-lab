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

    def test_zero_wer_axes_and_heatmap_never_display_negative_error(self):
        import matplotlib.pyplot as plt
        observed=[]
        def capture(fig,path):
            observed.append((fig.axes[0].get_ylim(),fig.axes[1].images[0].norm.vmin,fig.axes[1].images[0].norm.vmax))
            plt.close(fig)
        with patch.object(report,'save_figure',side_effect=capture):
            report.render_generic(report.generic_plan('plan.json'),Path('figure'))
        self.assertEqual(observed[0][0][0],0)
        self.assertEqual(observed[0][1],0)
        self.assertGreater(observed[0][2],0)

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

    @staticmethod
    def english_fixture(split='dev'):
        count = 50 if split == 'dev' else 100
        cohort = dict(rows=count, contributor_groups=count, benchmark_identity='fixture-english', study_identity='fixture-study',
            native_ordered_id_digest='ordered', sorted_id_digest='sorted', split_counts={split: count},
            pt_reference_complete=count, english_reference_complete=count, english_provenance_complete=count,
            duration_min_seconds=3, duration_max_seconds=10, unexpected_private_text='RAW_SECRET_ENGLISH')
        def recipe(kind): return dict(global_asr={'model': 'generic'}, english={'type': kind, 'name': 'opusmt'}, dialect_conditioning={'validated': False})
        def scores(value): return dict(chrf_plus_plus=value, sacrebleu=value, n=count, bleu_signature='synthetic BLEU', chrf_signature='synthetic chrF++')
        runtime = dict(asr={'fixed': 'same generic ASR'}, english={'fixed': 'MT'})
        return cohort, recipe, scores, runtime

    def test_english_dev_only_groups_exact_cohort_and_upstream_asr(self):
        cohort, recipe, scores, runtime = self.english_fixture()
        paths=[]
        for i, kind in enumerate(('text_mt', 'mlx_text_mt')):
            path=f'english-dev-{i}.json';paths.append(path)
            write_json(path, dict(schema='actual-english-dev-v1', status='completed', split='dev', quality_evaluated=True,
                human_english_provenance_enabled=True, english_reference_rows=50, sealed_test_rows_accessed=0,
                cohort=cohort, runtime_snapshots=runtime, recipe=recipe(kind), translation_metrics=scores(20 + i)))
        sections = report.english_sections(paths)
        self.assertEqual(len(sections), 1); self.assertEqual(len(sections[0]['candidates']), 2)
        self.assertNotIn('RAW_SECRET_ENGLISH', json.dumps(sections))
        value=json.loads(Path(paths[0]).read_text());value['translation_metrics']['n']=49;write_json(paths[0],value)
        with self.assertRaisesRegex(ValueError,'Complete'): report.english_sections(paths)

    def test_english_frozen_test_keeps_choice_and_saved_intervals_without_private_reads(self):
        cohort, recipe, scores, runtime = self.english_fixture('test')
        selection=dict(kind='sealed-english-selection-v1', frozen=True, selected_recipe_id='selected', comparison_recipe_ids=['baseline'],
            test_recipes={key:dict(recipe=recipe(kind), runtime_snapshots=runtime) for key,kind in
                          (('selected','mlx_text_mt'),('baseline','text_mt'))})
        write_json('english-selection.json',selection)
        interval=dict(low=18, high=22, unit='speaker', resamples=1000, seed=42)
        paired=dict(unit='speaker',resamples=1000,seed=42,metrics={metric:dict(a=20,b=10,a_minus_b=10,low=-1,high=15,private_text='RAW_SECRET_ENGLISH')
                    for metric in ('chrf_plus_plus','sacrebleu')})
        value=dict(status='completed', split='test', quality_evaluated=True, human_english_provenance_enabled=True,
            no_reselection_or_calibration=True, selection_file='english-selection.json',selection_sha256=report.sha('english-selection.json'),
            selected_recipe_id='selected',clips=100,cohort=cohort,
            recipes={'selected':dict(translation_metrics=scores(20)),'baseline':dict(translation_metrics=scores(10))},
            selected_english_intervals={metric:interval for metric in ('chrf_plus_plus','sacrebleu')},paired_comparisons={'baseline':paired})
        write_json('english-test.json',value)
        with patch.object(report,'read_jsonl',side_effect=AssertionError('No English private reads')):
            sections=report.english_sections(['english-test.json'])
            with patch.object(report,'revision',return_value='synthetic-source'):
                result=report.generate([], 'english-public',english_reports=['english-test.json'])
        self.assertEqual(sections[0]['selected_recipe_id'],'selected')
        self.assertNotIn('RAW_SECRET_ENGLISH',json.dumps(sections))
        self.assertFalse(result['private_predictions_opened'])
        self.assertTrue(list(Path('english-public').rglob('english-paired.png')))
        value['selected_recipe_id']='baseline';write_json('english-test.json',value)
        with self.assertRaisesRegex(ValueError,'frozen'):report.english_sections(['english-test.json'])

    def test_routing_reference_controls_are_diagnostic_and_not_latency(self):
        self.plan.update(sources={'fixture-source':'a'*64},routes={'BR':'small','PT':'medium'})
        write_json('plan.json',self.plan)
        value=dict(schema='controlled-asr-routing-v1',status='completed',split='dev',
            plan=dict(path='plan.json',sha256=report.sha('plan.json')),source_pins=self.plan['sources'],global_model='small',routes=self.plan['routes'],
            quality_only=True,model_switch_latency_measured=False,
            conditions={name:dict(asr_metrics=asr_metrics(self.rows),route_clip_counts={'small':4}) for name in ('generic','predicted','oracle','wrong')})
        write_json('routing.json',value)
        section=report.routing_section('routing.json')
        self.assertEqual([r['reference_assisted_diagnostic'] for r in section['conditions']],[False,False,True,True])
        with patch.object(report,'revision',return_value='synthetic-source'):
            report.generate([], 'routing-public',routing_reports=['routing.json'])
        self.assertTrue(list(Path('routing-public').rglob('routing-diagnostics.svg')))
        value['split']='test';write_json('routing.json',value)
        with self.assertRaisesRegex(ValueError,'unsupported'):report.routing_section('routing.json')


if __name__ == '__main__': unittest.main()
