"""Actual-policy schema fixtures only; no real outputs/audio/models/reference reads."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import downstream_reporting as output, downstream_policy_reporting as policy
from ptdialect.asr_study import asr_metrics
from ptdialect.io import digest, write_json
import test_downstream_reporting as fixture_module


class PolicyReportControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        prior = Path.cwd(); os.chdir(self.tmp.name); self.addCleanup(os.chdir, prior)
        for module in (output, policy):
            reader = patch.object(module, 'read_committed_json', side_effect=lambda path: json.loads(Path(path).read_text()))
            reader.start(); self.addCleanup(reader.stop)
        value = dict(schema='portuguese-asr-dev-policy-freeze-v1', frozen=True, split='dev', selected_policy='predicted_route')
        write_json('policy.json', value)
        self.policy_binding = dict(path='policy.json', sha256=output.sha('policy.json'))
        self.snapshot = dict(policy_sha256=self.policy_binding['sha256'], selected_policy='predicted_route',
                             runtimes={'model': {'private': 'RAW_SECRET_MODEL_METADATA'}})

    def actual(self, n):
        return dict(status='completed', clips=n, selected_policy='predicted_route',
                    actual_conditional_decoding=True, policy_sha256=self.snapshot['policy_sha256'])

    @staticmethod
    def paired(a, b, n, metric):
        return dict(unit='speaker', resamples=1000, seed=42, clips=n,
                    metrics={metric: dict(a=a, b=b, a_minus_b=a-b, low=a-b, high=a-b)})

    def asr_fixture(self):
        rows = [dict(id=f'RAW_CLIP_{i}', speaker_id=f'RAW_ACCOUNT_{i}', label='A' if i<2 else 'B',
                     task='transcribe', prediction='private reference', reference_pt='private reference') for i in range(4)]
        generic = [dict(row, prediction='') for row in rows]
        cohort = dict(clips=4, speakers=4, evaluation_digest=digest([r['id'] for r in rows]), audio_seconds=20)
        plan = dict(schema='selected-asr-test-plan-v1', policy=self.policy_binding, policy_snapshot=self.snapshot,
                    source_sha256={'fixture-source':'a'*64}, cohort=cohort, benchmark_identity='fixture-benchmark',study_identity='fixture-study',
                    recipe=dict(paired_bootstrap_resamples=1000,bootstrap_seed=42,refit_calibration=False))
        write_json('asr-plan.json',plan)
        value=dict(schema='actual-selected-asr-test-v1',status='completed',split='test',quality_evaluated=True,
                   no_reselection_or_calibration=True,plan=dict(path='asr-plan.json',sha256=output.sha('asr-plan.json')),
                   source_sha256=plan['source_sha256'],cohort=cohort,selected_runtime=self.actual(4),
                   private_prediction_files={key:dict(path='.artifacts/'+key+'.jsonl',sha256='a'*64) for key in ('selected','global')},
                   selected_asr_metrics=asr_metrics(rows),global_asr_metrics=asr_metrics(generic),
                   paired_selected_vs_global=self.paired(0,1,4,'speaker_label_macro_wer'))
        write_json('asr-test.json',value);return value

    def test_actual_heldout_policy_retains_frozen_choice_and_matches_cohort(self):
        value=self.asr_fixture();section=policy.selected_asr_section('asr-test.json')
        self.assertEqual(section['selected_policy'],'predicted_route')
        self.assertEqual(section['paired_selected_vs_global']['a_minus_b'],-1)
        with patch.object(output,'revision',return_value='synthetic-source'):
            result=output.generate([], 'asr-public',selected_asr_reports=['asr-test.json'])
        self.assertFalse(result['private_predictions_opened'])
        self.assertTrue(list(Path('asr-public').rglob('selected-policy-asr.png')))
        self.assertNotIn('RAW_SECRET_MODEL_METADATA',json.dumps(result))
        value['cohort']['clips']=3;write_json('asr-test.json',value)
        with self.assertRaisesRegex(ValueError,'cohort'):policy.selected_asr_section('asr-test.json')

    def test_generic_execution_cannot_stand_in_for_actual_conditional_policy(self):
        value=self.asr_fixture();value['selected_runtime']['actual_conditional_decoding']=False
        write_json('asr-test.json',value)
        with self.assertRaisesRegex(ValueError,'generic'):policy.selected_asr_section('asr-test.json')

    def conditional_fixture(self):
        dev, _, _, _ = fixture_module.DownstreamReportControls.english_fixture('dev')
        test, _, _, _ = fixture_module.DownstreamReportControls.english_fixture('test')
        #Real seal.descriptor emits only its12 standard fields. Custody may
        #add the two known provenance-only lineage fields tested below.
        dev.pop('unexpected_private_text');test.pop('unexpected_private_text')
        def scores(n,x):return dict(n=n,chrf_plus_plus=x,sacrebleu=x,bleu_signature='synthetic',chrf_signature='synthetic')
        plan=dict(schema='conditional-english-comparison-plan-v1',recipes={},baseline_recipe_ids=[],
                  custody=dict(aggregate=dict(dev50_view=dev,test100_balanced_subset_limit10000_seed42=test)),
                  source_sha256={'fixture-source':'a'*64},metric_versions={'scorer':'fixture'})
        for kind in ('text_mt','mlx_text_mt','direct_speech'):
            spec=dict(type=kind,name='opusmt',candidate={'model':'small'});key=digest(spec)
            recipe=dict(schema='conditional-english-recipe-v1',asr_policy=self.policy_binding,policy_snapshot=self.snapshot,
                        english=spec,english_snapshot={'identity':kind})
            name='recipe-'+key+'.json';write_json(name,recipe)
            plan['recipes'][key]=dict(path=name,sha256=output.sha(name),recipe=recipe)
            plan['baseline_recipe_ids'].append(key)
        write_json('comparison.json',plan);binding=dict(path='comparison.json',sha256=output.sha('comparison.json'))
        dev_paths=[]
        for index,(key,item) in enumerate(plan['recipes'].items()):
            value=dict(schema='actual-conditional-english-dev-v1',status='completed',split='dev',quality_evaluated=True,
                       human_english_provenance_enabled=True,english_reference_rows=50,sealed_test_rows_accessed=0,
                       comparison=binding,recipe_id=key,recipe=item['recipe'],source_sha256=plan['source_sha256'],metric_versions=plan['metric_versions'],
                       cohort=dev,actual_asr_policy_runtime=self.actual(50),translation_metrics=scores(50,20+index))
            value['private_prediction_files']={'dev':dict(path='.artifacts/'+key+'.jsonl',sha256='a'*64)}
            name='conditional-dev-'+str(index)+'.json';write_json(name,value);dev_paths.append(name)
        keys=list(plan['recipes']);selected=keys[0]
        choice=dict(schema='conditional-english-selection-v1',frozen=True,comparison=binding,custody=plan['custody'],
                    source_sha256=plan['source_sha256'],metric_versions=plan['metric_versions'],
                    selected_recipe_id=selected,test_recipe_ids=keys)
        write_json('conditional-selection.json',choice)
        paired={}
        for index,key in enumerate(keys[1:],1):
            paired[key]=self.paired(20,20+index,100,'chrf_plus_plus')
            paired[key]['metrics']['sacrebleu']=copy.deepcopy(paired[key]['metrics']['chrf_plus_plus'])
        value=dict(schema='actual-conditional-english-test-v1',status='completed',split='test',quality_evaluated=True,
                   no_reselection_or_calibration=True,clips=100,selection=dict(path='conditional-selection.json',sha256=output.sha('conditional-selection.json')),
                   source_sha256=plan['source_sha256'],metric_versions=plan['metric_versions'],cohort=test,
                   human_english_provenance_enabled=True,english_reference_rows=100,sealed_test_rows_accessed=100,
                   private_prediction_files={key:dict(path='.artifacts/'+key+'.jsonl',sha256='a'*64) for key in keys},
                   selected_recipe_id=selected,actual_asr_policy_runtime=self.actual(100),
                   results={key:dict(translation_metrics=scores(100,20+index)) for index,key in enumerate(keys)},
                   selected_confidence_intervals={metric:dict(low=18,high=22,unit='speaker',resamples=1000,seed=42) for metric in ('chrf_plus_plus','sacrebleu')},
                   paired_comparisons=paired)
        write_json('conditional-test.json',value)
        return dev_paths,value

    def test_conditional_english_actual_schema_has_no_generic_bridge(self):
        paths,value=self.conditional_fixture()
        sections=policy.conditional_english_sections(paths+['conditional-test.json'])
        self.assertEqual(len(sections),2)
        self.assertTrue(all(section['asr_scope']=='Actual conditional ASR policy; generic fallback allowed' for section in sections))
        self.assertEqual(sections[-1]['selected_recipe_id'],value['selected_recipe_id'])
        self.assertIn('exactly matches',sections[-1]['cohort_provenance'])
        with patch.object(output,'revision',return_value='synthetic-source'):
            result=output.generate([], 'conditional-public',conditional_english_reports=paths+['conditional-test.json'])
        text='\n'.join(path.read_text() for path in Path('conditional-public').rglob('*') if path.suffix in {'.json','.csv','.svg','.md'})
        for private in ('RAW_SECRET_MODEL_METADATA','RAW_SECRET_ENGLISH','RAW_CLIP_','RAW_ACCOUNT_'):self.assertNotIn(private,text)
        self.assertFalse(result['private_predictions_opened'])
        value['actual_asr_policy_runtime']['actual_conditional_decoding']=False;write_json('conditional-test.json',value)
        with self.assertRaisesRegex(ValueError,'generic'):policy.conditional_english_sections(['conditional-test.json'])

    def test_incomplete_conditional_comparison_is_rejected(self):
        _,value=self.conditional_fixture();value['results'].pop(next(iter(value['results'])))
        write_json('conditional-test.json',value)
        with self.assertRaisesRegex(ValueError,'comparators'):policy.conditional_english_sections(['conditional-test.json'])

    def test_current_schema_requires_observed_cohort_and_private_sha_bindings(self):
        _,value=self.conditional_fixture();original=copy.deepcopy(value)
        value.pop('cohort');write_json('conditional-test.json',value)
        with self.assertRaisesRegex(ValueError,'Observed'):policy.conditional_english_sections(['conditional-test.json'])
        value=original;value['private_prediction_files']={};write_json('conditional-test.json',value)
        with self.assertRaisesRegex(ValueError,'SHA'):policy.conditional_english_sections(['conditional-test.json'])

    def test_real_custody_lineage_extras_preserve_exact_runtime_descriptor_checks(self):
        _,value=self.conditional_fixture()
        choice=json.loads(Path('conditional-selection.json').read_text())
        comparison=json.loads(Path('comparison.json').read_text())
        frozen=comparison['custody']['aggregate']['test100_balanced_subset_limit10000_seed42']
        frozen.update(ordered_id_digest='a'*64,selection='balanced_subset(test3to10s,10000,seed42)')
        def bind_updated():
            write_json('comparison.json',comparison)
            choice['comparison']['sha256']=output.sha('comparison.json');choice['custody']=comparison['custody']
            write_json('conditional-selection.json',choice)
            value['selection']['sha256']=output.sha('conditional-selection.json');write_json('conditional-test.json',value)
        bind_updated()
        sections=policy.conditional_english_sections(['conditional-test.json'])
        self.assertEqual(sections[0]['cohort']['native_ordered_id_digest'],value['cohort']['native_ordered_id_digest'])
        value['cohort']['native_ordered_id_digest']='different actual test order';write_json('conditional-test.json',value)
        with self.assertRaisesRegex(ValueError,'Observed'):policy.conditional_english_sections(['conditional-test.json'])
        value['cohort']['native_ordered_id_digest']=frozen['native_ordered_id_digest']
        frozen['unknown_future_lineage']='must not be silently ignored';bind_updated()
        with self.assertRaisesRegex(ValueError,'Observed'):policy.conditional_english_sections(['conditional-test.json'])


if __name__=='__main__':unittest.main()
