"""Synthetic references/metadata only; no real freeze, sealed data, audio or models."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from ptdialect import sealed_english as study


def rows(n=150):
    return [dict(id=str(i),dataset='fixture',speaker_id='speaker'+str(i),recording_id='recording'+str(i),
                 path='/not-opened/'+str(i)+'.wav',audio_sha256='audio'+str(i),duration=4,label='pt',
                 split='dev' if i<50 else 'test',text='PT reference '+str(i),english='EN reference '+str(i),
                 english_provenance={'human_fixture':True}) for i in range(n)]


def recipe(pin):
    return study.batch.canonical_recipe({'global_asr':dict(backend='whisper.cpp',model='small',device='metal',beam_size=5,
        pins=dict(model_id='ggerganov/whisper.cpp',revision='a'*40,source_revision='b'*40,sha256='c'*64)),
        'english':dict(type='text_mt',name='opusmt',model_id='Helsinki-NLP/opus-mt-ROMANCE-en',revision=pin*40),'prompt':None})


def runtime(value):return {'asr':{'fixed':'same global runtime'},'english':{'fixed':value['english']['revision']}}


class SealedControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        original=Path.cwd();os.chdir(self.tmp.name);self.addCleanup(os.chdir,original)
        self.all=rows();self.dev=self.all[:50];self.test=study.balanced_subset(self.all[50:],10000,42)
        Path('.artifacts').mkdir()
        self.full=Path('.artifacts/full150.jsonl');study.write_jsonl(self.full,self.all)
        evidence={}
        for name in ('custodian','protocol','dev_view'):
            path=Path('results/data')/(name+'.json');study.write_json(path,{'fixture':name})
            evidence[name]={'path':str(path),'sha256':study.sha(path)}
        self.data={'aggregate':{'dev50_view':study.descriptor(self.dev),'full150':study.descriptor(self.all),
                               'full_manifest_sha256':study.sha(self.full),
                               'test100_balanced_subset_limit10000_seed42':study.descriptor(self.test)},
                   'paths':{'full':str(self.full),'dev':'.artifacts/dev50.jsonl'},'evidence':evidence,
                   'rule':{'test_group_digest':study.digest(sorted(r['speaker_id'] for r in self.test))}}
        self.paths=[]
        for pin,chrf in [('a',10),('b',20)]:
            value=recipe(pin);path=Path('results/dev')/(pin+'.json')
            report={'schema':'actual-english-dev-v1','status':'completed','split':'dev','quality_evaluated':True,
                    'human_english_provenance_enabled':True,'english_reference_rows':50,'sealed_test_rows_accessed':0,
                    'cohort':study.descriptor(self.dev),'source_sha256':study.sources(),'metric_versions':study.versions(),
                    'recipe':value,'runtime_snapshots':runtime(value),'translation_metrics':{'chrf_plus_plus':chrf,'sacrebleu':5,'n':50,'bleu_signature':'synthetic','chrf_signature':'synthetic'},
                    'wall_seconds':1}
            study.write_json(path,report);self.paths.append(str(path))
        self.factory_patches=[patch.object(study,'custody',return_value=self.data),
            patch.object(study,'read_committed_json',side_effect=lambda p:json.loads(Path(p).read_text())),
            patch.object(study,'revision',return_value='synthetic-code'),
            patch.object(study.batch,'snapshots',side_effect=runtime)]
        for p in self.factory_patches:p.start();self.addCleanup(p.stop)

    def frozen(self):
        return study.freeze(self.paths,'results/selection.json',baseline_reports=[self.paths[0]])

    def test_factory_reads_dev_metadata_only_and_uses_predeclared_winner(self):
        with patch.object(study,'read_jsonl') as refs:
            selection=self.frozen()
            refs.assert_not_called()
        self.assertEqual(selection['selected_recipe_id'],study.digest(recipe('b')))
        self.assertEqual(selection['comparison_recipe_ids'],[study.digest(recipe('a'))])
        self.assertEqual(selection['test_recipe']['maximum_per_label'],10000)
        self.assertEqual(selection['test_recipe']['bootstrap_resamples'],1000)

    def test_not_run_quality_cannot_freeze(self):
        p=Path(self.paths[0]);r=json.loads(p.read_text());r.update(status='not_run',quality_evaluated=False);study.write_json(p,r)
        with self.assertRaisesRegex(ValueError,'actual complete'):
            self.frozen()

    def test_partial_metric_count_cannot_freeze_a50_row_cohort(self):
        path=Path(self.paths[0]);report=json.loads(path.read_text());report['translation_metrics']['n']=49
        study.write_json(path,report)
        with self.assertRaisesRegex(ValueError,'all50'):
            self.frozen()

    def test_frozen_top_level_policy_must_match_selected_actual_runtime(self):
        selection=self.frozen();selection['english']=recipe('a')['english'];study.write_json('results/selection.json',selection)
        study.batch.snapshots.reset_mock()
        with patch.object(study,'read_jsonl') as refs:
            with self.assertRaisesRegex(ValueError,'Top-level deployment'):
                study.gate('results/selection.json')
            refs.assert_not_called();study.batch.snapshots.assert_not_called()

    def test_runtime_drift_blocks_gate_before_any_test_reference_or_model(self):
        self.frozen();study.batch.snapshots.side_effect=lambda r:{'changed':'runtime'}
        with patch.object(study,'read_jsonl') as refs:
            with self.assertRaisesRegex(ValueError,'drifted'):
                study.gate('results/selection.json')
            refs.assert_not_called()

    def test_invalid_selection_blocks_before_full_manifest_hash_parse_or_audio(self):
        study.write_json('results/invalid.json',{'frozen':False})
        with patch.object(study,'test_rows') as full,patch.object(study.batch,'speech_batch') as model:
            with self.assertRaisesRegex(ValueError,'committed actual-DEV'):
                study.evaluate_test('results/invalid.json','results/test.json')
            full.assert_not_called();model.assert_not_called()

    def test_changed_full_sha_rejects_before_reference_parse(self):
        self.full.write_text(self.full.read_text()+'\n')
        with patch.object(study,'read_jsonl') as refs:
            with self.assertRaisesRegex(ValueError,'bytes differ'):
                study.test_rows(self.data)
            refs.assert_not_called()

    def test_test_cohort_cannot_drop_out_of_range_rows(self):
        bad=copy.deepcopy(self.all);bad[-1]['duration']=2
        data=copy.deepcopy(self.data);data['aggregate']['full150']=study.descriptor(bad)
        with patch.object(study,'sha',return_value=data['aggregate']['full_manifest_sha256']), \
             patch.object(study,'read_jsonl',return_value=bad),patch.object(study,'balanced_subset') as sample:
            with self.assertRaisesRegex(ValueError,'All100'):
                study.test_rows(data)
            sample.assert_not_called()

    def test_matching_exact100_order_and_reference_identity(self):
        actual=study.test_rows(self.data)
        self.assertEqual(len(actual),100)
        self.assertEqual(study.digest([r['id'] for r in actual]),study.descriptor(self.test)['native_ordered_id_digest'])

    def test_one_asr_batch_exits_before_english_and_no_test_reselection(self):
        selection=self.frozen();events=[]
        def speech(*args):events.append('asr exited');return ['machine']*100,{'completed':True}
        def english(*args):
            self.assertEqual(events[0],'asr exited');events.append('english');return ['']*100,{'completed':True}
        with patch.object(study,'gate',return_value=selection),patch.object(study,'test_rows',return_value=self.test), \
             patch.object(study,'verify_audio'),patch.object(study.batch,'speech_batch',side_effect=speech) as asr, \
             patch.object(study.batch,'english_batch',side_effect=english) as mt, \
             patch.object(study,'score_predictions',return_value={'translation':{'chrf_plus_plus':0,'sacrebleu':0,'n':100}}), \
             patch.object(study,'asr_metrics',return_value={'fixture':True}),patch.object(study,'compare',return_value={'paired':True}) as compare, \
             patch.object(study,'english_intervals',return_value={'resamples':1000}):
            result=study.evaluate_test('results/selection.json','results/test.json')
        self.assertEqual(result['status'],'completed');self.assertEqual(asr.call_count,1);self.assertEqual(mt.call_count,2)
        self.assertEqual(result['clips'],100);self.assertTrue(result['no_reselection_or_calibration'])
        self.assertEqual(compare.call_args.kwargs,{'resamples':1000,'seed':42})
        self.assertTrue(all(r['empty_translation_count']==100 for r in result['recipes'].values()))

    def test_partial_comparator_prevents_all_whole_cohort_quality(self):
        selection=self.frozen()
        with patch.object(study,'gate',return_value=selection),patch.object(study,'test_rows',return_value=self.test), \
             patch.object(study,'verify_audio'),patch.object(study.batch,'speech_batch',return_value=(['machine']*100,{})), \
             patch.object(study.batch,'english_batch',side_effect=[(['first']*100,{}),(['partial']*99,{})]), \
             patch.object(study,'score_predictions') as score:
            result=study.evaluate_test('results/selection.json','results/test.json')
        self.assertEqual(result['status'],'failed');self.assertFalse(result['quality_evaluated'])
        score.assert_not_called();self.assertNotIn('recipes',result)

    def test_absolute_english_bootstrap_has_fixed1000_speaker_resamples(self):
        predicted=study.prediction_rows(self.test,['machine']*100,['English']*100)
        with patch.object(study,'score_predictions',return_value={'translation':{'chrf_plus_plus':1,'sacrebleu':2}}) as score:
            result=study.english_intervals(predicted)
        self.assertEqual(score.call_count,1000);self.assertEqual(result['chrf_plus_plus']['resamples'],1000)
        self.assertEqual(result['chrf_plus_plus']['seed'],42)


if __name__=='__main__':unittest.main()
