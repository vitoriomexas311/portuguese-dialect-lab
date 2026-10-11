import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import policy_evaluation as study
from ptdialect.io import write_json


class PolicyEvaluationControls(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        previous=Path.cwd();os.chdir(self.temporary.name);self.addCleanup(os.chdir,previous)
        revision=patch.object(study,'revision',return_value='synthetic-fixture');revision.start();self.addCleanup(revision.stop)
        Path('comparison.json').write_text('{}')
        self.rows=[dict(id=str(i),path='/private/'+str(i)+'.wav',duration=4,audio_sha256=str(i),
            speaker_id='s'+str(i),label='pt-generic',text='fonte portuguesa',english='English reference',
            english_provenance='human fixture',split='dev') for i in range(50)]
        self.recipe=dict(asr_policy={'path':'policy'},policy_snapshot={'policy_sha256':'actual-policy'},
                         english={'type':'text_mt'},english_snapshot={'frozen':'mt'})
        self.plan=dict(recipes={'opus':{'recipe':self.recipe}},custody={})
        self.actual=dict(status='completed',clips=50,policy_sha256='actual-policy',actual_conditional_decoding=True,wall_seconds=7.)

    def dev_scope(self):
        return [patch.object(study,'comparison_gate',return_value=self.plan),
                patch.object(study.seal,'dev_rows',return_value=self.rows),patch.object(study.seal,'verify_audio'),
                patch.object(study,'sources',return_value={}),patch.object(study.seal,'versions',return_value={})]

    def test_allocation_gates_precede_model_or_test_reference_access(self):
        with patch.object(study,'asr_test_gate') as asr,patch.object(study,'comparison_gate') as dev,patch.object(study,'english_test_gate') as sealed:
            for function,args in ((study.run_asr_test,('plan','out')),(study.run_english_dev,('plan','key','out')),
                                  (study.run_english_test,('selection','out'))):
                with self.assertRaisesRegex(ValueError,'allocation'):function(*args)
            asr.assert_not_called();dev.assert_not_called();sealed.assert_not_called()

    def test_failed_conditional_seal_rejected_before_full100_reader(self):
        with patch.object(study,'english_test_gate',side_effect=ValueError('bad frozen source')),patch.object(study.seal,'test_rows') as read:
            with self.assertRaisesRegex(ValueError,'frozen source'):
                study.run_english_test('selection','out',allocated_model=True)
            read.assert_not_called()

    def test_actual_conditional_dev_references_stay_parent_and_empty_strings_are_scored(self):
        observed=[]
        def asr(rows,*a,**k):
            self.assertEqual(len(rows),50)
            self.assertTrue(all(not {'label','text','english','speaker_id','english_provenance'}&set(r) for r in rows))
            observed.append('asr-exited');return ['']+['machine PT']*49,self.actual
        def english(rows,texts,*a):
            self.assertEqual(observed,['asr-exited']);self.assertEqual(texts[0],'')
            self.assertTrue(all(not {'label','text','english','speaker_id','english_provenance'}&set(r) for r in rows))
            observed.append('mt-exited');return ['']+['English reference']*49,{'complete':True}
        from contextlib import ExitStack
        with ExitStack() as stack:
            for context in self.dev_scope():stack.enter_context(context)
            stack.enter_context(patch.object(study.speech,'transcribe_batch',side_effect=asr))
            stack.enter_context(patch.object(study.batch,'english_batch',side_effect=english))
            result=study.run_english_dev('comparison.json','opus','dev.json',allocated_model=True)
        self.assertEqual(result['status'],'completed');self.assertEqual(result['translation_metrics']['n'],50)
        self.assertEqual(result['empty_translation_count'],1);self.assertEqual(result['shared_asr_wall_seconds'],7.)
        evidence=result['private_prediction_files']['dev']
        self.assertEqual(study.sha(evidence['path']),evidence['sha256'])
        self.assertAlmostEqual(result['selection_wall_seconds'],7+result['english_stage_wall_seconds'])
        self.assertEqual(observed,['asr-exited','mt-exited'])

    def test_partial_english_batch_cannot_produce_any_complete_quality(self):
        from contextlib import ExitStack
        with ExitStack() as stack:
            for context in self.dev_scope():stack.enter_context(context)
            stack.enter_context(patch.object(study.speech,'transcribe_batch',return_value=(['machine']*50,self.actual)))
            stack.enter_context(patch.object(study.batch,'english_batch',return_value=(['partial']*49,{})))
            score=stack.enter_context(patch.object(study,'score_predictions'))
            result=study.run_english_dev('comparison.json','opus','failed.json',allocated_model=True)
            score.assert_not_called()
        self.assertEqual(result['status'],'failed');self.assertFalse(result['quality_evaluated'])
        self.assertNotIn('translation_metrics',result)

    def test_committed_machine_asr_reuse_is_exact_and_never_reloads_speech(self):
        private=Path('reuse');private.mkdir();write_json('machine.json',[dict(id=r['id'],machine_asr='actual machine') for r in self.rows])
        prior=dict(schema='actual-conditional-english-dev-v1',status='completed',quality_evaluated=True,split='dev',
            comparison=study.binding('comparison.json'),cohort=study.seal.descriptor(self.rows),recipe=self.recipe,
            source_sha256={},metric_versions={},machine_asr=study.binding('machine.json'),actual_asr_policy_runtime=self.actual)
        Path('committed-dev.json').write_text('{}')
        with patch.object(study,'read_committed_json',return_value=prior),patch.object(study,'sources',return_value={}),\
             patch.object(study.seal,'versions',return_value={}),patch.object(study.speech,'transcribe_batch') as neural:
            text,actual,machine,reused=study.dev_asr(self.rows,self.recipe,'comparison.json',private,reuse_asr_from='committed-dev.json')
            neural.assert_not_called();self.assertEqual(text,['actual machine']*50);self.assertEqual(actual,self.actual)
            Path('machine.json').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'bytes changed'):
                study.dev_asr(self.rows,self.recipe,'comparison.json',private,reuse_asr_from='committed-dev.json')

    def test_regional_policy_cannot_compete_for_english_upstream(self):
        context={'policy':{'selected_policy':'predicted_route'},'plan':{'cohort':{'evaluation_digest':'fine5'},'wrong_label_order':['regional']}}
        with patch.object(study.batch,'canonical_recipe') as canonical:
            with self.assertRaisesRegex(ValueError,'NATIONAL'):study.english_spec(context,{})
            canonical.assert_not_called()

    def test_direct_st_must_use_preselected_best_national_whisper(self):
        context=dict(policy={'selected_policy':'predicted_prompt'},plan=dict(cohort={'evaluation_digest':study.NATIONAL_DEV_DIGEST},
            wrong_label_order=['pt-BR','pt-PT'],global_model='qwen',prompt_model='medium',
            runtime={'qwen':{'candidate':{'model':'qwen'}},'medium':{'candidate':{'model':'medium'}}}))
        with patch.object(study.batch,'canonical_recipe',return_value={'english':{'type':'direct_speech','candidate':{'model':'large-v3'}}}):
            with self.assertRaisesRegex(ValueError,'best NATIONAL'):study.english_spec(context,{})

    def test_runtime_tie_uses_shared_observed_cost_not_cached_invocation_wall(self):
        def item(cost,invocation):return {'report':{'translation_metrics':{'chrf_plus_plus':50,'sacrebleu':25},
            'selection_wall_seconds':cost,'wall_seconds':invocation}}
        self.assertEqual(study.english_winner({'fresh':item(10,10),'cached':item(12,2)}),'fresh')

    def test_partial_sealed_comparator_failure_scores_no_selected_subset(self):
        records=[dict(r,id=str(i),speaker_id='s'+str(i)) for i in range(100) for r in self.rows[:1]]
        choice=dict(custody={},selected_recipe_id='opus',test_recipe_ids=['opus','mlx','direct'])
        plan={'recipes':{key:{'recipe':self.recipe} for key in choice['test_recipe_ids']}}
        Path('selection.json').write_text('{}')
        with patch.object(study,'english_test_gate',return_value=(choice,plan)),\
             patch.object(study.seal,'test_rows',return_value=records),patch.object(study.seal,'verify_audio'),\
             patch.object(study.speech,'transcribe_batch',return_value=(['machine']*100,dict(self.actual,clips=100))),\
             patch.object(study.batch,'english_batch',side_effect=[(['English']*100,{}),RuntimeError('MT failed')]),\
             patch.object(study,'score_predictions') as score,patch.object(study.seal,'english_intervals') as intervals:
            result=study.run_english_test('selection.json','failed-test.json',allocated_model=True)
            score.assert_not_called();intervals.assert_not_called()
        self.assertEqual(result['status'],'failed');self.assertFalse(result['quality_evaluated'])
        self.assertEqual(result['cohort']['rows'],100);self.assertEqual(result['cohort']['contributor_groups'],100)
        self.assertTrue(result['human_english_provenance_enabled']);self.assertEqual(result['english_reference_rows'],100)
        self.assertEqual(set(result['private_prediction_files']),{'opus'})
        evidence=result['private_prediction_files']['opus'];self.assertEqual(study.sha(evidence['path']),evidence['sha256'])

    def test_asr_rows_preserve_genuine_empty_and_do_not_require_english_gold(self):
        rows=[dict(id='x',speaker_id='s',label='A',text='fonte')]
        result=study.asr_prediction_rows(rows,[''])
        self.assertEqual(result[0]['prediction'],'');self.assertIsNone(result[0]['reference_en'])
        with self.assertRaises(ValueError):study.asr_prediction_rows(rows,[])

    def test_english_plan_requires_all_three_fixed_mechanisms_before_any_models(self):
        for name in ('opus.json','mlx.json'):Path(name).write_text('{}')
        recipes={name:dict(policy_snapshot={'same':'national'},english={'type':kind})
                 for name,kind in (('opus.json','text_mt'),('mlx.json','mlx_text_mt'))}
        with patch.object(study,'read_committed_json',return_value={'schema':'english-comparison-protocol-v1'}),\
             patch.object(study,'recipe_gate',side_effect=lambda path:recipes[path]):
            with self.assertRaisesRegex(ValueError,'exactly OPUS'):
                study.prepare_english_plan(list(recipes),'invalid-plan.json')
        self.assertFalse(Path('invalid-plan.json').exists())

    def test_heldout_asr_runs_selected_then_global_and_fixed_speaker_comparison(self):
        Path('asr-plan.json').write_text('{}');Path('manifest.jsonl').write_text('fixture')
        rows=[dict(id='x',path='/private/x.wav',duration=4,audio_sha256='hash',speaker_id='s',label='A',text='fonte',split='test')]
        plan=dict(manifest='manifest.jsonl',manifest_sha256=study.sha('manifest.jsonl'),benchmark_identity='benchmark',study_identity='study',
                  cohort=study.descriptor(rows),policy={'path':'frozen-policy'},policy_snapshot={})
        context={'policy':{'selected_policy':'predicted_route'},'plan':{'global_model':'baseline','runtime':{'baseline':{'candidate':{},'snapshot':{}}}}}
        order=[]
        def actual(*a,**k):order.append('selected-exited');return [''],{'status':'completed'}
        def generic(*a,**k):self.assertEqual(order,['selected-exited']);order.append('global-exited');return ['fonte'],{'status':'completed'}
        with patch.object(study,'asr_test_gate',return_value=plan),patch.object(study,'asr_test_rows',return_value=(rows,rows)),\
             patch.object(study,'benchmark_identity',return_value='benchmark'),patch.object(study,'study_identity',return_value='study'),\
             patch.object(study.seal,'verify_audio'),patch.object(study.speech,'transcribe_batch',side_effect=actual),\
             patch.object(study.speech,'resolve',return_value=context),patch.object(study.batch,'speech_batch',side_effect=generic),\
             patch.object(study,'sources',return_value={}),patch.object(study,'compare',return_value={'resamples':1000}) as comparison:
            result=study.run_asr_test('asr-plan.json','asr-test.json',allocated_model=True)
        self.assertEqual(result['status'],'completed');self.assertEqual(result['selected_asr_metrics']['corpus']['normalized_wer'],1.)
        self.assertEqual(set(result['private_prediction_files']),{'selected','global'})
        for item in result['private_prediction_files'].values():self.assertEqual(study.sha(item['path']),item['sha256'])
        self.assertEqual(comparison.call_args.kwargs,{'resamples':1000,'seed':42})
        self.assertEqual(order,['selected-exited','global-exited'])


if __name__=='__main__':unittest.main()
