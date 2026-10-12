import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ptdialect import asr_conditioning_controller as controller
from ptdialect.asr_study import asr_metrics
from ptdialect.io import digest, write_json, write_jsonl


class ConditioningControls(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        self.records=[dict(id='a',path='/private/a.wav',duration=4,text='ola mundo',label='A',speaker_id='s1'),
                      dict(id='b',path='/private/b.wav',duration=5,text='bom dia',label='B',speaker_id='s2')]
        self.rows=[dict(id=r['id'],speaker_id=r['speaker_id'],label=r['label'],task='transcribe',
                        reference_pt=r['text'],prediction='' if i else r['text'],prompt=None)
                   for i,r in enumerate(self.records)]
        self.cohort=dict(benchmark_identity='benchmark',study_identity='study',
                         evaluation_digest=digest(['a','b']),clips=2)

    def report(self,model='small'):
        return dict(status='completed',split='dev',condition='generic',task='transcribe',translator=None,
                    maximum_per_label=50,clip_duration_range_seconds=[3,10],**self.cohort,
                    model=model,backend='whisper.cpp/metal',beam_size=5,
                    asr_metrics=asr_metrics(self.rows),private_output=str(self.directory),
                    native=[dict(status='completed',process_exit_code=0,metal_acceleration_claim=True)])

    def test_empty_real_hypothesis_is_retained_and_scored(self):
        scores=controller.complete_generic(self.report(),self.rows,self.cohort,self.records)
        self.assertEqual(scores[controller.METRIC],.5)
        self.assertEqual(scores['clips'],2)

    def test_partial_or_cpu_or_unmatched_generic_cannot_select(self):
        for mutate in ('cpu','partial','different','smoke','tampered_metric'):
            report=self.report();rows=self.rows
            if mutate=='cpu':report['native'][0]['metal_acceleration_claim']=False
            elif mutate=='partial':rows=self.rows[:1]
            elif mutate=='different':report['evaluation_digest']='other'
            elif mutate=='smoke':report['split']='train'
            else:report['asr_metrics'][controller.METRIC]=.01
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                controller.complete_generic(report,rows,self.cohort,self.records)

    def test_all_five_methods_required_not_four_native_candidates(self):
        paths=[]
        for model in ('small','medium','large-v3','parakeet'):
            report=self.report(model)
            if model=='parakeet':report['backend']='nemo/metal';report['beam_size']=None
            path=self.directory/(model+'.json');write_json(path,report);paths.append(str(path))
        write_jsonl(self.directory/'predictions.jsonl',self.rows)
        native={'candidates':{m:{'candidate':{'model':m}} for m in ('small','medium','large-v3','parakeet')}}
        def binding(path):
            if str(path)==controller.PROTOCOL:return {'schema':'asr-conditioning-protocol-v1','generic_candidates':list(controller.CANDIDATES)},{'path':controller.PROTOCOL,'sha256':'protocol'}
            if str(path)=='native-plan':return native,{'path':'native-plan','sha256':'x'}
            if str(path)=='prompts':return {'A':'Português A.','B':'Português B.'},{'path':'prompts','sha256':'y'}
            return json.loads(Path(path).read_text()),{'path':str(path),'sha256':controller.sha(path)}
        with patch.object(controller,'bound',side_effect=binding),patch.object(controller,'cohort_identity',return_value=self.cohort),\
             patch.object(controller,'read_jsonl',side_effect=lambda p:self.records if str(p)=='manifest' else self.rows),\
             patch.object(controller,'selected',return_value=self.records),\
             patch('ptdialect.english_batch_runtime.speech_snapshot',return_value='snapshot'),\
             patch('ptdialect.english_batch_runtime.native_snapshot',return_value='snapshot'):
            # Model metadata needed only to compare the pinned runtime snapshots.
            for path in paths:
                report=json.loads(Path(path).read_text());report['native'][0].update(model={},runtime={});write_json(path,report)
            with self.assertRaisesRegex(ValueError,'All five'):
                controller.prepare('manifest',paths,'native-plan',self.directory/'no-choice.json','prompts')
        self.assertFalse((self.directory/'no-choice.json').exists())

    def test_prompt_policy_abstention_uses_global_even_when_other_whisper(self):
        prompted=[dict(r,prediction='Whisper prompted',prompt='regional prompt') for r in self.rows]
        result=controller.prompt_policy_rows(self.rows,prompted,{'a':'A','b':None},{'A','B'})
        self.assertEqual(result[0]['prediction'],'Whisper prompted')
        self.assertEqual(result[1]['prediction'],'')
        self.assertTrue(result[1]['prompt_policy_fallback'])
        with self.assertRaises(ValueError):controller.prompt_policy_rows(self.rows,prompted,{'a':'A'},{'A','B'})

    def test_map_and_prompt_jobs_require_explicit_allocation_before_any_io(self):
        with patch.object(controller,'read_committed_json') as reader:
            with self.assertRaisesRegex(ValueError,'allocation'):
                controller.map_predictions('binding','private','evidence')
            with self.assertRaisesRegex(ValueError,'allocation'):
                controller.run_prompt('plan','map','predicted','output')
            reader.assert_not_called()

    def test_map_inputs_drop_references_and_apply_stored_temperature_and_threshold(self):
        artifact=dict(feature='mfcc',feature_revisions={},duration=10,labels=['A','B'],feature_width=2,
            estimator=type('Estimator',(),{'predict_proba':lambda self,x:np.array([[.7,.3]])})(),
            feature_override_helper_sha256=None,feature_versions={},feature_implementation_sha256='feature-sha',
            temperature={'T':2.},abstention_threshold={'threshold':.65})
        binding=dict(conditioning_plan={'path':'plan','sha256':'plan-sha'},source_pins={},
            canonical_manifest='canonical',canonical_manifest_sha256='canonical-sha',
            training_manifest='train',training_manifest_sha256='train-sha',selection={},detection_test_evidence={},
            detector_artifact='trusted.joblib',detector_artifact_sha256='artifact-sha')
        plan=dict(manifest='canonical',cohort={'evaluation_digest':'fixed-cohort'})
        observed=[]
        def build(records,*args):
            observed.extend(records);return np.zeros((2,2)),['a','b']
        def hashes(path):
            return {'plan':'plan-sha','canonical':'canonical-sha','train':'train-sha'}.get(str(path),'feature-sha')
        from ptdialect import features
        output=self.directory/'map.json';evidence=self.directory/'map-proof.json'
        with patch.object(controller,'read_committed_json',return_value=binding),\
             patch.object(controller,'validate_plan',return_value=plan),patch.object(controller,'source_pins',return_value={}),\
             patch.object(controller,'sha',side_effect=hashes),patch.object(controller,'verify_bound'),\
             patch.object(controller,'selected',return_value=self.records),patch.object(controller,'read_jsonl',return_value=self.records),\
             patch('ptdialect.inference.load_detector',return_value=(artifact,'artifact-sha')),\
             patch.object(features,'_versions',return_value={}),patch.object(features,'_audio',return_value=np.ones(160)),\
             patch('ptdialect.extended_features.build_features',side_effect=build):
            proof=controller.map_predictions('binding',output,evidence,allocated_model=True)
        self.assertTrue(all(set(r)=={'id','path','duration'} for r in observed))
        self.assertEqual(json.loads(output.read_text()),{'a':None,'b':None})
        self.assertEqual(proof['threshold'],.65)
        self.assertEqual(proof['abstentions'],2)
        self.assertEqual(proof['calibration']['status'],'stored_temperature_applied')

    def test_oracle_and_wrong_are_diagnostic_not_accepted_as_predicted_job(self):
        record=dict(status='completed',split='dev',condition='oracle',
                    plan={'path':'plan','sha256':'sha'},detector_map={'path':'map','sha256':'sha'},source_pins={})
        with patch.object(controller,'validate_plan',return_value={}),patch.object(controller,'checked_map',return_value=({},{})),\
             patch.object(controller,'read_committed_json',return_value=record),\
             patch.object(controller,'sha',return_value='sha'),patch.object(controller,'source_pins',return_value={}):
            with self.assertRaisesRegex(ValueError,'Only reference-blind'):
                controller.freeze_policy('plan','map','oracle-job','replay',self.directory/'invalid.json')
        self.assertFalse((self.directory/'invalid.json').exists())

    def test_qwen_public_completed_flag_cannot_replace_actual_metal_worker_proof(self):
        report=self.report('qwen3-asr-0.6b')
        identity={'model':'pinned'};guard={'exit_code':0,'reason':None}
        report.update(backend='mlx-qwen3-asr/metal',runtime_identity=identity,
            native_runs=[dict(status='completed',identity=identity,worker_guard=guard)],
            progress_counts={'requested_clips':2,'completed_clips':2})
        actual=dict(status='completed',identity=identity,worker_guard=guard,cached_clips=0,
            worker_progress={'status':'completed','metal_peak_allocated_bytes':0},
            predictions=[{'id':r['id'],'text':r['prediction']} for r in self.rows])
        write_json(self.directory/'batch/result.json',actual)
        with self.assertRaisesRegex(ValueError,'Metal worker proof'):
            controller.complete_generic(report,self.rows,self.cohort,self.records)

    def test_calibration_identity_binds_full_dev_order_and_groups_not_asr_subset(self):
        rows=[dict(r,split='dev',dataset='test',source_revision='x',recording_id=r['id'],
                   audio_sha256=r['id'],label_provenance='self report') for r in self.records]
        rows += [dict(rows[0],id='long-dev',duration=12)]
        identity=controller.calibration_cohort(rows,['A','B'])
        self.assertEqual(identity['clips'],3)
        self.assertEqual(identity['ordered_id_digest'],digest(['a','b','long-dev']))
        reordered=controller.calibration_cohort(list(reversed(rows)),['A','B'])
        self.assertNotEqual(identity['ordered_id_digest'],reordered['ordered_id_digest'])
        self.assertEqual(identity['speaker_set_digest'],reordered['speaker_set_digest'])

    def test_actual_shaped_producer_identity_binds_and_scope_or_id_tamper_still_rejects(self):
        from ptdialect.benchmark import benchmark_identity,balanced_subset
        from ptdialect.runner import labeled_pool_split
        rows=[dict(id=f'{split}-{label}',path=f'/private/{split}-{label}.wav',duration=4.,text='ola mundo',
                   label=label,speaker_id=f'{split}-{label}',recording_id=f'{split}-{label}',split=split,
                   dataset='synthetic-fixture',source_revision='fixture',audio_sha256=f'{split}-{label}',
                   label_provenance='synthetic control') for split in ('train','dev','test') for label in ('A','B')]
        manifest=self.directory/'canonical.jsonl';write_jsonl(manifest,rows)
        plan_path=self.directory/'plan.json';write_json(plan_path,{'synthetic':True})
        freeze=dict(validation_winner='D01',finalists=['D01'],benchmark_identity=benchmark_identity(rows),
                    test_recipe={'labeled_fraction':1.,'maximum_per_label_train':10000})
        train=balanced_subset([r for r in rows if r['split']=='train'],10000,seed=42)
        labeled,_=labeled_pool_split(train,1.,42)
        dev=[r for r in rows if r['split']=='dev']
        producer=dict(ordered_id_digest=digest([r['id'] for r in dev]),
            ordered_speaker_digest=digest([r['speaker_id'] for r in dev]),
            speaker_set_digest=digest(sorted({r['speaker_id'] for r in dev})),clips=2,speakers=2,
            benchmark_identity=benchmark_identity(rows),split='dev',
            scope='All eligible development rows; no test labels fit calibration')
        base=dict(labels=['A','B'],duration=10,training_digest=digest([r['id'] for r in labeled]),
            code_commit='synthetic-fixture',feature='mfcc',temperature={'T':1.,'clips':2,'speakers':2},
            abstention_threshold={'threshold':1.01})
        plan={'cohort':controller.cohort_identity(manifest)}
        for case in ('producer','scope-tamper','id-tamper','missing-scope'):
            calibration=dict(producer)
            if case=='scope-tamper':calibration['scope']='altered scope'
            elif case=='id-tamper':calibration['ordered_id_digest']='altered cohort digest'
            elif case=='missing-scope':calibration.pop('scope')
            artifact=dict(base,calibration_identity=calibration)
            report=dict(base,calibration_identity=calibration,status='completed',evaluation_split='test',
                seed=42,condition_seconds=10,method_id='D01',labeled_fraction=1.,selection_freeze=freeze,
                benchmark_identity=freeze['benchmark_identity'],model_artifact='trusted-local-fixture.joblib',
                model_artifact_sha256='fixture-artifact-sha')
            def bound(path):
                return (freeze if path=='selection' else report),{'path':str(path),'sha256':'fixture'}
            output=self.directory/(case+'.json')
            with self.subTest(case=case),patch.object(controller,'validate_plan',return_value=plan),\
                 patch.object(controller,'bound',side_effect=bound),\
                 patch('ptdialect.inference.load_detector',return_value=(artifact,'fixture-artifact-sha')):
                if case=='producer':
                    value=controller.detector_binding(plan_path,'selection','report',manifest,manifest,output)
                    self.assertEqual(value['calibration_identity'],producer)
                else:
                    with self.assertRaisesRegex(ValueError,'exact stored canonical DEV calibration identity'):
                        controller.detector_binding(plan_path,'selection','report',manifest,manifest,output)
                    self.assertFalse(output.exists())

    def test_conditioned_prediction_metrics_and_runtime_cannot_be_fabricated_from_cpu(self):
        prompts={'A':'Português A.','B':'Português B.'};predictions={'a':'A','b':None}
        rows=[dict(r,prompt=prompts.get(predictions[r['id']])) for r in self.rows]
        write_jsonl(self.directory/'predictions.jsonl',rows)
        report=self.report();report.update(condition='predicted',private_output=str(self.directory),
            detector_prediction_map_digest=digest(predictions),prompt_map_digest=digest(prompts))
        plan=dict(prompt_model='small',prompts={},cohort=self.cohort,
            generic_evidence={'small':{'predictions':str(self.directory/'generic.jsonl')}},
            global_model='small',runtime={'small':{'candidate':{},'snapshot':'pinned'}})
        write_jsonl(self.directory/'generic.jsonl',self.rows)
        with patch.object(controller,'verify_bound',return_value=prompts),\
             patch('ptdialect.english_batch_runtime.native_snapshot',return_value='pinned'):
            report['native'][0]['metal_acceleration_claim']=False
            with self.assertRaisesRegex(ValueError,'Metal identity'):
                controller.verify_prompt_output(plan,report,predictions)


if __name__=='__main__':unittest.main()
