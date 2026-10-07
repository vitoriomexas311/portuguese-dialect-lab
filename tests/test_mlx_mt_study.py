"""Scoring controls use synthetic references; no audio/text model is loaded."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from ptdialect import mlx_mt_study as study


class StudyControls(unittest.TestCase):
    def test_full_or_sealed_path_is_rejected_before_open(self):
        plan={'kind':'development-only-native-translation-pilot', 'cohorts':{'covost-dev':{'manifest':'.artifacts/dev-only50.jsonl'}}}
        with patch.object(study,'read_committed_json',return_value=plan),patch.object(study,'read_jsonl') as read,patch.object(study,'sha') as sha:
            with self.assertRaisesRegex(ValueError,'custodian'):
                study.prepare_inputs('asr.json','.artifacts/sealed100.jsonl','plan.json')
            read.assert_not_called();sha.assert_not_called()

    def helper(self,translations,worker_metadata):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name); original=Path.cwd();os.chdir(root);self.addCleanup(os.chdir,original)
        source=[dict(id=str(i),prediction='machine source '+str(i),reference_en='GOLD ENGLISH',
                     reference_pt='GOLD PORTUGUESE',label='secret',speaker_id=str(i)) for i in range(50)]
        adapter=Mock(identity={'candidate':'pinned'},last_metadata=None)
        adapter.translate_batch.return_value={'translations':translations,'metadata':{'worker':worker_metadata}}
        factory=Mock(return_value=adapter)
        context=[patch.object(study,'prepare_inputs',return_value=({'run_id':'frozen-ASR'},source)),
                 patch.object(study,'sha',return_value='digest'),patch.object(study,'revision',return_value='code'),
                 patch.object(study,'score_predictions',return_value={'translation':{'chrf_plus_plus':0,'sacrebleu':0}})]
        for p in context:p.start();self.addCleanup(p.stop)
        return source,adapter,factory,study.score_predictions

    def test_only_machine_strings_cross_worker_boundary_and_bad_outputs_are_scored(self):
        output=['']+['bounded']*49
        source,adapter,factory,score=self.helper(output,{'status':'completed','expected':50,'completed':50,
                                   'reached_token_cap_count':1,'empty_generated_count':1,'empty_source_count':0})
        result=study.run('asr.json','dev50.jsonl','result.json',adapter_factory=factory)
        self.assertEqual(result['status'],'completed')
        adapter.translate_batch.assert_called_once_with([r['prediction'] for r in source])
        scored=score.call_args.args[0]
        self.assertEqual(len(scored),50);self.assertEqual(scored[0]['translation'],'')
        self.assertTrue(all(r['reference_en']=='GOLD ENGLISH' for r in scored))
        self.assertEqual(result['empty_translation_count'],1)
        adapter.close.assert_called_once()

    def test_short_worker_output_never_produces_corpus_metrics(self):
        _,_,factory,score=self.helper(['partial']*49,{'status':'completed','expected':50,'completed':49})
        result=study.run('asr.json','dev50.jsonl','result.json',adapter_factory=factory)
        self.assertEqual(result['status'],'failed');self.assertNotIn('translation_metrics',result)
        score.assert_not_called()

    def test_matching_wrong_worker_counts_also_cannot_score_as_full50(self):
        _,_,factory,score=self.helper(['partial']*50,{'status':'completed','expected':49,'completed':49})
        result=study.run('asr.json','dev50.jsonl','result.json',adapter_factory=factory)
        self.assertEqual(result['status'],'failed');score.assert_not_called()


if __name__=='__main__':unittest.main()
