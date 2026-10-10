import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from ptdialect import selected_asr_policy_runtime as policy


class PolicyRuntimeControls(unittest.TestCase):
    def context(self,kind='predicted_prompt'):
        return dict(policy={'selected_policy':kind},plan=dict(global_model='small',prompt_model='medium',
            prompts={},routes={'A':'medium','B':'small'},runtime={
                m:{'candidate':{'model':m,'backend':'whisper.cpp','beam_size':5},'snapshot':m+'-pin'} for m in ('small','medium')}))

    def rows(self):
        return [dict(id=name,path='/private/'+name+'.wav',duration=4,audio_sha256=name,
                     label='MUST NOT CROSS',text='gold PT',english='gold EN',speaker_id='private') for name in ('a','b','c')]

    def test_allocation_gate_precedes_any_policy_or_audio_access(self):
        with patch.object(policy,'snapshot') as snapshot:
            with self.assertRaisesRegex(ValueError,'allocation'):policy.transcribe_batch([],None,None,None)
            snapshot.assert_not_called()

    def test_grouping_uses_actual_decisions_and_global_unknown_fallback(self):
        clean=policy.clean_audio(self.rows());context=self.context()
        with patch.object(policy.controller,'verify_bound',return_value={'A':'hint A','B':'hint B'}):
            groups=policy.groups_for(clean,context,{'a':'A','b':None,'c':'unsupported'})
        self.assertEqual(set(groups),{('medium','hint A'),('small',None)})
        self.assertEqual([r['id'] for r in groups['small',None]],['b','c'])
        self.assertTrue(all(not {'label','text','english','speaker_id'}&set(r) for r in clean))

    def test_reference_free_groups_execute_serially_and_preserve_empty_and_original_order(self):
        records=self.rows();context=self.context();observed=[];active=0
        def native(paths,directory,**kwargs):
            nonlocal active
            self.assertEqual(active,0);active+=1;observed.append(('native',paths,kwargs['prompt']))
            name=Path(paths[0]).stem;active-=1
            return {'predictions':[dict(audio_sha256=name,text='text '+name)]}
        def generic(rows,*args):
            nonlocal active
            self.assertEqual(active,0);active+=1;observed.append(('generic',rows,None))
            self.assertTrue(all(not {'label','text','english','speaker_id'}&set(r) for r in rows))
            active-=1;return [''],{'status':'completed'}
        with tempfile.TemporaryDirectory() as temporary,patch.object(policy,'snapshot',return_value={'policy_sha256':'pinned'}),\
             patch.object(policy,'resolve',return_value=context),\
             patch.object(policy,'detector_decisions',return_value=({'a':'A','b':None,'c':'B'},{'threshold':.8})),\
             patch.object(policy.controller,'verify_bound',return_value={'A':'hint A','B':'hint B'}),\
             patch.object(policy.batch,'speech_batch',side_effect=generic),patch.object(policy.batch,'_native_check'),\
             patch('ptdialect.cpp_runtime.transcribe_batch',side_effect=native):
            texts,proof=policy.transcribe_batch(records,'policy',{'policy_sha256':'pinned'},Path(temporary)/'new',allocated_model=True)
        self.assertEqual(texts,['text a','','text c']);self.assertEqual(active,0)
        self.assertEqual(proof['empty_hypotheses'],1);self.assertEqual(proof['group_count'],3)
        self.assertTrue(proof['actual_conditional_decoding']);self.assertEqual(len(observed),3)

    def test_policy_drift_rejects_before_detector_or_speech_load(self):
        with patch.object(policy,'snapshot',return_value={'changed':True}),patch.object(policy,'resolve') as resolve:
            with self.assertRaisesRegex(ValueError,'snapshot'):
                policy.transcribe_batch(self.rows(),'policy',{'frozen':True},'unused',allocated_model=True)
            resolve.assert_not_called()

    def test_oversize_or_segmented_audio_cannot_be_silently_truncated(self):
        for row in (dict(id='a',path='a',duration=10.1),dict(id='a',path='a',duration=4,start=1)):
            with self.subTest(row=row),self.assertRaises(ValueError):policy.clean_audio([row])


if __name__=='__main__':unittest.main()
