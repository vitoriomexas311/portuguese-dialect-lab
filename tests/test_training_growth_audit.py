"""Literal publisher-key and candidate-cap controls; no audio/decoder model."""
import unittest
from ptdialect.training_growth_audit import account_keys,canonical_mapping,choose_candidates,CATEGORIES


class TrainingGrowthTests(unittest.TestCase):
    @staticmethod
    def row(account,clipid,audio):
        return {'dataset':'common-voice-22-pt','speaker_id':'commonvoice:'+account,'recording_id':'commonvoice:'+account,
                'id':f'commonvoice:common_voice_pt_{clipid}','actual_audio_sha256':audio}

    def test_known_publisher_prefixes_link_accounts_but_not_unrelated_datasets(self):
        key='a'*128;row=self.row(key,1,'h')
        self.assertIn('publisher-client:'+key,account_keys(row))
        old={**row,'dataset':'common-voice-17-pt','speaker_id':'commonvoice17:'+key,'recording_id':'commonvoice17:'+key}
        self.assertTrue(account_keys(row)&account_keys(old))
        unrelated={**row,'dataset':'voxforge-pt','speaker_id':'voxforge:'+key,'recording_id':'voxforge:'+key}
        self.assertNotIn('publisher-client:'+key,account_keys(unrelated))

    def test_reject_entire_account_deduplicate_hash_and_cap20(self):
        a,b='a'*128,'b'*128
        rows=[self.row(a,i,str(i)) for i in range(25)]+[self.row(a,30,'0')]+[self.row(b,40,'b')]
        selected=choose_candidates(rows,{b:{'protected'}},20)
        self.assertEqual(len(selected),20)
        self.assertEqual(len({row['actual_audio_sha256'] for row in selected}),20)
        self.assertTrue(all(row['speaker_id'].endswith(a) for row in selected))
        self.assertEqual(selected,choose_candidates(list(reversed(rows)),{b:{'protected'}},20))

    def test_mapping_disallows_overlap_and_has_only_existing_five_targets(self):
        config={'classes':{category:{'descriptions':[category]} for category in CATEGORIES}}
        exact=canonical_mapping(config);self.assertEqual(set(exact.values()),set(CATEGORIES.values()))
        keys=list(CATEGORIES);config['classes'][keys[1]]['descriptions']=[keys[0]]
        with self.assertRaisesRegex(ValueError,'Conflicting'):canonical_mapping(config)


if __name__=='__main__':unittest.main()
