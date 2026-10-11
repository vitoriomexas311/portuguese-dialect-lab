import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from ptdialect import english_recipe_factory as factory
from ptdialect.io import write_json


class EnglishFactoryControls(unittest.TestCase):
    def test_metadata_mt_pin_constructor_closes_and_direct_uses_best_national_whisper(self):
        adapter=Mock(identity={'metadata':'only'})
        plan={'prompt_model':'medium','runtime':{'medium':{'candidate':{'backend':'whisper.cpp','model':'medium'}}}}
        with patch('ptdialect.mlx_mt.MLXTranslationAdapter',return_value=adapter),\
             patch('ptdialect.selected_runtime.mt_pins',return_value={'typed':'pins'}):
            specs=factory.mechanisms(plan)
        adapter.close.assert_called_once();adapter.translate.assert_not_called()
        self.assertEqual(specs['direct']['candidate']['model'],'medium')
        self.assertEqual(specs['direct']['candidate']['task'],'translate')
        self.assertEqual(specs['mlx']['pins'],{'typed':'pins'})

    def test_regional_plan_is_rejected_before_mt_metadata_adapter(self):
        with patch.object(factory.controller,'validate_plan',return_value={'cohort':{'evaluation_digest':'regional'},'wrong_label_order':['regional']}),\
             patch.object(factory,'mechanisms') as metadata:
            with self.assertRaisesRegex(ValueError,'NATIONAL'):factory.national_plan('regional')
            metadata.assert_not_called()

    def test_factory_dispatches_generic_to_existing_seal_and_conditional_to_additive_bridge(self):
        with tempfile.TemporaryDirectory() as directory:
            previous=Path.cwd();os.chdir(directory)
            try:
                Path('plan.json').write_text('{}');Path('policy.json').write_text('{}');Path('specs').mkdir()
                specs={name:{'type':name} for name in factory.NAMES}
                for name,value in specs.items():write_json(Path('specs')/(name+'.json'),value)
                plan={'global_model':'global','runtime':{'global':{'candidate':{'model':'global'}}}}
                audit=dict(schema='national-english-spec-preparation-v1',source_sha256=factory.sha(factory.__file__),
                    asr_plan=factory.conditional.binding('plan.json'),english_protocol={'path':'protocol'},
                    mechanism_files={name:factory.conditional.binding(Path('specs')/(name+'.json')) for name in factory.NAMES},
                    english_snapshots={name:'snapshot' for name in factory.NAMES})
                Path('specs/preparation.json').write_text('{}')
                def read(item):return specs[Path(item['path']).stem] if item['path']!='protocol' else {}
                def conditional(policy,spec,path):write_json(path,{'conditional':True})
                for kind in ('generic','predicted_prompt'):
                    context={'policy':{'selected_policy':kind,'plan':factory.conditional.binding('plan.json')}}
                    with patch.object(factory,'national_plan',return_value=plan),patch.object(factory,'read_committed_json',return_value=audit),\
                         patch.object(factory.conditional,'read_bound',side_effect=read),patch.object(factory,'mechanisms',return_value=specs),\
                         patch.object(factory.batch,'english_snapshot',return_value='snapshot'),\
                         patch.object(factory.batch,'canonical_recipe',side_effect=lambda value:value),\
                         patch.object(factory.speech,'resolve',return_value=context),patch.object(factory,'revision',return_value='fixture'),\
                         patch.object(factory.conditional,'prepare_english_recipe',side_effect=conditional) as bridge:
                        result=factory.prepare_recipes('plan.json','policy.json','specs',kind)
                    self.assertEqual(result['runner'],'ptdialect.sealed_english' if kind=='generic' else 'ptdialect.policy_evaluation')
                    self.assertEqual(bridge.call_count,0 if kind=='generic' else 3)
                    self.assertFalse(result['model_run'])
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
