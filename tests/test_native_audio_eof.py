"""SoundFile EOF must be governed by returned frames, never advertised length/tell."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

import numpy as np
import soundfile as sf
from ptdialect.cpp_runtime import _prepare_audio


class DecodedEOFControls(unittest.TestCase):
    def reader(self,blocks,rate=48000,advertised=373518):
        class Reader:
            samplerate=rate
            calls=0
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __len__(self):return advertised
            def tell(self):raise AssertionError('tell is not an EOF condition')
            def read(self,**kwargs):
                self.calls+=1
                if self.calls>len(blocks):raise AssertionError('Read continued after decoded EOF')
                return blocks[self.calls-1]
        return Reader()

    def test_advertised_tail_and_stalled_tell_never_resample_empty_or_loop(self):
        reader=self.reader([np.ones((373248,2),np.float32),np.empty((0,2),np.float32)])
        writer=Mock();writer.__enter__=Mock(return_value=writer);writer.__exit__=Mock(return_value=False)
        with patch.object(sf,'SoundFile',side_effect=[reader,writer]), \
             patch('librosa.resample',side_effect=lambda y,**kwargs:y) as resample:
            seconds=_prepare_audio(Path('fixture.mp3'),Path('working.wav'))
        self.assertEqual(reader.calls,2);resample.assert_called_once()
        self.assertGreater(len(resample.call_args.args[0]),0)
        self.assertEqual(seconds,373248/48000)
        writer.write.assert_called_once()

    def test_no_decoded_frames_fails_even_if_header_advertises_frames(self):
        reader=self.reader([np.empty((0,1),np.float32)],advertised=10)
        writer=Mock();writer.__enter__=Mock(return_value=writer);writer.__exit__=Mock(return_value=False)
        with patch.object(sf,'SoundFile',side_effect=[reader,writer]),patch('librosa.resample') as resample:
            with self.assertRaisesRegex(ValueError,'Empty decoded'):
                _prepare_audio(Path('empty.mp3'),Path('working.wav'))
        resample.assert_not_called();writer.write.assert_not_called()

    def test_multiple_decoded_blocks_define_actual_duration(self):
        reader=self.reader([np.ones((10,1),np.float32),np.ones((7,1),np.float32),np.empty((0,1),np.float32)],rate=16000,advertised=20)
        writer=Mock();writer.__enter__=Mock(return_value=writer);writer.__exit__=Mock(return_value=False)
        with patch.object(sf,'SoundFile',side_effect=[reader,writer]),patch('librosa.resample') as resample:
            self.assertEqual(_prepare_audio(Path('fixture.wav'),Path('working.wav')),17/16000)
        resample.assert_not_called();self.assertEqual(writer.write.call_count,2)

    def test_pcm16_wav_roundtrip_remains_sample_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,destination=[Path(tmp)/name for name in ('input.wav','output.wav')]
            integers=np.arange(-2000,2000,dtype=np.int16)
            sf.write(source,integers,16000,subtype='PCM_16')
            duration=_prepare_audio(source,destination)
            decoded,rate=sf.read(destination,dtype='int16')
            self.assertEqual(rate,16000);self.assertEqual(duration,len(integers)/16000)
            np.testing.assert_array_equal(decoded,integers)


if __name__=='__main__':unittest.main()
