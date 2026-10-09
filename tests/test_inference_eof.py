"""Actual decoder EOF controls independent of an advertised MP3 frame total."""
import unittest
from unittest.mock import patch
import numpy as np
from ptdialect.inference import iter_audio_chunks


class Stream:
    samplerate=48000
    def __init__(self,empty=False):self.calls=0;self.empty=empty
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def __len__(self):return 373518
    def tell(self):return 373248 if self.calls else 0
    def read(self,**kwargs):
        self.calls+=1
        if self.calls>2:raise AssertionError('Repeated read after decoder EOF')
        return np.ones((373248,1),np.float32) if self.calls==1 and not self.empty else np.empty((0,1),np.float32)


class InferenceEOFControls(unittest.TestCase):
    def test_advertised_padding_never_becomes_an_empty_resample_or_chunk(self):
        stream=Stream();observed=[]
        def resample(samples,**kwargs):
            self.assertGreater(len(samples),0);observed.append(len(samples))
            return np.ones(124416,np.float32)
        with patch('soundfile.SoundFile',return_value=stream),patch('librosa.resample',side_effect=resample):
            chunks=list(iter_audio_chunks('synthetic-padded-mp3'))
        self.assertEqual(stream.calls,2);self.assertEqual(observed,[373248])
        self.assertEqual([(s,e,len(y)) for s,e,y in chunks],[(0,7.776,124416)])

    def test_nonempty_header_with_no_decoded_frames_is_an_error(self):
        stream=Stream(empty=True)
        with patch('soundfile.SoundFile',return_value=stream),patch('librosa.resample',side_effect=AssertionError('empty resample forbidden')):
            with self.assertRaisesRegex(ValueError,'no decoded frames'):list(iter_audio_chunks('synthetic-empty-decoder'))
        self.assertEqual(stream.calls,1)
