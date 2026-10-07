# Larger encoder follow-up

After all thirty primary configurations and the passed two-training-clip resource
pilot, evaluate D11 with the immutable Whisper-medium checkpoint on the original
fine and national development screens, in that order. Keep seed42, ten-second
audio, 150 training clips per label, 80% labeled contributor groups and fifty
development clips per label. This changes one checkpoint, not the method count.

The CPU-only serial controller uses four Torch threads and one BLAS thread,
offline staged assets, a one-hour process-group watchdog and a sampled 10GiB RSS
guard for each job. It records owned incomplete artifacts and stops on failure.
The two-clip row-count forecast was approximately41 minutes for the fine screen;
this is a planning estimate, not a deployment latency measurement. No test audio
is accessed. Run `python -m ptdialect.medium_screening --allocation-tag TAG` only
under the coordinator's exclusive speech-model allocation.

Before seeing either medium score, prescribe one further cache-only follow-up:
three-fold stratified contributor-group cross-validation within the labeled
training subset chooses C from .001, .01, .1, 1 and10. Scalers fit inside each
fold. Only the chosen C receives one matched outer-development measurement;
there is no development-driven C grid or method-count increase. Run
`python -m ptdialect.medium_tuning` only after both screens complete. All
encoder constructors, waveform extraction and MLX worker calls are prohibited.
Read-only cache access bypasses only the operational model lease inside those
denial guards; missing vectors fail rather than being recomputed.
