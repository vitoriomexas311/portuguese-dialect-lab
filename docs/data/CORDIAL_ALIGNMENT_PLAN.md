# CORDIAL-SIN: a defensible route to Portuguese regional speech

Research and prototype plan, 2026-12-01. **No CORDIAL audio, model weights or alignment job were downloaded/run for this investigation.** The work inspected the already acquired original XML, public source documentation and software/model metadata. Counts below describe source annotations and candidate groups, not validated isolated speakers, usable audio durations or detector accuracy.

A two-group mainland experiment is plausible without weakening the 20-speaker requirement. Conservative Northern and Central-Southern cores have 79 and 89 active informant aliases within the same original ALEPG collection. Participant-plus-original-track grouping leaves 26 and 39 candidate connected components. Successful speaker-role isolation, listening QC and final usable-duration checks remain necessary before a primary benchmark can exist.

## What the source actually supplies

The [CLUL-linked corpus page](https://cordialsin.wordpress.com/corpus/) describes traditional dialectological informants and links the [original TEITOK downloads](https://corpora.ugr.es/synapse/index.php?action=downloads). Local inspection of `XML_corpus.zip` finds 2,058 XML excerpts; 2,057 parse successfully. One malformed file is already recorded in the source audit and is excluded, rather than silently repaired.

The parsed XML covers 42 locality codes and 333 locality-scoped informant aliases. Every alias has an annotated speaking turn somewhere in the corpus. The source's sampling description concerns locally raised/resident traditional dialect informants; the individual `role=informant` field alone is not proof of native-language competence or a verified real-world identity. Retain both the sampling provenance and individual uncertainty.

There are **49,193 annotated turns**: 27,603 match an informant identifier listed in the excerpt header; 21,590 use interviewer-role markers such as `INQ`. No turn has an unresolved role under that convention. These are role assignments, not globally resolved individual interviewer identities. A generic `INQ` marker can remain ambiguous when several interviewers are listed.

Turn attributes are exclusively `who` and `id`. Scanning all parsed element attributes finds no start/end/time/duration/synchronization coordinates. The XML supplies audio URLs and ordering, **not audio-aligned turn intervals**. A previously inspected supplied MP3 URL responds publicly without login, but no CORDIAL audio has been acquired in this campaign.

Relevant actual annotation structures include:

| Source structure | Observed occurrences | Consequence |
|---|---:|---|
| `seg type=overlap_beg` | 20,187 | Simultaneous speech must be handled explicitly |
| `seg type=overlap_end` | 20,186 | Global totals differ by one; never assume every span is well formed |
| `supplied reason=inaudible` | 7,177 | Reconstructed/uncertain text cannot become confidently timed speech automatically |
| `gap reason=inaudible` | 993 | Missing speech/text needs an uncertainty span |
| `supplied reason=broken` | 372 | Partial forms need explicit handling |
| `vocal` | 9,895 | Nonlexical vocal events are not ordinary orthographic tokens |
| `pause` | 8,924 | Pauses are source annotation, not measured timestamp intervals |

Turn and token counts do not establish the corresponding percentage of audio time. Interviewers may ask short questions while informants give long answers. No duration fraction is inferred from these counts.

## A linguistic grouping rather than administrative padding

Use the mainland distinction in Cintra's *Nova proposta de classificação dos dialectos galego-portugueses* (1971), specifically the phonologically motivated Northern versus Central-Southern division. The [original paper reprint](https://pgl.gal/wp-content/uploads/2010/02/Cintra_dialetos_galego-portugueses-d5f.pdf) gives its boundary description on reprint page 12, subdivisions on pages 13-15, and Map 2 on page 17. The map was rendered and visually inspected in this research pass.

The division is tied to phonological distinctions, particularly sibilants. It is not equivalent to modern districts or a latitude cutoff. One useful check against administrative guessing is **MST/Monsanto**: Cintra explicitly leaves Monsanto north of the macro-boundary despite its Castelo Branco district association. His distinctive Beira Baixa/Alto Alentejo vowel area can cross that macro-boundary, so a single universal strictly nested dialect tree would oversimplify the account.

The table below is a **proposed conservative crosswalk**, grounded in the paper's text/map and the corpus's supplied localities. It is not a new gold annotation or a claim that every utterance exhibits a diagnostic feature. `N` and `S` identify the two first-stage cores. `Review` means this pass defers the precise locality/boundary crosswalk; it does not assert that the locality is necessarily transitional. `Island` remains outside this mainland crosswalk. No deferred site is assigned by administrative district merely to increase a class count.

| Code | Supplied locality/community | Excerpts | Active informant aliases | First-stage assignment |
|---|---|---:|---:|---|
| AAL | Castelo de Vide/Porto da Espada/São Salvador da Aramenha/Sapeira/Alpalhão/Nisa | 97 | 14 | S |
| AJT | Aljustrel | 33 | 3 | S |
| ALC | Alcochete | 47 | 2 | S |
| ALV | Alvor | 51 | 7 | S |
| CBV | Cabeço de Vide | 74 | 3 | S |
| CDR | Cedros, Horta | 61 | 3 | Island: Azores |
| CLC | Câmara de Lobos/Caniçal | 35 | 9 | Island: Madeira archipelago |
| CLH | Calheta/Ribeira Seca | 41 | 2 | Island: Azores |
| COV | Covo | 40 | 6 | Review |
| CPT | Carrapatelo | 54 | 1 | S |
| CRV | Vila do Corvo | 79 | 8 | Island: Azores |
| CTL | Castro Laboreiro | 49 | 7 | N |
| EXB | Enxara do Bispo | 47 | 4 | S |
| FIG | Figueiró da Serra | 37 | 9 | Review |
| FIS | Fiscal | 36 | 8 | N |
| FLF | Fajãzinha | 77 | 5 | Island: Azores |
| GIA | Gião | 36 | 3 | N |
| GRC | Graciosa/Carapacho | 40 | 13 | Island: Azores |
| GRJ | Granjal | 70 | 13 | Review |
| LAR | Larinha | 36 | 10 | N |
| LUZ | Luzianes | 57 | 7 | S |
| LVR | Lavre | 36 | 4 | S |
| MIG | Ponta Garça | 59 | 9 | Island: Azores |
| MIN | Arcos de Valdevez/Bade/São Lourenço da Montaria | 37 | 11 | N |
| MLD | Melides | 53 | 14 | S |
| MST | Monsanto | 42 | 10 | N: explicitly located by Cintra's boundary account |
| MTM | Moita do Martinho | 32 | 6 | S |
| MTV | Montalvo | 64 | 5 | S |
| OUT | Outeiro | 58 | 15 | N |
| PAL | Porches/Alte | 39 | 5 | S |
| PFT | Perafita | 42 | 8 | N |
| PIC | Bandeiras/Cais do Pico | 35 | 15 | Island: Azores |
| PST | Camacha/Tanque, Porto Santo | 26 | 6 | Island: Madeira archipelago |
| PVC | Porto de Vacas | 29 | 8 | Review |
| SRP | Serpa | 35 | 1 | S |
| STA | Santo André | 39 | 7 | N |
| STE | Santo Espírito/Pedras de São Pedro | 46 | 8 | Island: Azores |
| STJ | Santa Justa | 72 | 14 | S |
| TRC | Fontinhas | 70 | 14 | Island: Azores |
| UNS | Unhais da Serra | 49 | 13 | Review |
| VPA | Vila Praia de Âncora | 57 | 14 | N |
| VPC | Vila Pouca do Campo | 40 | 9 | Review |

Before promotion, freeze this crosswalk with its cited rationale and resolve any locality ambiguity. Changes require a new benchmark version. The six deferred sites contain 58 aliases. The nine Azorean codes contain 77 aliases in aggregate, while the two Madeira-archipelago codes contain 15; those totals do not establish one homogeneous island dialect or nine individually eligible island classes. A separate insular classification and enough independent speakers per target would be needed.

## Counts after conservative grouping

Keys are metadata proxies: informants are grouped by locality plus supplied alias identifier, never by inferred voice identity. All 333 such aliases have annotated speech. For a recording key, use the original recording-reference text before its `Intervalo` field, with whitespace/case normalization and a locality namespace. That field is present with an interval separator in all 2,057 parsed excerpts. Its semantics still require source-format spot checks before a final split.

Join participants who co-occur in an excerpt and then join all participants sharing that original recording-track key. Do this before segmentation. The source-reference grouping can reduce apparent independence beyond participant cooccurrence alone.

| Candidate scope | Localities | Excerpts | Active alias keys | Informant-cooccurrence components | Participant-plus-track components |
|---|---:|---:|---:|---:|---:|
| N core, all original projects | 10 | 432 | 93 | 42 | 29 |
| S core, all original projects | 15 | 791 | 90 | 49 | 40 |
| N core, **ALEPG only** | 9 | 375 | 79 | 38 | 26 |
| S core, **ALEPG only** | 15 | 771 | 89 | 48 | 39 |

Use **ALEPG only** for the first candidate benchmark. This excludes ALLP's VPA excerpts and PAL's BA excerpts, reducing perfect original-project-to-class confounding. It does not remove all microphone, locality, year or collection-team effects. N-core recording years range from 1980 to 1996; S-core years range from 1974 to 1995. Report these distributions and use held-out localities, rather than claiming source uniformity.

The metadata supports enough candidate groups for two classes without lowering the threshold. It does not yet prove at least 20 usable isolated voices or ten clean audio minutes per class. Alignment/QC may remove groups; if the final thresholds fail, the result stays exploratory.

### Why interviewer isolation is necessary

There are 13 distinct supplied interviewer identifiers in the available metadata. Five are shared between the proposed N and S cores. Including available interviewer keys in the whole-corpus cooccurrence graph produces only five connected components, with **336 of 346 nodes in the largest**. In addition, 262 excerpts list at least one interviewer without a usable global key; this uncertainty cannot establish independence.

Even within the cores, including interviewer metadata collapses N to two components and S to five. Randomly partitioned full excerpts would therefore expose shared collector voices and recording contexts. The proposed post-isolation counts above intentionally concern informant/source groups; they become useful only after interviewer audio and uncertain overlaps are excluded. No claim of clean speaker-independent full-excerpt classification is justified.

## Alignment approaches and compatibility

All options below align the **supplied human transcript**. They do not create dialect ground truth. No option has been run on CORDIAL, and no ranking by measured quality is available yet.

| Approach | Audited evidence | Practical choice/limitation |
|---|---|---|
| Portuguese CTC + `ctc-segmentation` | [Official package](https://github.com/lumaku/ctc-segmentation), Apache-2.0; current package 1.7.5; supports CTC-emission alignment with supplied utterance lists | **First prototype.** Use explicit TEI turn order and retain speaker-role/token provenance. Long excerpts require bounded acoustic windows and correct frame-offset stitching. Cython/native build compatibility still needs an isolated dependency probe. |
| WhisperX alignment-only | [Official source](https://github.com/m-bain/whisperX), BSD-2-Clause; default Portuguese aligner maps to the public Portuguese XLSR checkpoint | Useful comparator/implementation reference. Avoid ASR regeneration and diarization. Current project dependencies pin torch approximately 2.8 and include a larger stack, so install only in a separate environment. Missing/imputed timestamps must remain marked as uncertain. |
| Montreal Forced Aligner | [Portuguese acoustic models](https://mfa-models.readthedocs.io/en/latest/acoustic/Portuguese/index.html) and [Portugal dictionary](https://mfa-models.readthedocs.io/en/latest/dictionary/Portuguese/Portuguese%20%28Portugal%29%20MFA%20dictionary%20v2_0_0a.html), CC BY 4.0 | Independent phoneme/lexicon alignment comparator. Use Portuguese MFA acoustic v2.0.0a with Portugal dictionary v2.0.0a. Dialect reductions, truncated words and OOV forms require review; a prestige lexicon must not silently rewrite the speech. [Official installation](https://montreal-forced-aligner.readthedocs.io/en/latest/installation.html) uses an isolated Conda environment; native Apple Silicon dependency resolution is not yet tested here. |
| MMS forced-alignment bundle | [Official `MMS_FA` documentation](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.MMS_FA.html), model CC-BY-NC 4.0 | Optional multilingual comparator, with separate model-use conditions and text/token conventions. Do not assume a matching TorchAudio build is already installed. |

The first Portuguese checkpoint is [`jonatasgrosman/wav2vec2-large-xlsr-53-portuguese`](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-portuguese), pinned to revision `634ac655299bcdc46c83bc01da9bab52d2987e4f`. Its public card declares Apache-2.0 and no access gate. Public metadata reports a 1,262,122,456-byte weight file, 24 layers, 46 CTC symbols, and 16 kHz input. Its vocabulary includes Portuguese diacritics and a word-boundary symbol. The convolutional stride gives a nominal 20 ms emission step; that is a model time grid, not measured boundary accuracy.

The observed campaign environment has torch **2.15.0** and transformers **4.57.6**, with no installed WhisperX, TorchAudio or `ctc-segmentation`. Do not downgrade or replace that environment during frozen experiments. Use a separately locked alignment environment and record its source/model revisions. Audited source snapshots: `ctc-segmentation` `e9215bfdd4de6c05023596c8a861089f7afbdbd6`; WhisperX `8d8e43bf3698dd1df4b011c0f1a8dd1d468ae365`.

A compatibility trap deserves an explicit correction: some TorchAudio tutorials still warn that `forced_align` would disappear in 2.9. The [maintainers' official January 2026 update](https://github.com/pytorch/audio/issues/3902) states that it was preserved after feedback. Do not repeat the obsolete removal prediction as a current fact. Version/wheel compatibility remains a real probe requirement, especially against the campaign's newer torch version.

## Proposed prototype after separate resource allocation

This is a specification for future work, **not authorization already exercised or completed validation**.

1. **Freeze metadata and permissions.** Retain the current source XML and its checksum locally; adopt the N/S crosswalk only with recorded review. Use ALEPG-only excerpts and participant-plus-track grouping. Preserve deferred sites and the malformed XML exclusion.
2. **Select a small pilot before model output.** Target eight excerpts, one each from CTL, FIS, LAR, MST, AJT, ALC, MLD and STJ. Choose source excerpts deterministically using metadata, prioritizing well-formed role/overlap annotation. Cap the pilot at 12 audio minutes and 128 MB of source downloads; no more than two minutes per excerpt. If eligible source durations prevent that exact selection, record a revised selection before alignment rather than silently substituting after scores.
3. **Prepare conservative transcript/role mappings.** Reconstruct the project's conservative spoken transcription, not its normalized syntactic edition. Preserve source utterance/token IDs, speaker role, partial forms, repetitions and uncertainty markers. Validate reconstruction against the source's conservative text export. Nested token alternatives must not be duplicated. Do not feed `INF`/`INQ` labels, headers or location names from metadata into the acoustic model.
4. **Run a bounded Portuguese CTC prototype.** Resample working copies to 16 kHz mono, retain originals and offsets, use CPU float32, batch size one and four CPU threads. Compute emissions in at-most-30-second windows with a one-second context overlap; retain a deterministic nonduplicated center-frame partition and explicit global offsets. Align ordered supplied turn text with `ctc-segmentation` 1.7.5. Lowercase/Unicode-NFC and tokenizer-compatible punctuation handling must preserve a reversible source-token mapping; do not strip Portuguese diacritics or fabricate OOV words.
5. **Preserve uncertainty.** Reject malformed overlap spans and candidate turns intersecting overlap, inaudible/broken material or unaligned text. No interpolated timestamp is accepted as a confidently measured word/turn boundary. Alignment API completion does not establish that a voice is an informant. Retain rejected counts and reasons by region/locality without exposing speakers.
6. **Extract candidate informant-only intervals.** Map aligned source tokens back to explicit informant turns. Use word boundaries and a 0.20-second exclusion margin next to uncertain/interviewer boundaries. Retain only complete, confidently timed words inside the final interval; never relabel a truncated reference as verbatim. Produce 3-10-second candidate clips, with absolute source offsets and no interviewer/overlap spans. Preserve original reference forms separately from aligner-normalized text.
7. **Perform listening QC before promotion.** Review at least 40 retained pilot clips, with one second of context on each side, by a Portuguese-proficient reviewer. Check role purity, turn boundaries, overlap and whether supplied text corresponds to retained speech. Review all pilot clips if fewer than 40 survive. Reviewer availability is not established; without it, the result remains an automated candidate alignment. Do not represent an agent's automatic checks as completed human review or contact external reviewers without authorization.
8. **Expand only after the pilot passes.** Aim for at least 20 conservative participant/source groups per class, including at least five development and five test groups, at least ten usable minutes per class, and multiple localities per split. Prefer at least two development and two test localities per class where counts permit. Assign an entire locality/source component to one partition before clipping; reserve the test set before detector selection. If alignment losses break the original gate, retain exploratory status.

### Proposed acceptance criteria

These are design thresholds, not observed results:

- No protected benchmark, original audio, source transcript or production service changes; all source/model access public and unauthenticated.
- Every retained clip has a source audio checksum, original excerpt/recording key, alias-group key, explicit informant role, source token IDs, absolute start/end offsets, aligner revision and QC status.
- All timestamps are finite, monotonic and inside actual header duration. At least 95% of a retained turn's alignable lexical tokens have genuine model-backed timing; no required boundary relies on interpolation or unknown tokens.
- For the manually reviewed pilot, **zero observed interviewer contamination or unresolved overlap** among retained clips. Reject/revise on any such example; report the sample size and uncertainty rather than claiming a universally zero contamination rate.
- Against manually marked pilot turn boundaries: median absolute error at most 0.10 seconds and at least 90% within 0.20 seconds; no retained known error above 0.50 seconds. Report region-specific failures, not only a pooled average.
- Record peak memory and real-time factor. Proposed allocation is one serialized CPU job, peak RSS below 8 GiB and a two-hour pilot budget. Probe the first 30 seconds before expanding; stop and report a resource failure if it exhausts the allocation. The 1.26 GB model size is not a measured peak-memory or throughput claim.
- Before any primary detector run: the unchanged minimum of 20 independent qualifying speaker/group proxies, five dev/five test groups, ten clean minutes per class and zero within-benchmark participant/source-track/clip overlap. Record recording-year, locality, role-isolation rejection and original-project distributions.

A second allocated experiment can compare MFA on the same fixed pilot. If CTC fails on reductions/OOVs, record that failure first; do not silently change aligners and retain an earlier success label. Whitening away accents or forcing dictionary pronunciations to obtain cleaner timestamps would bias the later dialect task.

## Permission and delivery boundary

The source XML explicitly carries CC BY-NC-ND 4.0. [The license's section 2(a)(1)(B)](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en) permits noncommercial creation/reproduction of adapted material while restricting sharing. This supports the proposed private local research track; it is not an unrestricted commercial-use or redistribution finding.

Keep original speech, aligned/cropped audio, conservative transcripts, detailed participant references, alignments and corpus-derived weights local. Publish aggregate counts, code, processing descriptions, attribution and limitations only; separately review any proposed later artifact distribution. Do not label corpus-derived weights MIT merely because repository code has a permissive license.

This route could add a genuine **within-Portugal regional benchmark** using a cited phonological classification. It would still cover two broad mainland groups, not every Portuguese dialect, all island varieties or the entire worldwide inventory. Further subdivision requires its own justified mapping, enough independently grouped speakers and the same alignment/QC standard.
