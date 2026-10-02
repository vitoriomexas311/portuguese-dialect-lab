# Regional coverage expansion: evidence and remaining work

This campaign's main scientific objective is regional dialect detection. Broad national-variety detection is a useful baseline; it cannot fulfill worldwide regional coverage. Acquisition has therefore prepared both regional and national pools and continues to distinguish supported experiments from the 30-target research inventory.

## Common Voice 22: a separate expanded regional experiment

The publicly accessible [historical release-22 mirror](https://huggingface.co/datasets/fsicoli/common_voice_22_0) is pinned to `ae911de250fe9375d08e2daa2105b671d659d446`. Its public API reports creation on 2025-06-27 and last modification on 2025-08-11, predating the October 2025 MDC distribution change. Its card declares CC0 and identifies it as an unofficial conversion. The historical primary-source basis in [COMMON_VOICE_HISTORICAL_BASIS.md](COMMON_VOICE_HISTORICAL_BASIS.md) applies to this pre-change release; this does not imply publisher endorsement of the mirror.

The [official release-22 statistics](https://github.com/common-voice/cv-dataset/blob/main/datasets/scripted-speech/cv-corpus-22.0-2025-06-20.json) list 159,315 validated Portuguese clips, exactly matching the downloaded validated metadata. This mirror does **not** publish the full validated audio. Its available audio corresponds to the official train/development/test subsets, whose metadata union contains 42,204 unique clips. Only those three public audio archives are acquired: 1,265,429,504 bytes in total. Fresh contributor-grouped research partitions are required; results must not be presented as the publisher's official ASR test benchmark.

Exact regional mapping is versioned in `configs/taxonomy.cv22-mappings.json`. New entries are explicit regional self-descriptions or clear order permutations of already reviewed descriptions. They do not infer an accent from birthplace, user name, nationality, an ASR output or an administrative state mentioned elsewhere in a profile. Unspecified Paulista remains a broad state-associated self-report, separate from Paulistano and interior São Paulo.

| New pool | Contributors | Clips | Audio | Interpretation |
|---|---:|---:|---:|---|
| São Paulo state self-report | 24 | 239 | 19.7 min | Candidate primary **broad regional category** |
| Southern Brazil self-report | 23 | 204 | 17.6 min | Candidate primary **broad regional category** |
| Carioca | 19 | 158 | 12.5 min | Exploratory |
| Mineiro | 17 | 94 | 7.3 min | Exploratory |
| Paulistano | 9 | 110 | 9.2 min | Exploratory |
| Interior São Paulo | 13 | 134 | 11.4 min | Exploratory |
| Nordestino | 18 | 173 | 14.2 min | Exploratory |

The broad categories satisfy initial 20-contributor and ten-minute prerequisites. The coordinator still validates actual speaker groups, partitions and audio quality. They are heterogeneous regional descriptions, not two newly discovered homogeneous dialects. No fine category reaches the primary speaker threshold. Source accounts are still unverified grouping proxies.

Keep the five-category and two-category pools separate: São Paulo state geographically contains the city and interior populations, so those labels cannot be treated as mutually exclusive dialect leaves in one flat classifier. Hierarchical outputs can retain regional parents while fine outputs remain uncertain.

All clips have supplied duration of at least three seconds, with at most 20 clips per contributor. The selected archives contain every requested clip. The acquisition worker ran no classifiers and inspected no model scores. Frozen Common Voice 17 experiments are unchanged.

### Related-release overlap

Release 22 contains many recordings and contributor accounts already present in release 17. It is an expanded **related-source** benchmark, not independent external validation. Account keys must be compared after removing their source-version namespace: the frozen release-17 manifests use `commonvoice17:<client_id>`, while release 22 uses `commonvoice:<client_id>`. Actual audio SHA-256 values also expose repeated recordings. Literal prefix inequality does not establish independent speakers.

Do not choose models by repeatedly checking the earlier test set. Freeze the new grouped protocol separately and record any overlap or earlier exposure. Avoid describing a common recording evaluated under two label schemes as two independent observations.

Requests to the same publisher's release-23 and release-24 repository APIs returned HTTP 401 on the audit date. These requests were stopped; that response does not establish whether the repositories are private or absent. No alternate credential, login or access-control workaround was attempted. Release 24's official release date is after the MDC transition and does not qualify automatically for the historical pre-transition acquisition basis.

## CORAA: labels exist, but grouping and source confounding matter

The [original authors' repository](https://github.com/nilc-nlp/CORAA) links metadata hosted at `gabrielrstan/CORAA-v1.1`, pinned here to `719c91226a79f5f9a8984145f15f29626eabc29a`. The acquired original-linked CSVs contain 402,456 records. They expose no stable global speaker-ID column. Their original regional labels align perfectly with constituent corpora:

| Constituent corpus | Supplied accent | Clips |
|---|---|---:|
| SP2010 | São Paulo capital | 46,482 |
| C-ORAL-BRASIL I | Minas Gerais | 13,668 |
| NURC-Recife | Recife | 261,906 |
| ALIP | São Paulo interior | 45,005 |
| TEDx Talks | Miscellaneous | 35,395 |

These are source-supplied labels; the corpus documentation does not establish independent clip-level dialect judgments. A classifier can distinguish recording projects, microphones, speaking styles or annotation conventions and appear to recognize accents. Randomly partitioning these clips would compound the problem by leaking speakers and sessions.

Some original source identity survives: C-ORAL filenames retain a candidate source-file suffix; many NURC-Recife paths retain an interview directory; TEDx names retain video IDs. SP2010 and ALIP paths in these CSVs generally identify sequential segments without original speaker/session identifiers. Do not interpret sequential numbers as different humans. Metadata joins to original corpora are necessary, and video IDs alone cannot rule out one speaker appearing in several talks.

The [CORAA authors' paper](https://arxiv.org/abs/2110.15731) explicitly presents ASR training and a trained model, demonstrating the resource's intended speech-research use. Its underlying license is CC BY-NC-ND 4.0. The [official license text, section 2(a)(1)(B)](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en), permits noncommercial production/reproduction of adapted material while restricting sharing. ND is not, by itself, a prohibition on all private noncommercial analysis. This campaign keeps a separate noncommercial local-research track and publishes neither source speech nor corpus-derived weights. This is not a conclusion about commercial deployment or model redistribution.

A useful next step is to recover verified original speaker/session joins and evaluate an already-selected regional detector on a separately documented CORAA challenge. Each regional class still needs cross-source representation or a deliberately limited interpretation; adding more clips from its sole constituent corpus does not solve perfect source-label confounding.

## CORDIAL-SIN: original audio is accessible

Initial research treated audio access as unknown. Direct inspection resolved that uncertainty: the official [CLUL resource](https://clul.ulisboa.pt/recurso/cordial-sin-syntax-oriented-corpus-portuguese-dialects) links the [project's corpus page](https://cordialsin.wordpress.com/corpus/), which links public [TEITOK downloads](https://corpora.ugr.es/synapse/index.php?action=downloads). The XML archive is publicly downloadable without login and explicitly embeds CC BY-NC-ND 4.0 notices. It contains 2,058 excerpt XML files; 2,057 parse successfully, with one malformed file recorded in the audit. Do not silently repair it and pretend the original was valid.

The parsed files cover 42 localities and 333 locality-scoped informant aliases, plus interviewer metadata. There are 2,057 distinct audio links in the XML. A public HEAD request to the supplied `Audio/STJ48.mp3` returns HTTP 200, `audio/mpeg`, and a declared length of 1,234,715 bytes. **This confirms accessible audio rather than a transcript-only resource.** No CORDIAL audio has yet been acquired or scored in this campaign.

### Precise alignment limitation

A scan across all parsed XML element attributes finds no `start`, `end`, `time`, `duration` or synchronization attributes. Turn elements provide `who` and `id`, but no turn-to-audio timestamps. They identify informant aliases and include interviewer speech. A whole-excerpt crop therefore cannot be assumed to isolate the regional informant. Prominent source-level descriptions mention about 68 hours of selected recordings, but duration is not the missing issue: trustworthy speaker-specific alignment is.

Aliases can be linked conservatively within a locality across excerpts, without investigating a speaker's real-world identity. Connecting informants who occur in the same excerpt produces 149 locality-scoped cooccurrence components. This is a grouping audit result, not a count of independent biological speakers or source sessions. Original recording-track references and repeated interviewer participation must also be handled before partitioning.

No individual locality has 20 informant aliases in the parsed metadata; the maximum is 15. Aggregating localities into traditional dialect groups might yield enough participants, but it needs an explicit linguistic mapping supported by the selected dialectological classification. A city-to-north/south guess is not a validated dialect annotation. Age, recording era, collection team and interviewer distributions can remain confounded with region.

### Concrete path to a future Portuguese regional benchmark

1. Freeze a small set of traditional dialect-group targets and a cited locality mapping; retain the original locality as reference metadata. Describe which parts of Cintra's classification the mapping represents and which boundaries remain uncertain.
2. Construct participant/session connected groups from the original XML and recording references before selecting excerpts. Keep interviewer roles separate and preserve missing/ambiguous metadata.
3. Acquire only a bounded sample of licensed original audio. Confirm actual formats and durations; retain source hashes and license attribution locally.
4. Evaluate a public Portuguese-capable forced aligner on complete transcripts, including interviewer turns. Candidate CTC alignment must preserve omissions, disfluencies and overlap as uncertainty rather than force every supplied token into a confident boundary.
5. Validate a small manually listened-to alignment sample, checking both turn boundaries and whether the retained voice is an informant. Automatic alignment completion alone does not establish correctly isolated speech. Repeated interviewer contamination invalidates a speaker-only claim.
6. Only then extract informant turns, exclude overlaps and uncertain spans, and apply the established contributor/session grouping rules. Keep source-level and regional confound audits visible.
7. Recheck independent group counts and usable durations against the original primary gate. A resource can support useful exploratory tests even if it still fails the gate.

The current campaign does not claim that this alignment/QC pipeline has been run. CORDIAL is now a verified future acquisition opportunity with concrete remaining engineering and linguistic work, rather than a supposedly closed source.

## Other leads and why they do not yet add gold regional classes

TTBAcc's authors describe geographic demographics derived from public TEDx material. Their [recent acoustic study](https://www.mdpi.com/2624-599X/8/3/60) explicitly derives accent categories from speaker birthplace and regional boundaries. Birthplace is a proxy; it is not an independent judgment of how a particular utterance is pronounced. The earlier author-hosted paper endpoint returned an access-denied page during direct inspection, so no attempt was made to evade that restriction. Treat this corpus as a lead requiring exact label-source and rights review, not automatically verified dialect ground truth.

[TAGARELA's publisher card](https://huggingface.co/datasets/freds0/TAGARELA) describes automated podcast processing, generated transcripts and corpus-level speaker statistics; the default released fields do not establish a stable global speaker key or independently reviewed regional labels. Its automatically denoised speech and possible classifier-generated accent fields need separate provenance checks. Large hours and many named speakers in a paper do not substitute for accessible example-level grouping metadata.

[CORAA NURC-SP](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus) contributes one São Paulo category. Its public viewer exposes many original recordings but only a few numeric `speaker_id` values, so those values must not be assumed globally unique. Session/participant metadata need joining to the original project. The resource can strengthen one target's speech coverage after that work; it cannot supply many new dialects by itself.

The practical expansion priority is therefore trusted additional regional speakers and domains, followed by verified turn alignment for Portugal. New dialect predictions, synthetic accents or administrative birthplace labels must not be relabeled as human-confirmed data merely to fill 30 rows in a leaderboard.
