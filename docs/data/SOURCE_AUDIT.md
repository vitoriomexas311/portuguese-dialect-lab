# Source and permission audit

Campaign 001, checked 2026-12-01. This records actual acquisition decisions, not a legal opinion or a claim that every public speech recording is available for unrestricted reuse.

## Enabled original-distribution source: VoxForge Portuguese

- Publisher: [VoxForge Portuguese downloads](https://www.voxforge.org/pt/Downloads).
- Original corpus listing: <http://www.repository.voxforge1.org/downloads/pt/Trunk/Audio/Main/16kHz_16bit/>. On the audit date, public HTTP responds without credentials; HTTPS returns a TLS error. The repository does not claim a publisher-authenticated checksum. Record downloaded SHA-256 values locally to make the acquired bytes reproducible; these checksums are integrity records, not proof of authenticity.
- The source contains individual submission archives, README metadata, supplied prompts, WAV recordings, and licensing files. [An original publisher submission page](https://www.voxforge.org/home/downloads/speech/portuguese-speech-files/danielg-20160121-fau) expressly supplies GNU GPL version 3 or later permission. Acquisition checks each archive for an explicit GNU GPL notice and retains the original license locally.
- Local speech-analysis research and derived feature/model experiments use this GPL corpus in an isolated track. Do not relicense the underlying audio as MIT or treat GPL as equivalent to CC0. Audio, transcripts and trained weights are not published by this campaign. Review the exact licensing and derivative-work implications before any later redistribution of corpus-derived artifacts.
- The label is the contributor's exact `Pronunciation dialect` self-report, normalized only for recognized Brazilian/European Portuguese descriptions, including the publisher's spelling `Portugês`. No class is inferred from a name, birthplace, recording equipment, or transcript vocabulary.
- Group by normalized account name across submission sessions; hash account names in manifests. Exclude missing/anonymous account names. A contributor account is a corpus grouping proxy, not independently verified biological identity. Distinct accounts may belong to one person; document that residual uncertainty.
- Each original archive is a recording/session group. Do not randomly split chunks of the same session. Avoid acoustic fingerprinting to discover real-world identities. The task does not require speaker identification.
- Transcript prompts are supplied text rather than independently checked verbatim transcripts. ASR scoring must retain this limitation. Speech may contain slips, omissions and recording problems. Durations and actual sample rates come from WAV headers; source README sample rates can describe the original recording rather than the distributed resampled file.
- This is an old, small, volunteered read-speech source. Device, gender, prompt and recording-era distributions may correlate with variety. Performance on it cannot establish accuracy on spontaneous speech, all Portuguese varieties, or regional dialects.

## Common Voice: historical CC0 acquisition after source audit

The publicly readable [fsicoli Common Voice 17 mirror](https://huggingface.co/datasets/fsicoli/common_voice_17_0) declares CC0 and identifies itself as unofficial. Audit pinned revision `8262c16bf297c87a9cd88c51997c4758ed7a8ba2`; metadata acquisition includes `validated.tsv` and `clip_durations.tsv`. The official [release announcement](https://discourse.mozilla.org/t/dataset-17-release/128837) establishes the historical release. The [official Common Voice paper](https://aclanthology.org/2020.lrec-1.520/) describes the original corpus and contributor-provided metadata.

The initial metadata-only audit raised a current distribution-route concern. Subsequent historical primary-source review established the narrower basis documented in [COMMON_VOICE_HISTORICAL_BASIS.md](COMMON_VOICE_HISTORICAL_BASIS.md): Mozilla's pinned pre-2024 CC0 statement, the original release announcement, matching official validated-clip counts, and mirror upload history predating the October 2025 MDC policy. The coordinator authorized bounded local use of that publicly accessible historical CC0 copy. The current distribution notice alone does not establish that a new copyright license is required for every historical public copy. No login, gated endpoint, access denial bypass or data redistribution is authorized.

The local metadata reveals explicit self-reported national variety labels and hashed contributor IDs, which could support a useful benchmark if an authorized original corpus is supplied later. Free-text accent descriptions are sparse and inconsistent. Thousands of clips from one contributor do not create thousands of independent dialect observations. Metadata counts are an audit finding, not measured classifier performance. Do not publish the downloaded metadata, account identifiers or transcripts in Git.

The current [Portuguese MDC listing](https://mozilladatacollective.com/datasets/cmu5wui2w00e8nq07idithpm6) additionally prohibits speaker identification and rehosting/resharing. This newer listing is not proof of the exact historical release-17 contract; record the distinction rather than silently applying one release's conditions to another.

## Research sources requiring separate gates

| Source | Useful evidence | Acquisition decision |
|---|---|---|
| [CORAA official repository](https://github.com/nilc-nlp/CORAA) | Explicit Brazilian/European variety and four regional accent categories; diverse constituent speech corpora | CC BY-NC-ND 4.0. Keep separate restricted track. Do not infer that an open URL grants unrestricted training or artifact distribution. Review precise permission before a training run. Corpus/label confounding and original speaker IDs need audit. |
| [CORAA NURC-SP official card](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus) | São Paulo spontaneous speech, session and speaker-related metadata | Same NC/ND concern; one regional class. Session-local speaker fields must not be mistaken for globally unique IDs. No download yet. |
| [CORDIAL-SIN project](https://clunl.fcsh.unl.pt/projetos/projetos-concluidos/cordial-sin-corpus-dialectal-para-o-estudo-da-sintaxe/) | Dialectological sampling across mainland Portugal and islands | Online text availability does not prove bulk-audio availability or ML training permission. Original XML/media links and public audio access are now verified; speaker-turn timing/grouping still block a primary benchmark. No audio acquired; see REGIONAL_EXPANSION.md. |
| [TTBAcc author paper](https://shura.shu.ac.uk/32178/1/ttbacc_dataset_paper.pdf) | Brazilian speaker geographic metadata, TEDx speech | Birthplace is a geographic proxy, not reliable dialect ground truth. TED/YouTube source permissions and partially validated captions require review. No automatic video scraping. |
| [Corpus África author paper](https://apl.pt/wp-content/uploads/2017/09/27-Nascimento_et_alii.pdf) | Describes five African Portuguese national varieties and oral materials | Text/concordance access does not establish downloadable licensed training audio. Use for literature and coverage audit. |
| [CIRCE record](https://zenodo.org/records/18468811) | Carefully designed accent-perception stimuli | Restricted research access and nonredistribution/derivative conditions; no access request or download. Far too few recordings to constitute a primary supervised benchmark. |
| [SSD_PT author paper](https://www.sciencedirect.com/science/article/pii/S2352340926007614) | Eight coarse regional/national accents, genuine and synthetic clips | Anti-spoofing resource. Stripped speaker/source provenance prevents reliable speaker-disjoint primary evaluation. No download; synthetic speech cannot serve as independent evidence of authentic dialect discrimination. |

## Operational rule

Missing or ambiguous permission blocks that source's acquisition/training step, not safe engineering or primary-source research. Never count a public landing page, metadata-only audit, synthetic example, failed download, or unsupported label as a completed detector experiment.
