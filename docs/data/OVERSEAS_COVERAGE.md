# African and Asian Portuguese speech coverage audit

Verified on **2026-12-01** using project authors, institutional repositories, corpus publishers and official catalogues. This audit adds acquisition leads, not evaluated labels. No new audio or model was downloaded, no account was created, and no restricted access was bypassed. Public metadata/document copies remain local; [overseas-source-audit.json](../../results/data/overseas-source-audit.json) contains aggregate facts and decisions.

The eight overseas targets in [the worldwide inventory](../taxonomy/INVENTORY.md) remain distinct from a claim of eight uniformly defined acoustic dialects. Retain the corpus's actual community/variety description, Portuguese L1/primary/L2 status when supplied, local residence and recording context. A regional Portuguese variety can include habitual L2 use; nationality or birthplace alone does not establish an accent label. Portuguese-based creoles and generic foreign-language learner cohorts are separate tasks.

## African curated corpora

| Source and primary evidence | Reported material | Grouping/variety evidence | Current acquisition decision |
|---|---|---|---|
| [PALMA, original LREC 2022 paper](https://aclanthology.org/2022.lrec-1.539.pdf), §§3–6 | Angola: 58 interviews/34 h; Mozambique: 70/42 h; São Tomé and Príncipe: 77/32 h | Urban capital-area varieties; informant/interviewer numeric codes, role turns, first-language metadata; majority Portuguese L1/primary users | **Strong ≥20-speaker potential in all three**, subject to actual ID/audio audit. Public audio download and operative dataset license unverified. Paper describes future academic Creative Commons distribution pending authorization/authentication; its own CC-BY-NC article license is not a corpus grant. Nine interviewers include European Portuguese voices; isolate roles before splitting/cropping. |
| [VAPOR São Tomé original investigator paper](https://apl.pt/wp-content/uploads/2017/09/GONCALVESR_2013.pdf), §3 | 65 informants,35 h in the described 2008/2011 urban sample | São Tomé city/periphery oral Portuguese, sociolinguistically described | **≥20 potential**, current public audio/rights/ID export unverified. Later [investigator thesis, §5.2](https://catedraportugues.uem.mz/storage/app/media/docs2/Construcoes%20ditransitivas%20no%20portugues%20de%20Sao%20Tome%20-%20pos-defesa.pdf) describes a larger >200-informant/~75 h pool. These are different versions/selections, not additive independent corpora. PALMA reused earlier research material; require provenance deduplication. |
| [CLUL Corpus de Português de Cabo Verde](https://www.clul.ulisboa.pt/recurso/corpus-de-portugues-de-cabo-verde) | 30 numbered informant profiles,2005–2007, Praia; mean interview duration 60 min | All regular Praia residents; teachers/professionals; island origin and overseas education supplied | **≥20 metadata potential for this sampled community**, not two validated Barlavento/Sotavento dialect classes. Official page links audio ZIP; HEAD200,396,064,277 bytes. No dataset reuse license found on page; footer reserves rights. No audio acquired; duration not measured. Need source license and role/identity mapping before training. |
| [Corpus África, original authors](https://apl.pt/wp-content/uploads/2017/09/27-Nascimento_et_alii.pdf) | Five national subcorpora;80 recordings total; speech about 4% of >3 million words | Angola, Cape Verde, Guinea-Bissau, Mozambique, São Tomé/Príncipe; metadata concerns locally born/resident or recently emigrated speakers | **Per-country ≥20 not established.** Predominantly text resource; word totals are not audio hours. CQPweb search is not downloadable speech permission. Source audio license and stable exported speaker groups unverified. Reused material can overlap other CLUL resources. |
| [Spoken Corpus Mozambique, official CLARIN record](https://www.clarin.eu/resource-families/spoken-corpus-mozambique) | Record reports 40 transcriptions/40 h,1986–1987,122,000 tokens | Portuguese spoken in Mozambique; original university-student interview research | **Audio payload unverified.** MIT catalogue label does not establish that recording files are included. Linked PORTULAN page returned Anubis Access Denied; audit stopped there. Do not bypass it or convert a transcription count into measured speech availability. |
| [C-ORAL-ANGOLA, original compilation paper](https://revistas.usp.br/flp/pt_BR/article/download/150879/150697/332789) | 28 recordings collected in 2018;27 described texts for a planned ≥30,000-word minicorpus | Libolo/Calulo/Quissongo/Kabuta; Portuguese L1 or balanced Portuguese–Kimbundu/Kibala bilingual speakers; repeated participants and foreign researchers occur | **Promising actual regional route**, but released audio, dataset license and globally stable participant keys unverified. Recording locality is not every speaker's origin. Planned duration/word targets are not completed audio hours. [Current project download page](https://c-oral-brasil.org/corpora_para_download.php) does not establish an Angolan release in this audit. |

None of these uncertain access findings means the underlying research corpus does not exist or cannot ever be used. It means the present campaign has not established the combination of authorized audio, explicit labels and conservative independent groups required to promote it. Do not contact owners or create accounts automatically.

### São Tomé versus Príncipe and misleading project names

The newer PST/PP research explicitly distinguishes **Portuguese spoken on São Tomé and on Príncipe**, rather than equating either with Forro/Santome or Lung'Ie creoles. A [2025 original study's data-availability statement](https://www.scielo.br/j/delta/a/tjgtr6pcgD5Kw9RWqYRKvtm/?format=pdf&lang=pt), p. 23, says its WAV data are available on request while the online corpus is still under construction. This is an access lead, not a public downloadable license. The [2020 coda study](https://revista.abralin.org/index.php/abralin/article/download/1690/1872) uses 20 interviews **across** the two varieties; that total cannot prove 20 speakers in each. No outreach or acquisition was performed.

No primary release under the exact name **C-ORAL-MOZ** was verified. In particular, *Corpus Oral de Porto de Moz/COFAMOZ* concerns a Brazilian locality and must not be relabeled Mozambique by name similarity. Mozambique has genuine independently named resources above; an unsuccessful project-name search is not evidence of a global corpus absence.

## Asia and the shared worldwide collection

The [official CLUL Português Falado page](https://www.clul.ulisboa.pt/recurso/portugues-falado-variedades-geograficas-e-sociais) lists 86 recordings,94 speakers and 8 h 44 min across ten varieties: five recordings each for Angola, Cape Verde, Guinea-Bissau, Mozambique, São Tomé/Príncipe and Macau; three each for Goa and Timor-Leste; plus Portugal and Brazil. The collection deliberately includes Portuguese L1 and L2 users. These are explicit curated variety samples, not labels inferred from a file's place of recording.

Official archives are directly linked. A HEAD request for the Goa ZIP returned 200 and 31,509,121 bytes; only the 9,670-byte [official instructions](https://www.clul.ulisboa.pt/sectores/linguistica_de_corpus/Portugues_Falado/Instrucoes%20de%20utilizacao.txt) were downloaded. They specify paired WAV/TXT/DAT files, an informant-turn marker and profile headers. Their conventional European-Portuguese spelling expands some spoken reductions; the text is therefore not automatically a verbatim acoustic ASR reference. Incomplete broadcast-speaker metadata is acknowledged.

The newer [ELRA-S0345 record](https://catalog.elra.info/en-us/repository/browse/ELRA-S0345/) describes WAV plus EXMARaLDA XML and 153,588 tokens; CLUL's older edition reports 91,966 graphic words. Preserve edition/tokenization differences rather than silently equating them. The [official PORTULAN entry](https://portulanclarin.net/repository/browse/spoken-portuguese-geographical-and-social-varieties/12fdc090a35e11e1a404080027e73ea2c200dc17aff642fe980ba7a2da7f5ca1/) simultaneously lists **MIT** and **Academic–Non Commercial Use**, with hidden download location. The CLUL page says free download; neither “free” nor a contradictory catalogue shorthand settles the operative audio license. **No archive acquired:** obtain the applicable source/distributor terms first. The 94-speaker global total cannot establish 20 speakers for any overseas leaf, and three/five sessions are not 20 independent speakers.

### Macau tourism speech commands: a real licensed source with a narrower scope

The creators' [European-Portuguese-Speech-Dataset](https://github.com/Rayjrz/European-Portuguese-Speech-Dataset) supplies Portuguese smartphone recordings and speaker folders under [CC BY-NC 4.0](https://github.com/Rayjrz/European-Portuguese-Speech-Dataset/blob/e7f8d4e0cb638b16e4234b14927a00b4350f58f9/LICENSE.md). A metadata-only Git-tree audit at revision `e7f8d4e0cb638b16e4234b14927a00b4350f58f9` found 37 speaker folders and 2,041 audio objects; no audio was downloaded.

| Creator's cohort description | Folder-derived count | Interpretation |
|---|---:|---|
| Native Portuguese speakers from Portugal | 7 | Broad origin cohort; no regional Portuguese label supplied |
| Moderate-level Portuguese speakers from Macau | 14 | **Learner/proficiency cohort**, not validated habitual/native Macanese Portuguese |
| Native Portuguese speakers from Cape Verde | 16 | Explicit creator characterization, retain as supplied; below 20 |

This is a viable noncommercial exploratory ASR/command-speech source, with stable supplied folder keys and explicit attribution obligations. None of its three cohorts satisfies the 20-speaker gate. Do not relabel the whole resource “European accent” because of its title, or use the Macau learner group as the inventory's established Macau-community variety. Total hours/session linkage remain unverified.

[Diáspora TL-PT's maintainer description](https://www.linguateca.pt/acesso/contabilizacao.php) reports 12 semi-guided interviews/six hours from the East-Timorese community in Portugal. It is a distinct migration-context sample, below 20 interviews; public audio payload and audio reuse license were not verified. Searchable/downloadable text does not supply those missing properties.

## PROFALA: country-tagged Portuguese with incomplete media linkage

The [official project](https://profala.ufc.br/pt/o-portugues-falado-nos-paises-africanos-de-lingua-oficial-portuguesa-palop-e-no-timor-leste/) provides an [audio index](https://profala.ufc.br/pt/corpus-do-projeto-audio/), a separate [transcript index](https://profala.ufc.br/pt/o-portugues-falado-nos-paises-africanos-de-lingua-oficial-portuguesa-palop-e-no-timor-leste/corpus-do-projeto/), [coding specification](https://profala.ufc.br/pt/o-portugues-falado-nos-paises-africanos-de-lingua-oficial-portuguesa-palop-e-no-timor-leste/codificacao-dos-arquivos-audio-e-transcricoes/) and [citation instructions](https://profala.ufc.br/pt/o-portugues-falado-nos-paises-africanos-de-lingua-oficial-portuguesa-palop-e-no-timor-leste/forma-de-citacao-do-corpus/). Country, gender and time in Brazil are explicit; interview numbers are internal grouping keys. The [authors'2021 report](https://www.periodicos.ufc.br/eu/article/view/63643) describes 120 audio interviews and 83 transcriptions then available. Current pages do not establish 120 independent, licensed, linked downloadable speech files:

| Audio-index country section | Linked slots observed | Distinct media targets observed |
|---|---:|---:|
| Angola | 20 | 19 |
| Cape Verde | 19 | 19 |
| Guinea-Bissau | 20 | 20 |
| Mozambique | 15 | 15 |
| São Tomé/Príncipe | 20 | 20 |
| Timor-Leste | 17 | 17 |

Counts come from public HTML metadata only, canonicalizing YouTube video IDs and Drive paths; they are **not verified playable-file or unique-speaker counts**. Angola has a duplicate target under different displayed initials. Mozambique repeats some displayed initials across residence-time rows; do not infer whether this is a repeated person, a collision or a copy error. Transcript codes and media initials need an explicit source crosswalk, not identity inference.

This is a curated study of overseas Portuguese in a Brazilian student/migration setting, so accommodation, education and time-in Brazil are important confounds. Country-of-origin coding is not independent phonetic accent adjudication or a complete L1 profile. No dataset reuse license was found in the audio/coding/citation pages; public YouTube/Drive links and a suggested citation do not grant an open training license. **Decision:** retain as a promising six-community lead; no downloading or primary promotion. Guinea-Bissau and São Tomé have 20 distinct indexed media targets, but independent labeled speakers, rights and usable minutes remain unverified. No owner outreach or login occurred.

## Current releases, announcements and exclusions

### SSD_PT: licensed real audio, missing independent groups

The creators' [2026 SSD_PT paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13571521/) and [official repository](https://doi.org/10.57979/UC876E) describe genuine and synthetic speech with Angola, Mozambique, Brazil and five Portuguese regional labels. Public Dataverse metadata version 5.0, released 2026-09-28, verifies **CC BY-NC 4.0** and unrestricted file flags. The actual [data dictionary](https://datahub.polen.fccn.pt/api/access/datafile/9189) labels the filename's prefix as geographic origin/accent and its final number as a **sample ID**, not a speaker ID. The [repository README](https://datahub.polen.fccn.pt/api/access/datafile/9199) documents placeholder columns; the paper explicitly reports stripped/shuffled identifying/source metadata.

This solves public noncommercial audio access but **does not solve speaker/session independence or accent-label validation**. The original regional assignments largely track broadcasters/programmes. Interview guests can come from elsewhere, and recording source is a strong class confound. Exact speaker counts are only estimates; no clip-to-speaker/source mapping is supplied. The Brazilian sources include Common Voice/VoxForge/OpenSLR, so overlap with this campaign's detection data cannot be excluded from stripped metadata. Synthetic examples must never count as new independent human speakers.

A metadata-only audit of the official 743,248-byte protocol ZIP verified its repository checksum and all 242,156 rows. Each row has ten fields; seven columns are exclusively `x`, one is a unique sample identifier, and the remaining two describe attack/class. There is **no usable speaker/session-key column**. The genuine Angola/Mozambique counts are 15,553/12,885 clips, matching the publication, but these are not independent-speaker counts. No WAV archive was fetched.

**Decision:** no primary detector benchmark, no audio acquisition in this audit. A separately authorized noncommercial source-confounded exploratory stress test could be considered, but a random clip split cannot be called independent-speaker dialect accuracy. The repository's operative data license is verified separately from its article license; no blanket legal conclusion about every upstream broadcaster is adopted here.

### IILP/CLUP oral corpus: updated 2026 status

The [2023 project announcement](https://iilp.cplp.org/corpus-portugues-oral-cplp/) planned open oral collections during 2023–2025. That schedule is not a released dataset. The [IILP's 2026 activity plan](https://iilp.cplp.org/wp-content/uploads/2026/02/PA-IILP-2026.pdf), printed p. 17, explicitly says the projected CPLP/Macau corpus was **not yet constituted**, despite activities in Cape Verde, Guinea-Bissau, Mozambique, São Tomé/Príncipe and Timor-Leste, and keeps work open for 2026. No current speaker totals, audio manifest or operative license were verified. Retain as a future source, with no present coverage credit.

### Sources outside the present target or access scope

- [ELAR's collection inventory](https://elararchive.org/collections/) includes Malaccan Portuguese **Creole**, Malabar Indo-Portuguese and Sri Lanka Portuguese. The [Sri Lanka project researcher's own description](https://patricia-costa.github.io/sri-lanka-portuguese/index.html) explicitly identifies a Portuguese-lexified creole. These recordings must not fill Goan/Macau/Timorese Portuguese leaves. Likewise, Kabuverdianu, Guinea-Bissau Kriol, Forro/Santome, Lung'Ie and Patuá need separate language definitions; shared lexical ancestry is insufficient.
- The [Waima'a documentation project](https://dobes.mpi.nl/projects/waimaa/project/) provides Portuguese annotations/translations among other languages. Portuguese **annotation language** does not establish Portuguese **spoken audio**. Do not relabel its target-language recordings Timorese Portuguese.
- [Macau university learner-corpus research](https://www.scielo.br/j/tl/a/RQSBMq33zDxwxjPQzWqzkzh/?format=html&lang=pt) concerns learner productions. Text or pedagogical proficiency cohorts need their own task and must not pad a habitual community-variety inventory.
- [DataoceanAI's Timor-Leste product](https://dataoceanai.com/datasets/asr/timor-leste-portuguese-speech-recognition-corpus-mobile/) advertises 5.1 h/nine speakers but lists **Brazilian Portuguese** in its language specification. This unresolved title/metadata contradiction, below 20 count and commercial access make it unsuitable for the present $0 open-data benchmark. No sample played, account used or purchase initiated.
- Portuguese-accented **English**, automatically generated Portuguese, written news/learner corpora and oral-history catalogue descriptions without licensed audio/role/group metadata contribute **zero** real labeled Portuguese-speaker coverage here.

## What this means for the eight overseas targets

| Inventory target | Best audited lead | Remaining concrete prerequisite |
|---|---|---|
| Angola | PALMA Luanda; C-ORAL-ANGOLA Libolo | Obtain operative audio rights/export and stable groups; keep city/regional scope explicit |
| Mozambique | PALMA Maputo | Verify actual audio delivery/license; isolate interviewers and retain L1/primary/L2 metadata |
| Cape Verde Portuguese | CLUL 30 Praia profiles; licensed 16-speaker command cohort | Clarify first corpus rights and profile/audio mapping; second remains below 20 |
| Guinea-Bissau Portuguese | PROFALA20 indexed media targets | Verify authorized files, independent interview groups, actual Portuguese/community use and minutes |
| São Tomé/Príncipe Portuguese | PALMA/VAPOR urban São Tomé | Clear access/rights and deduplicate overlapping collections; do not imply Príncipe coverage |
| Timorese Portuguese | PROFALA17 linked targets; Português Falado 3 sessions | Additional qualifying independent habitual speakers and clear source rights |
| Goan Portuguese | Português Falado 3 sessions | Additional qualifying speakers; operative audio license; no creole substitution |
| Macau Portuguese | Português Falado 5 sessions | Additional habitual-community speakers and rights;14 moderate learners are a separate cohort |

No newly audited overseas leaf is promoted to a primary benchmark. That is an honest acquisition outcome, not a negative claim about these speech communities. Published quantities make PALMA and the Praia collection the strongest substantial next routes. The machine-readable audit preserves unknowns rather than treating every missing field as a permanent project-wide block.

Before any later acquisition/run: pin the exact release and license, use supplied conservative participant/session keys, preserve role/language-use attributes, audit cross-source duplication, and validate at least 20 qualifying groups per intended label with five dev/five test groups and ten usable minutes. Do not combine all overseas audio into one catch-all class or split a handful of speakers into dozens of nominal dialects.
