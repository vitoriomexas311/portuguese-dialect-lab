# Worldwide Portuguese research inventory

`configs/taxonomy.v0.1.json` defines **30 operational research targets**, plus their Portuguese/Brazilian/European parent nodes. It is an acquisition and coverage inventory, not a claim that linguists universally recognize exactly 30 nonoverlapping dialects. City speech communities, national varieties and traditional dialect regions are different kinds of research unit; keep their type explicit rather than flattening them into a single unsupported scientific classification.

The first executable task is broad **pt-BR versus pt-PT variety detection** on self-reported corpus labels. A correct parent prediction does not establish a correct regional prediction. No regional/community target currently has an independently validated primary benchmark. Five exact self-report categories are prepared for exploratory evaluation; their sparse support must remain visible.

| Branch | Research targets |
|---|---|
| Brazil (12) | Belém/Pará; Fortaleza/Ceará; Recife; Salvador/Bahia; Minas Gerais; São Paulo interior/ALIP area; São Paulo city; Rio de Janeiro city; Brasília; Curitiba/Paraná; Florianópolis; Porto Alegre/Rio Grande do Sul |
| Portugal (10) | Alto Minho; Trás-os-Montes; Baixo Minho/Douro Litoral; Beira Litoral; Beira Interior; Lisboa/Estremadura; Alentejo; Algarve; Azores aggregate; Madeira |
| Other established community varieties (8) | Angola; Mozambique; Cape Verdean Portuguese; Guinea-Bissau Portuguese; São Tomé/Príncipe Portuguese; Timorese Portuguese; Goan Portuguese; Macanese Portuguese |

## Scientific interpretation and sources

Brazilian local sampling areas draw on the [ALiB project](https://alib.ufba.br/) and actual [CORAA supplied accent descriptions](https://github.com/nilc-nlp/CORAA), with several additional locality self-descriptions observed in Common Voice metadata. Administrative geography or a person's birthplace is insufficient evidence that an utterance realizes a specific dialect. State names in the inventory are geographic orientation, not proposed unique state-wide acoustic dialects. The Minas Gerais and interior São Paulo corpus labels cover their sampled populations; they cannot automatically generalize to every speaker in those areas.

For Portugal, the [Camões dialectology account](https://cvc.instituto-camoes.pt/hlp/geografia/dialectosportugueses.pdf) provides phonological and historical context. [CORDIAL-SIN](https://clunl.fcsh.unl.pt/projetos/projetos-concluidos/cordial-sin-corpus-dialectal-para-o-estudo-da-sintaxe/) establishes systematic locality sampling, including islands. Our geographic acquisition targets are not a replacement for Cintra's classification: boundaries and phenomena can overlap. Azores is deliberately an aggregate, and does not imply that São Miguel, Terceira and every other island have one identical accent. Future data can introduce island/locality child targets without changing the broader branch meaning.

[Corpus África](https://apl.pt/wp-content/uploads/2017/09/27-Nascimento_et_alii.pdf) describes five African Portuguese varieties. The [Português Falado maintainer's description](https://opencor.gitlab.io/es/corpora/mendes20referencia/) also describes speech from Timor, Goa and Macao. These descriptions justify investigating those communities; they do not establish enough downloadable licensed speakers or automatic detection accuracy. The inventory is extensible: Equatoguinean Portuguese, diaspora communities, other Brazilian areas and finer island varieties are not declared nonexistent because version 0.1 does not separately name them.

Portuguese-based creoles are separate language targets. In particular, [APiCS's primary Cape Verdean Creole survey](https://apics-online.info/surveys/30) describes a creole language rather than a Portuguese accent. Keep it separate from Cape Verdean Portuguese. Established Portuguese community varieties may be spoken by L1 and L2 speakers; that does not make them equivalent to arbitrary foreign-language learner accents. L1/L2 status should be retained when actually supplied and otherwise remain unknown.

## Coverage and label policy

- `unsupported`: no qualifying, independently labeled, permission-cleared benchmark presently established. This status covers every fine target at initialization.
- `exploratory`: usable labeled examples exist, but support, provenance, domain diversity or grouping cannot support a primary accuracy claim.
- `candidate_primary`: source counts meet initial prerequisites; grouped split validation and actual audio quality still remain.
- `evaluated_primary`: reserved for coordinator-confirmed eligible labels with completed held-out evaluation. Literature mention, corpus size or successful download is insufficient.

Every label mapping needs its original string, level, source and provenance type (`self_report`, `corpus_annotation`, `geographic_proxy`, `pseudo_label`, or `human_reviewed`). Preserve uncertainty and ambiguous/mixed descriptions; do not silently force them into a leaf. A self-reported national variant must never be expanded into a regional gold label from its transcript, classifier output, user name or recording location.

Leaf promotion requires at least 20 independent speaker groups, five development and five test speakers, ten usable audio minutes, permission clearance, and the campaign's leakage/source audits. Account IDs are grouping proxies with documented uncertainty. Passing these minimums is eligibility, not proof of representative population coverage.

The exploratory five-category benchmark uses Carioca, Mineiro, Paulistano, interior São Paulo and Nordestino self-reports. Nordestino is a macroregion parent; no Northeastern city child receives that broader label as ground truth. Mineiro identifies Minas Gerais broadly and is not automatically mapped to Belo Horizonte. These categories have different geographic scales, which limits interpretation of their comparison.
