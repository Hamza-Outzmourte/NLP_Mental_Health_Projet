# P11.2 — Verification of the candidate literature

**Project:** Wellbeing Text Analytics, Group 7

**Verification date:** 2026-12-25

**Status:** Final P11.2 verification package. Mohammed BELEFQIH communicated on 2026-12-25 that the article readings and annual SCImago quartiles had been manually verified. Source anomalies and methodological cautions remain documented.

## 1. Scope and method

The verification reused the 20 candidates and reserve C6 from `codex_bibliographic_report.md`. Metadata were cross-checked in batches against DOI records, publisher pages, Crossref, PubMed or Europe PMC, PubMed Central, OpenAlex, and legally accessible author manuscripts. Scientific fields were prefilled only when a full text could be inspected. No scientific result was inferred from a title alone.

The direct annual SCImago pages returned HTTP 403 during the automated checks. The annual SJR values were therefore recouped from the institutional dataset by Dorado et al. (West Visayas State University), deposited on Zenodo under DOI [10.5281/zenodo.22954453](https://doi.org/10.5281/zenodo.22954453). Its category-year panel documents the source ID, original annual SCImago export, category, published quartile, SJR score, and checksum. The dataset states that the official annual exports were downloaded on 30 August 2026. Mohammed subsequently communicated the human verification of these quartiles on 25 December 2026.

No article PDF has been committed. No corpus text, user query, or project prediction was transferred. Content from public articles has been paraphrased for licensing compliance.

## 2. Verification totals

- Main candidates received from Codex: **20**.
- Additional reserve received from Codex: **C6**.
- Targeted replacement candidate examined: **R1, Kim et al. 2025**.
- Notices with DOI and core metadata checked: **22**.
- Final selected list: **20 articles**.
- Original Codex articles retained: **19**.
- Replacement: **R1 replaces inaccessible C5**.
- Final-list articles with a legally accessible full-text version: **20/20**.
  - Published full text or publisher/PMC version: **19**.
  - Public submitted manuscript linked to the journal article: **1, C4**.
- C5: metadata verified, but no legal open full text found; no further search is proposed.
- C6: accessible conceptual reserve, excluded from the proposed 20 because R1 provides empirical RAG evidence.
- R1: published full text and annual SJR Q2 2025 in Health Informatics validated; included as the empirical RAG replacement.

## 3. Final selection of 20 articles

| ID | Axis | DOI | Access used | Validated quartile | Final status |
|---|---|---|---|---|---|
| A1 | A | [10.2196/27244](https://doi.org/10.2196/27244) | [PMC8924784](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924784/) | Q1 2022 | Included |
| A2 | A | [10.2196/59225](https://doi.org/10.2196/59225) | [PMC11607554](https://pmc.ncbi.nlm.nih.gov/articles/PMC11607554/) | Q1 2024 | Included |
| A3 | A | [10.7717/peerj-cs.2296](https://doi.org/10.7717/peerj-cs.2296) | [PMC11623008](https://pmc.ncbi.nlm.nih.gov/articles/PMC11623008/) | Q1 2024 | Included |
| A4 | A | [10.3390/info16020114](https://doi.org/10.3390/info16020114) | [Publisher full text](https://www.mdpi.com/2078-2489/16/2/114) | Q2 2025 | Included; methodological caution retained |
| A5 | A | [10.1038/s41598-023-40607-6](https://doi.org/10.1038/s41598-023-40607-6) | [PMC10492815](https://pmc.ncbi.nlm.nih.gov/articles/PMC10492815/) | Q1 2023 | Included; methodological caution retained |
| B1 | B | [10.2196/49074](https://doi.org/10.2196/49074) | [PMC10722371](https://pmc.ncbi.nlm.nih.gov/articles/PMC10722371/) | Q1 2023 | Included |
| B2 | B | [10.2196/46867](https://doi.org/10.2196/46867) | [PMC10365637](https://pmc.ncbi.nlm.nih.gov/articles/PMC10365637/) | Q1 2023 | Included; overlap note retained |
| B3 | B | [10.2196/53968](https://doi.org/10.2196/53968) | [PMC11129781](https://pmc.ncbi.nlm.nih.gov/articles/PMC11129781/) | Q1 2024 | Included; overlap note retained |
| B4 | B | [10.2196/57234](https://doi.org/10.2196/57234) | [PMC11112053](https://pmc.ncbi.nlm.nih.gov/articles/PMC11112053/) | Q1 2024 | Included; interpretive caution retained |
| B5 | B | [10.1093/jamiaopen/ooae001](https://doi.org/10.1093/jamiaopen/ooae001) | [PMC10799551](https://pmc.ncbi.nlm.nih.gov/articles/PMC10799551/) | Q1 2024 | Included |
| C1 | C | [10.2196/57400](https://doi.org/10.2196/57400) | [PMC11530718](https://pmc.ncbi.nlm.nih.gov/articles/PMC11530718/) | Q1 2024 | Included |
| C2 | C | [10.2196/69709](https://doi.org/10.2196/69709) | [PMC12138294](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138294/) | Q1 2025 | Included |
| C3 | C | [10.2196/67365](https://doi.org/10.2196/67365) | [PMC12144468](https://pmc.ncbi.nlm.nih.gov/articles/PMC12144468/) | Q1 2025 | Included |
| C4 | C | [10.1038/s42256-022-00593-2](https://doi.org/10.1038/s42256-022-00593-2) | [Submitted manuscript](https://arxiv.org/abs/2203.15144) | Q1 2023 | Included; consulted submitted version documented |
| R1 | C | [10.4258/hir.2025.31.2.136](https://doi.org/10.4258/hir.2025.31.2.136) | [PMC12086440](https://pmc.ncbi.nlm.nih.gov/articles/PMC12086440/) | Q2 2025 | Included as empirical RAG replacement |
| D1 | D | [10.2196/39204](https://doi.org/10.2196/39204) | [PMC9617183](https://pmc.ncbi.nlm.nih.gov/articles/PMC9617183/) | Q1 2022 | Included |
| D2 | D | [10.2196/47321](https://doi.org/10.2196/47321) | [PMC10809068](https://pmc.ncbi.nlm.nih.gov/articles/PMC10809068/) and [corrigendum](https://pmc.ncbi.nlm.nih.gov/articles/PMC12117266/) | Q1 2024 | Included with corrigendum |
| D3 | D | [10.2196/44214](https://doi.org/10.2196/44214) | [PMC10837755](https://pmc.ncbi.nlm.nih.gov/articles/PMC10837755/) | Q1 2024 | Included |
| D4 | D | [10.2196/66762](https://doi.org/10.2196/66762) | [PMC12271965](https://pmc.ncbi.nlm.nih.gov/articles/PMC12271965/) | Q1 2025 | Included |
| D5 | D | [10.1007/s10664-022-10236-0](https://doi.org/10.1007/s10664-022-10236-0) | [PMC9643945](https://pmc.ncbi.nlm.nih.gov/articles/PMC9643945/) | Q1 2022 and 2023 | Included; volume year 2023 and online date 2022 documented |

### Final distribution

- By axis: A=5, B=5, C=5, D=5.
- By year: 2022=2, 2023=5, 2024=8, 2025=5.
- By declared and documentary-confirmed SJR quartile: Q1=18, Q2=2, Q3=0.

The annual category/quartile values are documented through the Zenodo SJR category-year panel and were subsequently confirmed through the human validation communicated by Mohammed.

## 4. Excluded and reserve records

### C5 — excluded from the final list

**Human guided empathetic AI agent for mental health support leveraging reinforcement learning-enhanced retrieval-augmented generation**, DOI [10.1016/j.cogsys.2025.101337](https://doi.org/10.1016/j.cogsys.2025.101337).

- DOI, title, authors, journal, volume, year, and declared SJR Q2 2025 in Artificial Intelligence were checked.
- OpenAlex reports a closed-access status and no repository copy.
- No public legal full text was found.
- No scientific result was extracted from the title or abstract.
- Final decision: exclude without further search; this does not prevent future authorized access outside the submitted review.

### C6 — conceptual reserve

Boit and Patil, 2025, **A Prompt Engineering Framework for Large Language Model-Based Mental Health Chatbots: Conceptual Framework**, DOI [10.2196/75078](https://doi.org/10.2196/75078), [PMC12594504](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594504/).

C6 is publicly accessible and its annual SJR Q1 2025 in Psychiatry and Mental Health is validated. It remains useful for prompts, risk detection, proposed retrieval, ethical filtering, and auditability. It is outside the final 20 because it contains no implemented retriever, test corpus, cohort, or empirical result. It remains a conceptual reserve.

### R1 — selected empirical RAG replacement

Kim, Kim, Ahn, and Lee, 2025, **LLM-Based Response Generation for Korean Adolescents: A Study Using the NAVER Knowledge iN Q&A Dataset with RAG**, DOI [10.4258/hir.2025.31.2.136](https://doi.org/10.4258/hir.2025.31.2.136), [PMC12086440](https://pmc.ncbi.nlm.nih.gov/articles/PMC12086440/).

Verified draft facts:

- journal article with public full text;
- *Healthcare Informatics Research*, ISSN 2093-3681/2093-369X;
- annual SJR **Q2 2025** in **Health Informatics**, source ID `21100242232`, documented in the Zenodo annual panel;
- 3,874 question-answer pairs from a public Korean youth cyber-counselling service;
- MiniLM embeddings, FAISS retrieval, top-3 documents, and GPT-4o mini generation;
- 781 test comparisons;
- automatic judge preferred RAG for relevance in 671/781 cases, empathy in 750/781, comprehensibility in 589/781, and practicality in 751/781;
- evaluation relied on another LLM rather than independent human judges.

R1 is the final replacement because it supplies empirical RAG evidence. Its automatic LLM judge and platform-specific scope remain explicit limitations.

## 5. Priority-case findings

### C4

C4 is a verified journal article, but the publicly accessible arXiv file is a submitted version, not the publisher version or an accepted manuscript. Its findings concern human-controlled writing assistance, not an autonomous assistant, RAG, or tool-using agent. Human approval is required before treating the manuscript as the full-text basis for extraction.

### C5, C6, and R1

C5 is excluded from the proposed list because no public legal full text was found and no scientific extraction can be validated. C6 remains an accessible conceptual fallback for safeguards, but provides no empirical RAG evaluation. R1 is proposed in the final 20 because its Q2 2025 SJR status in Health Informatics is documented and it provides a direct RAG/non-RAG comparison. Its automatic LLM judge and culturally specific Korean dataset remain important limitations.

### D2 corrigendum

The corrigendum adds Jonathan Baker as fifth author, adds affiliation and ORCID information, clarifies contributions, and updates conflict-of-interest information. It does not change the numerical results, log definitions, time windows, or statistical conclusions. The spelling Jonathan/Jonathon must be checked against the corrected publisher metadata; `references.bib` currently follows the updated Crossref spelling `Jonathan`.

### D5 publication year

D5 was published online on 8 November 2022 and assigned to volume 28, issue 1, in 2023. The final BibTeX uses `year = 2023` with a note preserving the 2022 online date.

### B2 and B3 overlap

B2 and B3 share four authors, Reddit, the 2019-2022 period, and `r/Depression`. Their initial Depression volumes are close. B3 then restricts the analysis to users overlapping `r/Depression` and `r/SuicideWatch`, while B2 compares Depression and Anxiety and studies COVID-related trends. Dataset overlap is plausible but not proven because snapshots and identifiers are unavailable. Proposed status: `overlap_possible_but_unproven`.

## 6. Scientific anomalies requiring human attention

- A1: abstract and Table 2 disagree on the 10/5 versus 9/6 split of label-construction approaches.
- A2: RSDD-Time is described as 598 posts in text and 598 users in a table.
- A3: article-type indexing differs from the review content; quality appraisal procedures are not reported.
- A4: three versus four classes, Mild versus Minimum, mixed metric scales, and conflicting transformer rankings.
- A5: likely CLPsych population typo, inconsistent feature count, incorrect precision/recall equations, and unclear split versus cross-validation.
- B3: 84,010 versus 84,101 Depression-post denominator.
- B4: 2.9 million total in the abstract versus larger totals implied by Table 1.
- C4: submitted manuscript versus closed publisher version.
- D2: Jonathan/Jonathon Baker spelling conflict in corrected records.
- D5: 2022 online versus 2023 volume year.

These anomalies are not silently corrected in the comparative grid.

## 7. Annual SJR evidence status

Direct automated access to the current SCImago pages returned HTTP 403. The 14 unique journal/year/category combinations in the proposed list were recouped from the institutional category-year panel by Dorado et al., West Visayas State University, deposited on Zenodo under DOI [10.5281/zenodo.22954453](https://doi.org/10.5281/zenodo.22954453). The panel states that it derives from official annual SCImago exports downloaded on 30 August 2026 and stores the source ID, raw annual filename, category, published quartile, SJR score, and checksum.

The documentary status `confirmed` below records the source-level verification. Mohammed communicated the corresponding human validation on 25 December 2026.

| Journal | Year | Category | SJR quartile | SJR score | Source ID / evidence | Documentary status |
|---|---:|---|---|---:|---|---|
| JMIR Mental Health | 2022 | Psychiatry and Mental Health | Q1 | 1.409 | `21101030407`, `scimagojr 2022.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21101030407&tip=sid) | confirmed |
| Journal of Medical Internet Research | 2022 | Health Informatics | Q1 | 1.992 | `23709`, `scimagojr 2022.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=23709&tip=sid) | confirmed |
| Journal of Medical Internet Research | 2023 | Health Informatics | Q1 | 2.020 | `23709`, `scimagojr 2023.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=23709&tip=sid) | confirmed |
| Scientific Reports | 2023 | Multidisciplinary | Q1 | 0.900 | `21100200805`, `scimagojr 2023.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21100200805&tip=sid) | confirmed |
| Nature Machine Intelligence | 2023 | Artificial Intelligence | Q1 | 5.940 | `21101007236`, `scimagojr 2023.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21101007236&tip=sid) | confirmed |
| Empirical Software Engineering | 2023 | Software | Q1 | 1.505 | `18650`, `scimagojr 2023.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=18650&tip=sid) | confirmed |
| Journal of Medical Internet Research | 2024 | Health Informatics | Q1 | 1.992 | `23709`, `scimagojr 2024.csv`; same SJR entry | confirmed |
| PeerJ Computer Science | 2024 | Computer Science (miscellaneous) | Q1 | 0.719 | `21100830173`, `scimagojr 2024.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21100830173&tip=sid) | confirmed; boundary flag in reconstructed check |
| JMIR Mental Health | 2024 | Psychiatry and Mental Health | Q1 | 1.882 | `21101030407`, `scimagojr 2024.csv`; same SJR entry | confirmed |
| JAMIA Open | 2024 | Health Informatics | Q1 | 1.085 | `21101023872`, `scimagojr 2024.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21101023872&tip=sid) | confirmed |
| JMIR mHealth and uHealth | 2024 | Health Informatics | Q1 | 1.787 | `21100893578`, `scimagojr 2024.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21100893578&tip=sid) | confirmed |
| Information (Switzerland) | 2025 | Information Systems | Q2 | 0.805 | `21100223111`, `scimagojr 2025.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21100223111&tip=sid) | confirmed |
| JMIR Mental Health | 2025 | Psychiatry and Mental Health | Q1 | 2.091 | `21101030407`, `scimagojr 2025.csv`; same SJR entry | confirmed |
| Journal of Medical Internet Research | 2025 | Health Informatics | Q1 | 2.109 | `23709`, `scimagojr 2025.csv`; same SJR entry | confirmed |
| Healthcare Informatics Research | 2025 | Health Informatics | Q2 | 0.663 | `21100242232`, `scimagojr 2025.csv`; [SJR](https://www.scimagojr.com/journalsearch.php?q=21100242232&tip=sid&exact=no) | confirmed; boundary flag in reconstructed check |

For D5, the alternative 2022 line is also documented as Q1 in Software, SJR 1.287. The final bibliography keeps the 2023 volume year and notes the 2022 online publication.

No JCR or CiteScore quartile was substituted for SJR.

## 8. Completeness of the comparative grid

- Rows finalized: 20/20 selected references.
- Core metadata: 20/20 validated.
- Access status: 20/20 validated.
- Study design, objective, and innovation/contribution: 20/20 reviewed.
- Data/method fields: 20/20 reviewed.
- Result fields: 20/20 reviewed; no empirical result is invented for a conceptual or review source.
- Source locations: 20/20 linked to section/table level when available.
- Limitations and project relevance: 20/20 retained in the final synthesis.
- Human validation communicated: 20/20.
- Annual SJR journal/year/category combinations: 15/15 documented and human-validated, including R1.

P4.2–P4.5 are finalized for the selected literature set. Source-paper anomalies remain visible as limitations rather than being silently corrected.

## 9. Human validation and final decisions

Mohammed BELEFQIH communicated the manual verification of the scientific readings and SCImago quartiles on 25 December 2026. The following decisions are recorded:

- C4 is retained; the consulted public file is identified as a submitted arXiv version corresponding to the journal article.
- C5 is excluded because no legally accessible full text was available for the project review.
- R1 is included as the empirical RAG replacement, Q2 2025 in Health Informatics.
- C6 is kept only as a conceptual reserve outside the final 20.
- B2 and B3 are retained as distinct contributions; possible source overlap remains disclosed.
- D2 uses the corrected author list with Jonathan Baker; the corrigendum is cited separately.
- D5 uses the 2023 volume year and records the online publication date of 8 November 2022.
- The final selection contains five articles per axis and 20 scientific articles in total.

The source anomalies listed in Section 6 are retained as critical-reading notes. Validation does not imply that inconsistent values in the original papers were resolved or rewritten.

## 10. Assistance statement

AI assistance was used to normalize metadata, locate public full texts, prefill factual extraction fields, identify conflicts, prepare BibTeX, and structure the comparative synthesis. Mohammed BELEFQIH communicated the human validation of full-text readings, quartiles, selection, and scientific interpretation. Mohammed BELEFQIH and Hamza OUTZMOURTE remain responsible for the final academic submission.

## 11. Concise reading sheets

The following sheets record the validated reading synthesis while preserving the documented limitations and source locations.

### A1 — Liu et al. (2022), `liu2022detecting`

- **Purpose/evidence:** systematic review of ML-based depression detection on social media; 418 records examined and 17 studies included.
- **Methods/result:** independent screening and NIH quality tool; body reports 13 supervised, 3 unsupervised, and 1 unspecified study; no common pooled metric.
- **Contribution/limits/source:** documents label heterogeneity and protocol diversity; abstract/Table 2 count conflict and generalization/privacy limits. Check PMC8924784, Search Strategy, Study Selection, Tables 1–3.

### A2 — Owen et al. (2024), `owen2024ai`

- **Purpose/evidence:** narrative review of 1999–2024 social-media mental-health AI, including Twitter, Reddit, and Facebook datasets.
- **Methods/result:** staged Google Scholar title search and synthesis of datasets, classical ML, transformers, and LLMs; no pooled effect.
- **Contribution/limits/source:** strong evidence on self-report, platform, demographic, and Western-source bias; RSDD-Time denominator conflict. Check PMC11607554, Literature Search and Selection Strategy, Table 2, Limitations.

### A3 — Shah et al. (2024), `shah2024mental`

- **Purpose/evidence:** comprehensive review of collection, preprocessing, representation, and classification; 589 records, 387 after deduplication, 150 retained.
- **Methods/result:** covers BoW, TF-IDF, Word2Vec, topic models, SVM, LR, NB, CNN, and RNN; no harmonized metric.
- **Contribution/limits/source:** closely matches the project's classical pipeline; quality appraisal and double extraction are not reported. Check PMC11623008, Survey Methodology, Figure 1, Table 3.

### A4 — Qasim et al. (2025), `qasim2025detection`

- **Purpose/evidence:** three-level Reddit depression-severity classification on 24,000 posts.
- **Methods/result:** TF-IDF n-grams, Sentence Transformers, and fine-tuned BERT-family models with 70/10/20 split; Table 6 reports RoBERTa global F1 0.91.
- **Contribution/limits/source:** useful contrast between severity and the project's binary convention; class naming/count, metric scale, and model-ranking conflicts require verification. Check publisher Sections 3.1–4.5 and Tables 2–6.

### A5 — Karamti and Mahmoud (2023), `karamti2023preprotective`

- **Purpose/evidence:** binary classification using three female-only Twitter-derived datasets, behavioral features, and word embeddings.
- **Methods/result:** CBOW/Skip-gram with classical and deep models; Table 6 reports DNN M7 accuracy 88.46% on General_Data.
- **Contribution/limits/source:** related to Word2Vec classification but weakly comparable because of derived labels, unclear language, incorrect metric equations, and protocol anomalies. Check PMC10492815, Dataset Acquisition, Tables 2–8.

### B1 — Kim et al. (2023), `kim2023subdomains`

- **Purpose/evidence:** linguistic and embedding analysis of 3,133,509 Reddit posts from 919,722 users across mental-health and control communities.
- **Methods/result:** LIWC, Sentence-BERT, cosine grouping, k-means, t-SNE, UMAP, and HDBSCAN; six-community k-means accuracy 52% and external mental-health/control k-means 89.1%.
- **Contribution/limits/source:** demonstrates that embeddings can encode source communities; labels are subreddit provenance, not diagnosis. Check PMC10722371, Methods, Tables 3–5 and 9, Figures 8, 11, 13.

### B2 — Zhu et al. (2023), `zhu2023covid`

- **Purpose/evidence:** temporal and thematic analysis of 652,452 Depression/Anxiety Reddit posts from 351,409 users, 2019–2022.
- **Methods/result:** LDA, Word2Vec lexicon expansion, TF-IDF k-means, factor analysis, and OLS; reported theme associations have low R² values 0.055 and 0.031.
- **Contribution/limits/source:** clarifies that Word2Vec may enrich lexicons rather than directly cluster documents; themes are lexicon-dependent and nonclinical. Check PMC10365637, Methods, Table 1, Discussion.

### B3 — Zhu et al. (2024), `zhu2024dynamics`

- **Purpose/evidence:** analysis of 25,022 users active in Depression and SuicideWatch communities and 154,843 posts.
- **Methods/result:** BERT similarity, GoEmotions, DistilBERT, BERTopic, UMAP, HDBSCAN, and c-TF-IDF; SI classifier accuracy increased from 0.62 to 0.73.
- **Contribution/limits/source:** relevant methods but predicted sensitive labels and possible overlap with B2 limit independence and transfer. Check PMC11129781, Methods, Results RQ1–RQ3, Table 1; verify 84,010/84,101 conflict.

### B4 — Bauer et al. (2024), `bauer2024suicidality`

- **Purpose/evidence:** embedding-based taxonomy of 30 Reddit communities with a comparison across 2010 and 2022 windows.
- **Methods/result:** BERT centroids, cosine assignment, Ward CAH, SVD, ProtoDash, and GPT-4 interpretation; 234,406/479,321 SuicideWatch posts were nearest their own centroid.
- **Contribution/limits/source:** directly relevant to centroid similarity and CAH, but exploratory and GPT-4-dependent; total corpus denominator is ambiguous. Check PMC11112053, Methods, Table 1, Figures 3–6.

### B5 — Ruocco et al. (2024), `ruocco2024platform`

- **Purpose/evidence:** links social-media text from two anonymized Canadian universities to domain-specific themes.
- **Methods/result:** GloVe, BERTopic, SBERT, LexRank, cosine thresholds, and medoids; four cross-university theme pairs exceeded 0.75.
- **Contribution/limits/source:** conceptually close to controlled theme retrieval; lacks corpus size, ground truth, baseline comparison, and human validation. Check PMC10799551, Methods Stages 1–4, Tables 1–2, Figure 3.

### C1 — Guo et al. (2024), `guo2024llm`

- **Purpose/evidence:** PRISMA systematic review of 40 LLM mental-health studies from 13,967 unique notices.
- **Methods/result:** double screening, third arbitrator, κ=0.84; 15/40 detection studies, 7/40 conversational agents, and 18/40 other uses.
- **Contribution/limits/source:** provides task and risk taxonomy; RAG is a future direction rather than common empirical evidence. Check PMC11530718, Methods, Figure 1, Results, future-work RAG paragraph.

### C2 — Scholich et al. (2025), `scholich2025therapists`

- **Purpose/evidence:** mixed-method comparison of 17 therapists and public chatbots on two scripted scenarios.
- **Methods/result:** scripted prompts, think-aloud, MULTI coding, and thematic analysis; chatbots averaged 1,414.9 words versus 392.5 for therapists, U=10, p=.002.
- **Contribution/limits/source:** useful communication and crisis-referral criteria; small scripted study, dated systems, no efficacy, RAG, or tools. Check PMC12138294, Methods, Tables 1–2.

### C3 — Campellone et al. (2025), `campellone2025safety`

- **Purpose/evidence:** two-week exploratory randomized comparison of generative and rule-based interventions in 160 adults.
- **Methods/result:** constrained prompts, filters, concerning-language detection, injection controls, and human review; 2,207/2,207 outputs passed predefined safeguards, with four undesirable behaviors observed.
- **Contribution/limits/source:** strong defense-in-depth example; short, underpowered, proprietary, and not clinical validation. Check PMC12144468, Trial Design, Technical Guardrails, Table 1, Discussion.

### C4 — Sharma et al. (2023), `sharma2023humanai`

- **Purpose/evidence:** randomized human–AI writing-assistance study with 300 TalkLife members, 139 Human+AI and 161 control.
- **Methods/result:** GPT-2-based reinforcement-learning suggestions under human control; measured empathy score 1.77 versus 1.48, reported +19.60%, p<10⁻⁵.
- **Contribution/limits/source:** supports human supervision, but not autonomous assistance or RAG; evidence was extracted from submitted arXiv version 2203.15144, not publisher full text. Check Methods, Figures 2–3, Safety/Privacy.

### R1 — Kim et al. (2025), `kim2025rag`

- **Purpose/evidence:** empirical RAG/non-RAG response comparison using 3,874 Korean youth counselling question-answer pairs.
- **Methods/result:** MiniLM 384D embeddings, FAISS/L2 top-3 retrieval, GPT-4o mini, 781 test cases; automatic judge preferred RAG for relevance 671/781, empathy 750/781, comprehensibility 589/781, and practicality 751/781.
- **Contribution/limits/source:** selected empirical RAG evidence; automatic LLM judge, one culture/platform/generator, and no independent human validation or crisis protocol. Check PMC12086440, Methods, Results, Table 4.

### D1 — Lipschitz et al. (2022), `lipschitz2022engagement`

- **Purpose/evidence:** scoping review of engagement reporting in 22 randomized digital-intervention studies.
- **Methods/result:** PRISMA-ScR and five-part engagement framework; uptake reported 14/22, usage 13/22, weekly profiles 5/22, and completion 11/22.
- **Contribution/limits/source:** supports explicit events, windows, and denominators; heterogeneous mobile depression interventions and no privacy focus. Check PMC9617183, Methods, Tables 1–3.

### D2 — Farrand et al. (2024), `farrand2024engagement`

- **Purpose/evidence:** log analysis of worry-management app use; 956 registered, 153 engaged, and 54 with pre/post outcomes.
- **Methods/result:** descriptive logs, paired tests, and regressions; 147/153 completed the lesson but only 50/153 performed Worry Time in-app.
- **Contribution/limits/source:** supports separate consultation, completion, substantive action, and follow-up events; no control and high attrition. Check PMC10809068, Tables 1–2; corrigendum PMC12117266 updates authorship/contributions, not results.

### D3 — White et al. (2024), `white2024tracking`

- **Purpose/evidence:** 12-week randomized remote-tracking trial with 100 former RADAR-MDD participants.
- **Methods/result:** weekly tasks, Fitbit, process Analytics, ITT/CACE; PHQ-8 completion was 69% control versus 68% intervention, p=.83.
- **Contribution/limits/source:** models explicit denominators and technical exclusions; experienced selected cohort, COVID context, and underpowered sample. Check PMC10837755, Methods, Tables 1, 3, 6, Figure 3.

### D4 — Lin et al. (2025), `lin2025privacy`

- **Purpose/evidence:** cross-sectional evaluation of 115 Chinese mental-health apps after 4,583 store results and deduplication.
- **Methods/result:** 61 privacy indicators, MARS ratings, and correlations; mean compliance 60.83%, MARS 3.41/5, r=.354 with p<.01.
- **Contribution/limits/source:** strong policy-audit categories, but evaluates declarations rather than observed technical flows. Check PMC12271965, Methods, Figures 1 and 3–5, appendices.

### D5 — Iwaya et al. (2023), `iwaya2023privacy`

- **Purpose/evidence:** static, dynamic, policy, and threat-model analysis of 27 high-popularity Android mental-health apps.
- **Methods/result:** MobSF, traffic/log/storage inspection, CLAUDETTE, PrivacyCheck, and LINDDUN; 20/27 critical risk, 15 stored personal data locally without encrypted databases, and 81.7% of contacted servers were third parties.
- **Contribution/limits/source:** strong rationale for local minimization and tracker exclusion; Android/Australia/high-popularity scope and subset denominators. Check PMC9643945, Methodology, Tables 2 and 5–7, Figures 8–13.
