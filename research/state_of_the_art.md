# Structured State-of-the-Art Material — Wellbeing Text Analytics

**Status:** Final P11.2 comparative synthesis. Human validation of the 20-article selection, scientific reading, and annual SJR quartiles was communicated by Mohammed BELEFQIH on 2026-12-25. Citation identifiers correspond to `references.bib`. Source anomalies and methodological limitations remain visible rather than being silently corrected.

## 1. Scope and comparison rules

The reviewed literature spans four connected areas: supervised classification of mental-health-related social-media text; representations, semantic similarity, and clustering; LLM assistants, safeguards, RAG, and human–AI collaboration; and measurement of engagement and privacy in digital mental-health systems.

Direct numerical comparison across studies is usually inappropriate. Corpora differ by platform, language, unit of analysis, label construction, sampling, and evaluation protocol. Review articles and primary studies are also different evidence types. The project therefore uses the literature to compare methodological choices and threats to validity rather than to create a cross-paper leaderboard.

The project convention `0 = Positive` and `1 = Negative` is operational and non-clinical. It must not be equated with depression diagnosis, severity, suicidal ideation, subreddit membership, or any other label used by the reviewed studies.

## 2. Axis A — Corpora, labels, and supervised classification

### 2.1 Label heterogeneity

The systematic review by Liu et al. included 17 studies and distinguished labels inferred by researchers, self-reported states, and community membership [liu2022detecting]. This diversity is central to comparability: models may learn different constructs even when all tasks are described as depression detection. The review did not provide a common pooled metric, and the detailed body and abstract contain a count discrepancy that must be checked before citation.

Owen et al. similarly describe social-media datasets whose labels may derive from self-reports, questionnaires, or control-group construction [owen2024ai]. Their review highlights platform bias, uncertain diagnosis dates, activity imbalance, and restricted demographic and cultural coverage. These concerns apply directly to the project's corpus because its official annotation procedure and exact label meaning remain incompletely documented.

Shah et al. identify recurrent pipeline components across 150 reviewed studies, including text cleaning, TF-IDF, Word2Vec, topic models, SVM, logistic regression, Naive Bayes, CNNs, and recurrent models [shah2024mental]. The diversity of datasets and protocols prevents a direct aggregation of their reported scores. This supports the project's decision to compare its nine classical configurations only on one fixed internal split.

### 2.2 Primary classification studies

Qasim et al. compare TF-IDF n-grams, Sentence Transformers, and fine-tuned transformer models on a three-level depression-severity task [qasim2025detection]. This task is not equivalent to the project's binary convention. The paper reports strong transformer performance, but several inconsistencies require human checking: three versus four classes, Mild versus Minimum terminology, mixed metric scales, and conflicting statements about the best transformer.

Karamti and Mahmoud combine behavioral and psycholinguistic features with CBOW or Skip-gram embeddings and several classical or deep classifiers [karamti2023preprotective]. Their study is technically related to binary classification, but transferability is limited by female-only samples, derived labels, unclear language reporting, evaluation ambiguity, and apparent errors in the printed precision and recall formulas.

### 2.3 Implication for the project

The literature supports the use of multiple representations and classifiers, but it also shows that performance is meaningful only relative to a clearly defined label and evaluation split. The project's historical result for TF-IDF with logistic regression should therefore be presented as agreement with its own corpus labels, not as clinical detection performance. The teacher-authorized binary scope should be stated explicitly, together with the difference from severity or diagnosis tasks.

## 3. Axis B — Representations, similarity, and clustering

### 3.1 Embeddings may capture source structure

Kim et al. analyse more than three million Reddit posts from mental-health and control communities using LIWC, Sentence-BERT, cosine-based grouping, k-means, UMAP, and HDBSCAN [kim2023subdomains]. Their results show that embeddings can separate communities or mental-health versus control sources. However, subreddit membership is a source label, not a verified diagnosis. For the project, this is evidence that clusters and similarity scores may reflect collection source or vocabulary conventions rather than latent wellbeing states.

Bauer et al. use BERT embeddings, subreddit centroids, cosine assignment, Ward hierarchical clustering, and SVD to describe relations among Reddit communities [bauer2024suicidality]. Their interpretation also uses GPT-4 and ProtoDash. The work is useful for understanding centroid-based similarity and CAH, but the interpretation is exploratory, the exact corpus denominator is ambiguous, and no external clinical validation is provided.

### 3.2 Word2Vec, TF-IDF, and topic discovery

Zhu et al. use Word2Vec to expand thematic lexicons and TF-IDF with k-means to analyse pandemic-related discourse [zhu2023covid]. Word2Vec does not directly create the final clusters in that study. The study illustrates how semantic expansion, manual theme construction, and clustering can be combined, while also showing that theme proportions depend strongly on lexicon design.

A second study by Zhu et al. combines BERT similarity, GoEmotions, DistilBERT, BERTopic, UMAP, HDBSCAN, and c-TF-IDF [zhu2024dynamics]. It examines users active in both Depression and SuicideWatch communities. B2 and B3 share authors, platform, period, and one community, so source-data overlap is plausible but not proven. They should not be treated automatically as independent replications.

Ruocco et al. connect social-media text to domain-specific themes through GloVe prefiltering, BERTopic, SBERT, LexRank, cosine similarity, and medoid selection [ruocco2024platform]. The approach is conceptually close to controlled retrieval or theme association, but it lacks a ground-truth evaluation, reports no corpus size, and relies on user-defined thresholds.

### 3.3 Implication for the project

The reviewed work supports the project's use of TF-IDF and Word2Vec as complementary representations. It also reinforces the decision to interpret K-means and CAH cautiously. Low silhouette scores in the project and the source-sensitivity documented in the literature mean that clusters should be described as geometric structures, not psychological profiles. The four educational themes used by the project's RAG and agent are controlled application categories; they are not the output of a validated supervised Word2Vec theme classifier.

## 4. Axis C — LLM assistants, RAG, agents, and safeguards

### 4.1 Evidence remains heterogeneous

Guo et al. include 40 studies in a systematic review of LLM applications in mental health [guo2024llm]. Fifteen studies concern text detection, seven conversational agents, and eighteen other applications. The review stresses heterogeneity, privacy, hallucination, bias, crisis handling, and the need for human supervision. RAG is discussed as a future direction rather than evaluated as a common intervention.

Scholich et al. compare public chatbots with therapists on two scripted scenarios [scholich2025therapists]. Chatbots produce longer responses and more suggestions, reassurance, and psychoeducation, while therapists request more elaboration. The study also identifies weaknesses in risk assessment and crisis referral. Its small sample and scripted design do not establish clinical effectiveness, but its communication criteria are relevant to the project's educational assistant.

### 4.2 Layered safeguards and human control

Campellone et al. compare a constrained generative intervention with a rule-based version in an exploratory randomized trial [campellone2025safety]. Their architecture combines prompt restrictions, content filters, concerning-language detection, structured interfaces, injection controls, and post-study human review. All 2,207 outputs passed predefined safeguards, although four undesirable behaviors were still observed. This distinction shows why a technical pass rate should not be treated as complete safety validation.

Sharma et al. evaluate a human-in-the-loop writing assistant for peer support [sharma2023humanai]. Their public arXiv file is a submitted version linked to the journal publication. The intervention keeps a human decision maker and improves measured expressed empathy in that setting. Transfer to an autonomous educational assistant is limited because the task, supervision, and platform differ.

### 4.3 Empirical RAG and remaining safeguards gap

The inaccessible C5 article was not used because no legal public full text was found. Boit and Patil's MIND-SAFE framework remains a useful conceptual reserve for prompts, risk detection, proposed retrieval, ethical filtering, and auditing, but it includes no implemented retriever, cohort, experiment, or measured result.

Kim et al. provide the selected empirical RAG study on a Korean youth question-answer dataset [kim2025rag]. Their pipeline combines MiniLM embeddings, FAISS top-3 retrieval, and GPT-4o mini generation. On 781 test comparisons, an automatic LLM judge preferred RAG over non-RAG for relevance in 671 cases, empathy in 750, comprehensibility in 589, and practicality in 751. These results provide direct RAG evidence, but the automatic judge, one cultural context, one platform, and absence of independent human evaluation limit transferability.

### 4.4 Implication for the project

The literature supports a defense-in-depth design rather than reliance on prompting alone. The project follows this direction through Python guardrails, closed identifiers, local retrieval, tool-argument validation, bounded execution, and fixed responses for sensitive requests. Its eight-resource RAG and ten agent scenarios remain small prototype evaluations. The corrected agent result should be reported alongside the initial failure, not as evidence of general safety or therapeutic capability.

## 5. Axis D — Engagement, Web Analytics, and privacy

### 5.1 KPI definitions require explicit denominators

Lipschitz et al. review 22 randomized studies and find inconsistent reporting of uptake, usage, weekly profiles, and completion [lipschitz2022engagement]. Their framework separates first use, usage level, duration, and completion, with the intervention-arm population as a clear denominator. This supports the project's explicit formulas for page views, sessions, feature runs, feedback, and errors.

Farrand et al. distinguish lesson completion from performing a substantive exercise in an application [farrand2024engagement]. Among 153 engaged users, 147 completed the Worry Time lesson while 50 performed it in the application. This distinction supports the project's decision to count a resource consultation only after an explicit in-app action. The corrigendum adds an author and updates contributions and conflict-of-interest information, without changing the numerical results [farrand2025correction].

White et al. report a 12-week randomized evaluation with explicit task-completion denominators and process metrics [white2024tracking]. The intervention did not improve the primary completion outcome. The study demonstrates the value of separating technical availability, task completion, subjective experience, and notification opening.

### 5.2 Policy statements and observed behavior are different evidence

Lin et al. evaluate 115 Chinese mental-health applications using privacy-policy and quality indicators [lin2025privacy]. Their results concern declared policies and interface-level quality, not independently observed network flows. This distinction is important when comparing governance statements with actual telemetry.

Iwaya et al. combine static and dynamic analysis of 27 Android applications [iwaya2023privacy]. They report third-party communication, local storage, logging, permissions, trackers, and policy issues. The work strongly supports local processing, data minimization, short retention, exclusion of advertising trackers, and a distinction between policy claims and technical behavior. Its mobile-app and Australian-store scope limits generalization to a local educational web application.

### 5.3 Implication for the project

The project should present its Web Analytics dashboard as a demonstration of transparent, local, minimized measurement. Synthetic events demonstrate KPI computation, not user behavior. Observed events and synthetic events must remain visibly separate. No claim about engagement, retention, or clinical outcomes is justified from the current local demonstration.

## 6. Cross-axis comparison

Several patterns recur across the four axes:

1. **Label validity is often weaker than model accuracy reporting.** Self-reports, community membership, lexicons, and model-generated labels are not interchangeable.
2. **Source shortcuts are a major risk.** Platforms, communities, and collection periods can be easier to recognize than the intended construct.
3. **Metrics require denominators and task definitions.** Classification accuracy, cluster quality, engagement, safety-pass rates, and privacy compliance cannot be merged into one notion of performance.
4. **LLM safeguards require layered controls.** Prompt rules, deterministic validation, crisis handling, human review, and auditability address different failure modes.
5. **Empirical RAG evaluation remains narrow.** The selected study provides a RAG/non-RAG comparison, but uses one Korean platform and an automatic LLM judge rather than independent human evaluation.
6. **Privacy requires technical verification.** Policy compliance and observed network or storage behavior are different forms of evidence.

## 7. Research gaps relevant to the project

The validated review suggests the following gaps:

- limited comparability of mental-health text labels across corpora;
- insufficient reporting of annotation validity and demographic coverage;
- weak external validation of clusters and discovered themes;
- few directly comparable evaluations separating LLM generation, retrieval, tools, and deterministic safeguards;
- limited independent human evaluation of RAG and tool-using agents;
- inconsistent definitions and denominators for engagement;
- incomplete alignment between privacy policies and measured data flows;
- limited work combining classical NLP, local LLM orchestration, minimized Analytics, and a transparent non-clinical scope in one educational prototype.

These gaps are literature-review hypotheses until Mohammed validates the underlying readings and interpretations.

## 8. Positioning of Wellbeing Text Analytics

The project combines a classical NLP pipeline, exploratory similarity and clustering, a constrained local assistant, a small educational RAG, a bounded two-tool agent, a Streamlit application, local Web Analytics, and an appraised classical-versus-LLM comparison. Its strongest contribution is integration and explicit separation of evidence types:

- historical corpus results;
- real local generations on prepared fictitious scenarios;
- mocked software tests;
- synthetic Web Analytics data;
- observed local Analytics events.

The project does not provide clinical validation, diagnosis, individual profiling, or evidence of real-world therapeutic effectiveness. Its binary labels are an instructor-approved project convention whose official corpus meaning remains uncertain. The four educational themes are implemented in the RAG and agent; they are not the output of a supervised thematic Word2Vec classifier.

## 9. Human validation record

Mohammed BELEFQIH communicated on 25 December 2026 that the annual SCImago quartiles and the scientific readings had been manually verified. The final selection contains exactly 20 scientific articles, five per axis. C4 is retained with its consulted submitted manuscript explicitly documented; C5 is excluded; R1 is included as the empirical RAG replacement; C6 remains a conceptual reserve outside the final 20. The D2 corrigendum and D5 online/volume-year distinction are preserved in the bibliography.

Documented anomalies in the source papers remain methodological limitations and are not silently rewritten. AI assistance was used for metadata normalization, public full-text location, factual pre-extraction, conflict detection, document structuring, and BibTeX preparation. Scientific responsibility and final academic approval remain with Mohammed BELEFQIH, Hamza OUTZMOURTE, and the group.
