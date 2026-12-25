# HotpotQA RAG System

A Retrieval-Augmented Generation (RAG) project built using the HotpotQA dataset.

The objective of this project is to understand and implement a RAG pipeline incrementally, starting with dense document retrieval and gradually extending it towards answer generation and end-to-end evaluation.

The implementation is being developed in stages, with an emphasis on understanding individual components, evaluating their performance, and identifying areas for improvement.

## 1. Architecture

The following diagram illustrates the current V1 dense retrieval
pipeline, from dataset preprocessing to retrieval evaluation.

![HotpotQA Dense Retrieval Architecture](docs/images/hotpotqa_rag_architecture.png)


### Current implementation – V1

```mermaid
flowchart TD
    A["HotpotQA Dataset"] --> B["Corpus Preprocessing"]
    B --> C["Sentence-level Corpus"]
    C --> D["BGE Embedding Model"]
    D --> E["FAISS Vector Index"]

    F["Input Question"] --> G["Query Embedding"]
    G --> H["Question-specific Candidate Filtering"]
    E --> H
    H --> I["Similarity Search"]
    I --> J["Top-K Retrieved Documents"]

    J --> K["Retrieval Evaluation"]
    L["Ground Truth Supporting Facts"] --> K
    K --> M["Precision@K, Recall@K, MRR@K"]
```

**Current scope:** Dense retrieval and retrieval evaluation. LLM-based answer generation is not yet implemented.

## 2. Technology Stack

- Python
- PyTorch
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- FAISS
- NumPy
- Pandas
- YAML

## 3. Repository Structure

```text
hotpotqa_rag/
│
├── dataset/
│   ├── Original/
│   ├── Processed/
│   └── Dataset_Preparation.ipynb
│
├── retriever/
│   ├── Config.yaml
│   │
│   ├── preprocess/
│   │   ├── embed_corpus.py
│   │   ├── build_index.py
│   │   └── build_question_index_map.py
│   │
│   ├── code/
│   │   └── query.py
│   │
│   └── evaluate/
│       └── evaluate_retriever.py
│
└── README.md
```

## 4. Implementation Progress

| Component | Status |
|---|---|
| HotpotQA dataset preprocessing | Completed |
| Sentence-level corpus construction | Completed |
| Dense embedding generation | Completed |
| FAISS index construction | Completed |
| Question-specific candidate mapping | Completed |
| Dense retrieval pipeline | Completed |
| Retrieval evaluation pipeline | Completed |
| Retrieval error analysis | In progress |
| LLM-based answer generation | Planned |
| End-to-end RAG evaluation | Planned |

## 5. Baseline Retrieval Performance

**Dataset:** HotpotQA distractor validation set  
**Embedding model:** BAAI/bge-small-en-v1.5  
**Vector dimension:** 384  
**Similarity search:** FAISS IndexFlatIP  
**Retrieval depth:** Top-5

| Metric | Baseline |
|---|---:|
| Precision@5 | 34.92% |
| Recall@5 | 73.57% |
| MRR@5 | 84.57% |

### Understanding the baseline

- **Precision@5:** Measures how many retrieved documents are relevant among the retrieved top-5 results.
- **Recall@5:** Measures how many of the ground-truth supporting facts are retrieved within the top-5 results.
- **MRR@5:** Measures how early the first relevant document appears in the ranked results.

These results represent the initial dense retrieval baseline. Further investigation is required before treating them as a fully verified benchmark.

## 6. Current Investigation
## Retrieval Error Analysis

The initial dense retrieval baseline identified 195 validation questions where no relevant supporting documents were retrieved in the Top-5 results.

A layer-by-layer investigation was conducted to understand the causes of retrieval failures:

- **Corpus and Ground-Truth Alignment:** Examined validation corpus construction and supporting-fact alignment.
- **Index Mapping:** Investigated mappings between corpus records, embedding positions, and FAISS vector IDs.
- **Candidate Filtering:** Verified question-specific candidate document filtering.
- **Retrieval Ranking:** Analysed supporting-evidence rankings and alternative query formulations.

The analysis highlighted limitations in dense retrieval, particularly when retrieving evidence involving specific entities and relationships across multiple supporting documents.

These findings motivated the investigation of lexical and hybrid retrieval approaches.

## 7. Planned Improvements

1. Complete BM25 retrieval implementation and evaluate it against the dense retrieval baseline.
2. Develop hybrid retrieval by combining dense and BM25 retrieval results.
3. Compare retrieval approaches using consistent validation datasets, candidate pools, and evaluation metrics.
4. Investigate iterative, evidence-informed retrieval to improve multi-hop evidence coverage.
5. Integrate an LLM for intermediate reasoning and final answer generation.
6. Evaluate generated answers using Exact Match and F1.
7. Evaluate evidence grounding and overall RAG pipeline performance.

## 8. Project Development Approach

This project follows an incremental, evaluation-driven development approach.

Each retrieval component is implemented and evaluated independently before integrating it into the larger RAG pipeline.

The original dense retrieval baseline is retained as a reference for measuring improvements. Subsequent approaches are evaluated using consistent datasets, candidate pools, and retrieval metrics.

**Current Milestone:** Dense Retrieval V1 completed with baseline evaluation and retrieval error analysis. BM25 retrieval implementation and evaluation are in progress, followed by hybrid retrieval.