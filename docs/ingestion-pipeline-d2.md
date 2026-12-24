# Ingestion pipeline design: D2

**Status:** built on the branch `claude/project-thread-nhobk0`, 24 December 2026, and waiting for review. All 50 companies are loaded in `filings-v2`: 5,490 chunks, each with a fingerprint and an embedding.

**Decision:** our code splits each filing into Items and chunks, and stores each chunk as its own document. OpenSearch fingerprints, embeds, indexes, filters, searches and ranks those chunks.

How far each claim has been checked is marked throughout:

- **Real filing:** run on Microsoft's 10-K filed 29 July 2026, with 10 questions and one run.
- **Samples:** run on OpenSearch 3.10.1 with small test filings.
- **Not tested:** available, but not tried.

## The pipeline

```mermaid
flowchart LR
  subgraph ours[Our code]
    A[Fetch from EDGAR] --> B[Clean HTML]
    B --> C[Split into Items]
    C --> D[Chunk each Item]
    D --> E[Add filing details]
  end
  subgraph os[OpenSearch]
    F[Fingerprint the text] --> G[Embed the text]
    G --> H[(Keyword index)]
    G --> I[(Vector index)]
  end
  E -->|one JSON document per chunk| F
  G <-->|connector| J[OpenAI embeddings]
```

| Step | Owner | How |
| --- | --- | --- |
| Fetch the latest 10-K and recent 8-Ks | Our code | `edgar.py` |
| Clean HTML, remove hidden XBRL and page headers | Our code | `html_to_text` in `items.py` |
| Split into Items, following pointers to exhibits | Our code | `items.py` |
| Chunk on paragraph breaks, up to 4,000 characters with 400 overlap | Our code | `chunking.py` |
| Fingerprint | OpenSearch | `fingerprint` ingest processor |
| Embed | OpenSearch | `semantic` field, calling OpenAI through a connector |
| Keyword and vector indexes | OpenSearch | Both come from the one `semantic` field |

## Why we chunk in our own code

OpenSearch can chunk text by itself. We chose not to use that because of the shape of a 10-K and because of how OpenSearch ranks.

### The shape of the data

- **It is large, noisy HTML.** Microsoft's 10-K is 8.6 million characters of HTML and about 377,000 characters of text. Loaded as raw HTML, about 10 of its 105 chunks were mostly hidden XBRL data.
- **Its meaning depends on the Item.** "Risk" in Item 1A (Risk Factors) is not the same evidence as "risk" in Item 7A (Market Risk). Analysts also cite by Item.
- **Companies lay Items out differently.** Some repeat the Item on every page, some use only section titles, and some point to an exhibit. We found no built-in OpenSearch function that recognises Items.
- **Items vary widely in length.** Legal Proceedings (Item 3) can be a short pointer to a note, while Risk Factors (Item 1A) runs for many pages. Long Items must be chunked; short ones should stay whole.

### What native chunking offers, and where it stops

| Native option | What it does | Why it is not enough here |
| --- | --- | --- |
| `text_chunking` processor | Cuts by tokens, by characters, or at a separator such as a paragraph break | Does not know Items, and does not pack paragraphs up to a size |
| `semantic` field with chunking on | Chunks and embeds from one field definition | Same limits, and chunks stay inside the parent document |

The second limit decided it. An ingest pipeline cannot turn one document into many, so native chunks stay nested inside their parent. OpenSearch's combined keyword and vector ranking then ranks the **parent**, not the chunk (samples). With one document per chunk, it ranks the chunks themselves.

**What this choice does not claim:** better answers. Native chunking also answered 10 of 10 questions on the real filing. We gain Item-level provenance, whole paragraphs where possible, and native ranking of chunks.

## What each chunk document holds

| Fields | Purpose |
| --- | --- |
| `chunk_id`, `chunk_no` | Stable ID: accession number, Item and chunk number |
| `ticker`, `company`, `cik`, `lei` | Company filters, and the link to ownership data later |
| `form`, `accession`, `filing_date`, `report_date`, `url` | Which filing it came from |
| `item`, `item_title` | Where in the filing it came from |
| `char_start`, `char_end` | Position in the cleaned Item text (new) |
| `source_sha256` | Fingerprint of the original EDGAR file (new) |
| `fingerprint` | Fingerprint of the chunk text, added by OpenSearch |
| `sensitivity`, `doc_type` | Access control, and room for analyst notes later |
| `text` | The exact chunk text |

A citation returns the chunk text with its filing, Item, position and fingerprint. The fingerprint must also be saved with the answer, because OpenSearch recalculates it on every reload.

## Keyword and vector indexes

**Both are kept, today and in D2, in the same OpenSearch index.** Every chunk can be found by its words and by its meaning.

| | Current index (`filings`) | D2 |
| --- | --- | --- |
| Keyword (lexical) | `text` field, English analyzer, BM25 scoring | The raw text of the `semantic` field, English analyzer, BM25 scoring |
| Also searched by keyword | `item_title` (double weight) and `company` | Same |
| Vector | `embedding` field, HNSW, cosine, Lucene engine | `text_semantic_info.embedding`, HNSW, cosine, Faiss engine (the default chosen by OpenSearch) |
| Exact filters | Ticker, form, Item, date, sensitivity | Same |
| Who creates the vector | Our code | OpenSearch |

The keyword index catches exact terms such as names, form numbers and "NOPA". The vector index catches the same idea in different words. On the real filing, D2's blended search returned the same top 5 chunks, in the same order, as the current search for all 10 questions.

## Index and pipeline definition

The field list, the pipeline and the reload behaviour below were checked on 3.10.1 (samples).

```json
PUT _ingest/pipeline/filings-fingerprint
{
  "processors": [
    { "fingerprint": { "fields": ["text"], "target_field": "fingerprint", "hash_method": "SHA-256@2.16.0" } }
  ]
}
```

```json
PUT filings-v2
{
  "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0,
                           "default_pipeline": "filings-fingerprint" } },
  "mappings": { "properties": {
    "chunk_id": { "type": "keyword" },       "doc_type": { "type": "keyword" },
    "sensitivity": { "type": "keyword" },    "cik": { "type": "keyword" },
    "lei": { "type": "keyword" },            "ticker": { "type": "keyword" },
    "company": { "type": "text", "fields": { "raw": { "type": "keyword" } } },
    "form": { "type": "keyword" },           "accession": { "type": "keyword" },
    "filing_date": { "type": "date" },       "report_date": { "type": "date" },
    "item": { "type": "keyword" },           "item_title": { "type": "text" },
    "chunk_no": { "type": "integer" },
    "char_start": { "type": "integer" },     "char_end": { "type": "integer" },
    "url": { "type": "keyword", "index": false },
    "source_sha256": { "type": "keyword" },  "fingerprint": { "type": "keyword" },
    "text": { "type": "semantic", "model_id": "<embedding model id>", "analyzer": "english",
              "skip_existing_embedding": true }
  } }
}
```

The embedding model must be registered in OpenSearch first. Its connector stores the OpenAI key inside OpenSearch. `app/analyst/model.py` does both.

### Reloading filings

- **Unchanged chunks are not embedded again.** Reloading the same chunks made no embedding calls, and changing one chunk made one call (samples).
- **Leftover chunks are deleted.** If a filing now produces fewer chunks, the old extras would stay. After each filing, we delete chunks with the same accession number whose IDs were not just loaded.
- **New versions go into a new index.** The assistant reads through an alias, so we can switch, or switch back, without downtime.

## Native functions that matter most for results

In order of expected value for this data. Only the first three have evidence on a real filing.

| Function | Why it should help | Evidence |
| --- | --- | --- |
| **Hybrid search** (keyword and vector together) | Filings mix exact terms with ideas phrased many ways | Real filing: expected evidence in the top 5 for 10 of 10 questions |
| **Filters inside the search** | Limits a question to a company, Item or period before ranking | Real filing: an Item 1C filter returned only Item 1C. Company and date filters have not been tried in D2 |
| **Score blending or RRF** | Decides which chunks the model sees | Real filing: no clear winner (below) |
| **Document-level security** | Hides restricted notes even if our code forgets a filter | Samples: worked with the `semantic` field and hybrid search |
| **Boosts for recency or Item** | Prefers the newest filing | Samples: runs, effect on quality unknown |
| **Reranking model** | Re-reads the top results against the question | Not tested. Needs another model and more memory |
| **Search Relevance plugin** | Compares ranking settings on a fixed question set | Installed in our image, not tested |

### Document-level security and vector search

Document-level security always hides restricted documents, but it does not always filter **before** the vector search. Tested on 3.10.1 with 5,000 restricted vectors close to the question and 200 public ones further away, asking for 10 results as a public-only user (Lucene and Faiss gave the same counts):

| Search | Results returned | Restricted results |
| --- | --- | --- |
| Vector search only, no filter in the query | 0 | 0 |
| Vector search with a `sensitivity` filter inside it | 10 | 0 |
| Hybrid search, no filter in the query | 10 | 0 |

So keep both: the security rule as the guarantee, and a `sensitivity` filter in every query so results are not lost. This test used plain vector fields, not the `semantic` field.

### Blending against RRF

| 10 questions, real filing | Blending, 30% keyword and 70% vector | RRF |
| --- | --- | --- |
| Expected evidence ranked first | 7 | 6 |
| Expected evidence in the top 5 | 10 | 9 |
| Questions answered | 9 | 10 |

Each gap is about one question. Keep blending as the default and make RRF a setting, then decide on a larger question set across all 50 companies.

### OpenAI against a Hugging Face model

Run on the same filing and 10 questions with `experiments/compare_embeddings.py`, using default blending. The Hugging Face model is `multi-qa-mpnet-base-dot-v1`, which OpenSearch runs itself. Its settings say 512 tokens, but its tokenizer cuts at 250, and we confirmed that OpenSearch's copy does the same (`experiments/measure_cutoff.py`).

| Model and chunk size | Evidence first | In the top 5 | In 20,000 characters of results | Load time | Meaning search, median |
| --- | --- | --- | --- | --- | --- |
| OpenAI, 4,000 | 7 | 10 | 10 | 2.8 s | 405 ms |
| OpenAI, 1,000 | 5 | 9 | 10 | 20.0 s | 317 ms |
| Hugging Face, 4,000 | 6 | 9 | 9 | 17.2 s | 266 ms |
| Hugging Face, 1,000 | 4 | 9 | 10 | 37.7 s | 110 ms |

- **Decision: keep OpenAI with 4,000-character chunks.** It ranked best, but the gaps are one to three questions.
- **All four answered every question**, given about 20,000 characters of passages each.
- **"First" and "top 5" favour large chunks**, because each one holds more text. With the same amount of text, small chunks did as well.
- **Hugging Face with 1,000-character chunks is a workable local option.** With 4,000, the model read only 43% of the text: 59 of 68 chunks were cut, after about 1,400 characters. The employee count sat past the cut, so meaning search missed it, and keyword search brought it back. With 1,000, 1 of 239 chunks was cut.
- **A local model needs more memory than we give OpenSearch.** With the 1 GB heap, OpenSearch refused some calls while the model was loaded.

### Tried and left out

- **Semantic highlighter:** marked the expected evidence for 3 of 10 questions, took about 15 seconds each, and crashed on one passage.
- **Keyword highlighting:** worked well (8 of 10) but is a reading aid. Citations use the exact chunk instead.

## Known limits

- Provenance refers to our cleaned text, not the original page layout. `source_sha256` ties it back to the original file.
- Fixed in this build: table cells could run together, and the agent saw only the first 1,800 characters of a chunk.
- An answer can be split across chunks. With 5 chunks, blending missed share repurchases and dividends because the dividend total was in a chunk outside the top 5. With about 20,000 characters it found both. The assistant uses 8 chunks (`TOP_K`).
- Five companies (Intel, Citi, McDonald's, GE, Honeywell) have a missing or tiny Item 1, so their business descriptions can't be searched. The original pipeline has the same gap.
- "Which companies..." questions can miss some. Asked which banks mention sanctions risk, the assistant named five but missed JPMorgan, whose passage is in the index.

## Still to decide

1. Blending or RRF, using a larger question set.
2. Chunk size. On one filing, 1,000 characters was not better than 4,000. Other sizes are untested.
3. Whether a reranking model is worth its memory and time.
