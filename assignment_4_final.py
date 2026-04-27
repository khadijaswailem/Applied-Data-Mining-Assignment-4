# core dataset and data manipulation libraries
from datasets import load_dataset
import pandas as pd
# standard library utilities for json parsing, regex, serialization, and timing
import json, re, pickle, time
# progress bar utility for long-running loops
from tqdm import tqdm
# sentence-transformers for dense embeddings and cross-encoder reranking
from sentence_transformers import SentenceTransformer, CrossEncoder
# faiss for efficient approximate nearest-neighbor search
import faiss
import numpy as np
# flan-t5 model and tokenizer for query expansion and answer generation
from transformers import T5ForConditionalGeneration, T5Tokenizer
# bm25 for lexical (sparse) retrieval
from rank_bm25 import BM25Okapi
# os is used to check for cached files on disk before rebuilding from scratch
import os

#Task 1.1: Dataset Preparation
print("=" * 60)
print("TASK 1.1 Loading PopQA")
print("=" * 60)

#loading dataset and showing its structure 
dataset = load_dataset("akariasai/PopQA")
print(dataset)
print("\nRaw example:", dataset["test"][0])#data set loading output

# first 500 examples from the test split as evaluation subset
eval_subset = list(dataset["test"])[:500]

# deserialize possible_answers from json string to python list if needed
for item in eval_subset:
    if isinstance(item["possible_answers"], str):
        item["possible_answers"] = json.loads(item["possible_answers"])

# brief dataset structure summary & identification of fields
print(f"\nEval subset size : {len(eval_subset)}")
print(f"Fields           : {list(eval_subset[0].keys())}")
print(f"Example question : {eval_subset[0]['question']}")
print(f"Example answers  : {eval_subset[0]['possible_answers']}")


# Corpus
print("\n" + "=" * 60)
print("Building corpus")
print("=" * 60)



# load the corpus from disk if it was already built in a previous run
if os.path.exists("corpus.pkl"):
    print("Found saved corpus, loading from disk...")
    with open("corpus.pkl", "rb") as f:
        corpus = pickle.load(f)
    print(f"Corpus loaded: {len(corpus)} passages")
else:
    import wikipedia
    import time



    print("Building targeted corpus from PopQA entities...")

    CHUNK_WORDS = 100           # target words per passage
    OVERLAP_SENTS = 1           # sentences shared between consecutive chunks

    def chunk_text(title, text, base_id):
        """Split a Wikipedia article into overlapping ~100-word passages."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        passages, buf, buf_words = [], [], 0
        for sent in sentences:
            w = len(sent.split())
            buf.append(sent)
            buf_words += w
            if buf_words >= CHUNK_WORDS:
                passages.append({
                    "passage_id": f"{base_id}_p{len(passages)}",
                    "title": title,
                    "text": " ".join(buf)
                })
                buf = buf[-OVERLAP_SENTS:]   # keep overlap
                buf_words = sum(len(s.split()) for s in buf)
        if buf:
            passages.append({
                "passage_id": f"{base_id}_p{len(passages)}",
                "title": title,
                "text": " ".join(buf)
            })
        return passages

    corpus = []
    seen_titles = set()
    failed = 0

    for item in tqdm(eval_subset, desc="Fetching entity Wikipedia pages"):
        # PopQA stores the subject entity in the 'subj' field
        entity = item.get("subj", "") or item.get("question", "")
        if not entity or entity in seen_titles:
            continue
        seen_titles.add(entity)
        try:
            page = wikipedia.page(entity, auto_suggest=True, redirect=True)
            chunks = chunk_text(page.title, page.content,
                                f"wiki_{re.sub(r'[^a-z0-9]', '_', page.title.lower())}")
            corpus.extend(chunks)
            time.sleep(0.05)          # for the API to not be overloaded
        except Exception:
            failed += 1
            continue

    print(f"  Targeted passages: {len(corpus)}  (failed lookups: {failed})")

    # background stream
    print("Adding background Wikipedia passages (streaming)...")
    wiki_stream = load_dataset(
        "sentence-transformers/wikipedia-en-sentences",
        split="train",
        streaming=True
    )

    buf, buf_words, chunk_idx = [], 0, 0
    # stream wikipedia sentences and group them into fixed-size chunks
    for i, item in enumerate(wiki_stream):
        if chunk_idx >= 30000:        # 30 k background chunks 
            break
        sent = item["sentence"].strip()
        if len(sent.split()) < 5:
            continue
        buf.append(sent)
        buf_words += len(sent.split())
        if buf_words >= CHUNK_WORDS:
            corpus.append({
                "passage_id": f"bg_{chunk_idx}",
                "title": "",
                "text": " ".join(buf)
            })
            chunk_idx += 1
            buf, buf_words = [], 0

    print(f"  Background passages added: {chunk_idx}")
    print(f"  Total corpus size: {len(corpus)}")

    with open("corpus.pkl", "wb") as f:
        pickle.dump(corpus, f)
    print(f"Corpus saved: {len(corpus)} passages")

# extracting flat lists of texts and ids for easier indexing
passage_texts = [p["text"] for p in corpus]
passage_ids   = [p["passage_id"] for p in corpus]

print(f"\nSample passage:")
print(f"  ID   : {corpus[0]['passage_id']}")
print(f"  Title: {corpus[0]['title']}")
print(f"  Text : {corpus[0]['text'][:150]}...")


#Description of evaluation subset and retrieval corpus
#Evaluation subset:
#500 QA examples each example includes a subject, relation (property), and ground-truth object,
#along with a natural language question and multiple acceptable answers
#It is used to evaluate model performance allowing for synonym based matching

#Retrieval corpus:
#Wikipedia-style text passages each entry contains a passage_id, title, and text.
#Its the knowledge source from which relevant passages are retrieved to answer the evaluation questions.


#Task 1.2: Baseline Indexing and Dense Retrieval
print("\n" + "=" * 60)
print("TASK 1.2 Building FAISS dense index")
print("=" * 60)

# the bi-encoder model used to embed queries and passages into dense vectors
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

#I chose this model because it offers a good balance between performance and efficiency for dense retrieval tasks
#and its free and lightweight for my machine's computational ability

# loading the prebuilt faiss index and passage store if they exist on disk to save computation on reruns
if os.path.exists("wiki_index.faiss") and os.path.exists("passage_store.pkl"):
    print("Found saved FAISS index, loading from disk...")
    index = faiss.read_index("wiki_index.faiss")
    # passage_store maps each FAISS integer position like {"passage_id": ..., "text": ...}
    with open("passage_store.pkl", "rb") as f:
        passage_store = pickle.load(f)
    print(f"Index loaded: {index.ntotal} vectors")
else:
    print("Encoding corpus (this takes ~15-20 min on CPU)...")
    # encode all passages in batches to avoid memory overflow
    BATCH = 512
    all_embeddings = []
    for i in tqdm(range(0, len(passage_texts), BATCH), desc="Encoding"):
        embs = embed_model.encode(passage_texts[i:i+BATCH],
                                  show_progress_bar=False)
        all_embeddings.append(embs)

    # stack batched embeddings into a single matrix and normalize for cosine similarity via inner product
    embeddings = np.vstack(all_embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)#vector index for inner product similarity
    index.add(embeddings)

    # Explicitly co-store each FAISS position with its passage identifier and text
    passage_store = {
        i: {"passage_id": corpus[i]["passage_id"], "text": corpus[i]["text"]}
        for i in range(len(corpus))
    }

    faiss.write_index(index, "wiki_index.faiss")
    with open("passage_store.pkl", "wb") as f:
        pickle.dump(passage_store, f)
    print(f"Index saved: {index.ntotal} vectors, dim={dim}")#index statistics

# top-k dense retrieval function 
def dense_retrieve(query, k=5):
    # encode the query, normalize it, then search the faiss index for the k nearest passages
    q_emb = embed_model.encode([query]).astype("float32")
    faiss.normalize_L2(q_emb)
    scores, ids = index.search(q_emb, k)
    return [(passage_store[i]["passage_id"], passage_store[i]["text"]) for i in ids[0]]

#Examples of embedded & indexed passages
print("\n--- Example: Embedded Passage ---")
sample_text = passage_texts[0]
sample_emb = embed_model.encode([sample_text]).astype("float32")

print("Passage ID:", corpus[0]["passage_id"])
print("Text snippet:", sample_text[:120], "...")
print("Embedding shape:", sample_emb.shape)
print("First 5 embedding values:", sample_emb[0][:5])

print("\n--- Example: Indexed Passage Mapping ---")
print("FAISS index position 0 corresponds to:")
print("Passage ID:", corpus[0]["passage_id"])
print("Text snippet:", corpus[0]["text"][:120], "...")

#3 queries
print("\n--- Dense retrieval examples ---")
for item in eval_subset[:3]:
    print(f"\nQ: {item['question']}")
    for pid, text in dense_retrieve(item["question"], k=1):
        print(f"  [{pid}] {text[:120]}...")


#Task 1.3: Baseline Retrieval Evaluation
print("\n" + "=" * 60)
print("TASK 1.3 Baseline evaluation")
print("=" * 60)

#Recall@1,3,5, Precision@1,3,5, MRR
# Recall@1:
# Measures the fraction of queries where at least one relevant document appears in the top 1 result
# Shows how often the system retrieves a correct answer as the very first result

# Recall@3:
# Measures the fraction of queries where at least one relevant document appears in the top 3 results
# Indicates how well the system places relevant results near the top of the ranking

# Recall@5:
# Measures the fraction of queries where at least one relevant document appears in the top 5 results
# Reflects overall ability of the system to retrieve relevant items within a short list

# Precision@1:
# Measures whether the top 1 result is relevant or not
# Evaluates exactness of the single highest ranked prediction

# Precision@3:
# Measures the proportion of relevant documents among the top 3 retrieved results
# Shows how many of the top results are actually useful

# Precision@5:
# Measures the proportion of relevant documents among the top 5 retrieved results
# Evaluates ranking quality and noise in top retrieved items

# MRR (Mean Reciprocal Rank):
# Measures how early the first relevant document appears in the ranked list
# Higher score means relevant results are ranked closer to the top
# Computed as average of 1 / rank of first relevant result across all queries

# evaluation function that accepts retriever and computes recall, precision, and mrr
def evaluate_retriever(retriever_fn, questions, k_values=[1, 3, 5], desc="Evaluating"):
    metrics = {f"Recall@{k}":    [] for k in k_values}
    metrics.update({f"Precision@{k}": [] for k in k_values})
    mrr_scores = []

    for item in tqdm(questions, desc=desc):
        q         = item["question"]
        answers   = item["possible_answers"]
        retrieved = retriever_fn(q, k=max(k_values))

        # check whether each retrieved passage contains at least one gold answer
        hits = [any(a.lower() in text.lower() for a in answers)
                for _, text in retrieved]

        for k in k_values:
            metrics[f"Recall@{k}"].append(int(any(hits[:k])))
            metrics[f"Precision@{k}"].append(sum(hits[:k]) / k)

        # find the rank of the first relevant passage for mrr calculation
        first_hit = next((i + 1 for i, h in enumerate(hits) if h), None)
        mrr_scores.append(1 / first_hit if first_hit else 0.0)

    return {k: round(float(np.mean(v)), 4) for k, v in metrics.items()} | \
           {"MRR": round(float(np.mean(mrr_scores)), 4)}




baseline_metrics = evaluate_retriever(dense_retrieve, eval_subset,
                                      desc="Baseline dense")
print("\nBaseline dense retrieval metrics:")#baseline results for dense retrieval evaluation
print(pd.DataFrame([baseline_metrics]).to_string(index=False))#metric table for baseline results


#Task 2.1: Query Expansion
print("\n" + "=" * 60)
print("TASK 2.1 Query expansion")
print("=" * 60)

print("Loading flan-t5-base...")
t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
t5_model     = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
print("Model loaded.")


# llm based query rewriting (and some query expansion)
def expand_query(question):
    expanded = []

    # Type 1: strip possessive and question and make it as "George Rankin occupation"
    strip_question_words = re.sub(
        r"\b(what is|who is|where is|when did|what was|who was)\b",
        "", question, flags=re.IGNORECASE
    )
    keyword_query = re.sub(r"'s\b", "", strip_question_words).strip(" ?")
    if keyword_query and keyword_query.lower() != question.lower():
        expanded.append(keyword_query)

    # Type 2: extract subject name only "George Rankin" to serach by it 
    name_match = re.match(r"(?:what|who)\s+is\s+([\w\s]+?)(?:'s|\s+occupation|\s+born|\?|$)",
                          question, re.IGNORECASE)
    if name_match:
        name_query = name_match.group(1).strip()
        if name_query and name_query not in expanded:
            expanded.append(name_query)

    return expanded


# retrieve using all expanded query variants and fuse results via reciprocal rank fusion
def expanded_retrieve(question, k=5):
    queries = [question] + expand_query(question)
    rrf_scores = {}
    rrf_texts  = {}
    for q in queries:
        for rank, (pid, text) in enumerate(dense_retrieve(q, k=k*3)):
            rrf_scores[pid] = rrf_scores.get(pid, 0) + 1 / (60 + rank + 1)
            rrf_texts[pid]  = text
    top = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
    return [(pid, rrf_texts[pid]) for pid in top]


print("\n--- Query expansion examples ---")
for item in eval_subset[:3]:
    q   = item["question"]
    exp = expand_query(q)
    print(f"Original : {q}")#showing original question and expanded queries
    for e in exp:
        print(f"Expanded : {e}")
    print()

expansion_metrics = evaluate_retriever(expanded_retrieve, eval_subset,
                                       desc="Query expansion")
print("\nQuery expansion metrics:")
print(pd.DataFrame([expansion_metrics]).to_string(index=False))


#Task 2.2: Hybrid Search
print("\n" + "=" * 60)
print("TASK 2.2 Hybrid retrieval")
print("=" * 60)


# tokenize text by lowercasing and stripping punctuation for bm25 compatibility
def tokenize(text):
    return re.sub(r"[^\w\s]", "", text.lower()).split()


print("Building BM25 index...")
tokenized_corpus = [tokenize(t) for t in tqdm(passage_texts, desc="BM25 tokenize")]
bm25 = BM25Okapi(tokenized_corpus)#lexical retrieval index using BM25 algorithm  
print("BM25 index ready.")


# hybrid retrieval combining bm25 lexical scores and dense semantic scores via reciprocal rank fusion
def hybrid_retrieve(query, k=5, rrf_k=60):
    tokens      = tokenize(query)
    # get bm25 lexical scores for all passages and take the top candidates
    bm25_scores = bm25.get_scores(tokens)
    bm25_top    = np.argsort(bm25_scores)[::-1][:k * 4]

    q_emb = embed_model.encode([query]).astype("float32")#semantic retrieval using dense embeddings
    faiss.normalize_L2(q_emb)
    _, dense_ids = index.search(q_emb, k * 4)
    dense_top = dense_ids[0]

    #retrieves top k * 4 candidates to increase recall before fusion
    #as using more options improves hybrid performance 


    #RRF explanation:a method to combine multiple ranked lists (like BM25 and dense retrieval results) into a single ranking
    #It assigns a score to each item based on its rank in each list using the formula 1 / (k + rank)
    #where k is a tunable parameter that controls how much we penalize lower ranked items
    # reciprocal rank fusion to combine bm25 and dense results into a single ranked list
    rrf = {}#reciprocal rank fusion to combine BM25 and dense results
    for rank, idx in enumerate(bm25_top):
        rrf[int(idx)] = rrf.get(int(idx), 0) + 1 / (rrf_k + rank + 1)
    for rank, idx in enumerate(dense_top):
        rrf[int(idx)] = rrf.get(int(idx), 0) + 1 / (rrf_k + rank + 1)

    # sort passages by fused score descending and return the top k
    top_k = sorted(rrf, key=rrf.get, reverse=True)[:k]
    return [(passage_store[i]["passage_id"], passage_store[i]["text"]) for i in top_k]


print("\n--- Hybrid retrieval examples ---")
for item in eval_subset[:3]:
    print(f"\nQ: {item['question']}")
    for pid, text in hybrid_retrieve(item["question"], k=1):
        print(f"  [{pid}] {text[:120]}...")

hybrid_metrics = evaluate_retriever(hybrid_retrieve, eval_subset,
                                    desc="Hybrid retrieval")
print("\nHybrid retrieval metrics:")
print(pd.DataFrame([hybrid_metrics]).to_string(index=False))


#Task 2.3: Reranking
print("\n" + "=" * 60)
print("TASK 2.3 Reranking with cross-encoder")
print("=" * 60)

print("Loading cross-encoder...")
# cross encoder reranker scores each (query, passage) pair together for more accurate relevance estimation
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Reranker loaded.")


# rerank a set of candidate passages using the cross encoder and apply a name based token boost
def rerank(query, candidates, k=5):
    if not candidates:
        return []
    pairs  = [(query, text) for _, text in candidates]
    # score all query and passage pairs with the cross encoder in one batch
    scores = reranker.predict(pairs)
    # extract meaningful name tokens from the query to boost passages that mention the person
    name_tokens = set(re.sub(r"'s.*", "", query).lower().split()) - {
        "what", "is", "the", "who", "was", "are", "did", "a", "an"
    }
    boosted = []
    # add a score bonus proportional to how many name tokens appear in the passage
    for (pid, text), score in zip(candidates, scores):
        text_lower = text.lower()
        name_hit = sum(tok in text_lower for tok in name_tokens)
        boosted.append(((pid, text), score + 0.3 * name_hit))
    # sort by boosted score and return the top k passages
    ranked = sorted(boosted, key=lambda x: x[1], reverse=True)
    return [item for item, _ in ranked[:k]]

# full pipeline: retrieve a wide candidate set via hybrid search then rerank with the cross-encoder
def hybrid_reranked_retrieve(query, k=5):
    candidates = hybrid_retrieve(query, k=k * 10)
    return rerank(query, candidates, k=k)


print("\n--- Before vs after reranking (first question) ---")
q          = eval_subset[0]["question"]
before     = hybrid_retrieve(q, k=3)
after      = hybrid_reranked_retrieve(q, k=3)
print(f"Q: {q}")
print("Before reranking:")
for i, (pid, text) in enumerate(before):
    print(f"  {i+1}. [{pid}] {text[:100]}...")
print("After reranking:")
for i, (pid, text) in enumerate(after):
    print(f"  {i+1}. [{pid}] {text[:100]}...")

reranked_metrics = evaluate_retriever(hybrid_reranked_retrieve, eval_subset,
                                      desc="Hybrid + reranked")
print("\nHybrid + reranked metrics:")
print(pd.DataFrame([reranked_metrics]).to_string(index=False))

print("\n--- Retrieval Comparison (Part 2 summary) ---")
comparison = pd.DataFrame([
    {"System": "Dense baseline",             **baseline_metrics},
    {"System": "Dense + query expansion",    **expansion_metrics},
    {"System": "Hybrid (BM25 + dense, RRF)", **hybrid_metrics},
    {"System": "Hybrid + reranking",         **reranked_metrics},
]).set_index("System")
print(comparison.to_string())


#Task 3.1: Grounded Answer Generation
print("\n" + "=" * 60)
print("TASK 3.1 grounded answer generation")
print("=" * 60)


# generate a grounded answer for a question given a set of retrieved passages using flan-t5
def generate_answer(question, passages):
    context_parts = []
    # keeping each passage to 300 chars and labeling them [P1], [P2],... for evidence
    for i, (pid, text) in enumerate(passages):
        snippet = text[:300].replace("\n", " ")
        context_parts.append(f"[P{i+1}] {snippet}")
    context = " ".join(context_parts)

    prompt = (
        f"Answer the question using only the passages below. "
        f"Cite each passage you use as [P1], [P2], etc. "
        f"If the answer is not in the passages, say "
        f"'Not enough information.'\n\n"
        f"Passages: {context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    # tokenize the prompt and generate an answer using beam search
    inputs  = t5_tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=1024)
    outputs = t5_model.generate(**inputs, max_new_tokens=80,
                                num_beams=4, early_stopping=True)
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


print("Generating answers for 10 questions...")
results = []
for item in tqdm(eval_subset[:10], desc="Generating"):
    q        = item["question"]
    gold     = item["possible_answers"]
    passages = hybrid_reranked_retrieve(q, k=5)
    answer   = generate_answer(q, passages)
    results.append({"question": q, "gold": gold,
                    "answer": answer, "passages": passages})

print("\n--- 10 generated answers ---")
for r in results:
    print(f"\nQuestion : {r['question']}")
    print(f"Gold     : {r['gold']}")
    print(f"Answer   : {r['answer']}")
    for i, (pid, text) in enumerate(r["passages"]):
        print(f"  [P{i+1}] ({pid}) {text[:100]}...")
    print("-" * 60)


#Task 3.3: Error Analysis
print("\n" + "=" * 60)
print("TASK 3.3 — Error analysis")
print("=" * 60)


# classifying each generated answer as correct, abstained, incomplete, or incorrect
def label_answer(answer, gold_answers):
    answer_lower = answer.lower()
    if any(a.lower() in answer_lower for a in gold_answers):
        return "correct"
    elif "not enough information" in answer_lower:
        return "abstained"
    elif len(answer_lower.split()) < 3:
        return "incomplete"
    else:
        return "incorrect"


all_labeled = []
error_cases = []
# labeling each generated answer and keeping non-correct cases for error analysis
for r in results:
    label = label_answer(r["answer"], r["gold"])
    all_labeled.append(label)
    if label != "correct":
        error_cases.append({**r, "label": label})

from collections import Counter
print(f"\nLabel distribution: {dict(Counter(all_labeled))}")
print(f"Errors: {len(error_cases)} out of {len(results)}\n")

for case in error_cases[:5]:
    print(f"Question : {case['question']}")
    print(f"Label    : {case['label']}")
    print(f"Answer   : {case['answer']}")
    print(f"Gold     : {case['gold']}")
    top = case["passages"][0][1][:150] if case["passages"] else "none"
    print(f"Top pass : {top}...")
    print()


#Task 4.1: Self-Reflective RAG
print("\n" + "=" * 60)
print("TASK 4.1 — Self-reflective RAG")
print("=" * 60)


# self-reflection loop: critique the initial answer then revise it using the same passages
def self_reflect(question, passages, initial_answer):
    context = " ".join(
        f"[P{i+1}] {text[:200]}" for i, (_, text) in enumerate(passages)
    )

    # first asking the model to identify any problems with the initial answer
    critique_prompt = (
        f"Is this answer fully supported by the passages? "
        f"Passages: {context} "
        f"Question: {question} "
        f"Answer: {initial_answer} "
        f"Problems:"
    )
    inputs   = t5_tokenizer(critique_prompt, return_tensors="pt",
                            truncation=True, max_length=512)
    outputs  = t5_model.generate(**inputs, max_new_tokens=60)
    critique = t5_tokenizer.decode(outputs[0],
                                   skip_special_tokens=True).strip()

    # second revise the answer by addressing the identified problems if any
    revise_prompt = (
        f"Improve this answer by fixing: {critique} "
        f"Passages: {context} "
        f"Question: {question} "
        f"Improved answer with citations [P1],[P2]:"
    )
    inputs  = t5_tokenizer(revise_prompt, return_tensors="pt",
                           truncation=True, max_length=512)
    outputs = t5_model.generate(**inputs, max_new_tokens=80,
                                num_beams=4, early_stopping=True)
    revised = t5_tokenizer.decode(outputs[0],
                                  skip_special_tokens=True).strip()
    return critique, revised


print("\n--- Before vs after self-reflection ---")
for r in results[:3]:
    critique, revised = self_reflect(r["question"], r["passages"], r["answer"])
    print(f"Q        : {r['question']}")
    print(f"Before   : {r['answer']}")
    print(f"Critique : {critique}")
    print(f"After    : {revised}")
    print()


#Task 4.2: Comparative Evaluation
print("\n" + "=" * 60)
print("TASK 4.2 — Final comparison table")
print("=" * 60)


# final system: retrieve, generate an initial answer, reflect to refine it, then re-retrieve with the improved query
def reflected_retrieve(query, k=5):
    passages = hybrid_reranked_retrieve(query, k=k)
    initial  = generate_answer(query, passages)
    _, revised = self_reflect(query, passages, initial)
    # Append key answer terms to the original question instead of replacing it
    # if the revised answer differs from the initial one, augment the query with key terms from the revision
    if revised and revised.lower() != initial.lower():
        followup = query + " " + revised[:60]  # augmenting, not replacing
    else:
        followup = query
    return hybrid_reranked_retrieve(followup, k=k)
final_metrics = evaluate_retriever(reflected_retrieve, eval_subset,
                                   desc="Full system + reflection")

# final comparison table across all four retrieval systems
final_table = pd.DataFrame([
    {"System": "1. Dense baseline",             **baseline_metrics},
    {"System": "2. Dense + query expansion",    **expansion_metrics},
    {"System": "3. Hybrid + reranking",         **reranked_metrics},
    {"System": "4. Full system (+ reflection)", **final_metrics},
]).set_index("System")

print("\n=== Final Comparison Table ===")
print(final_table.to_string())
