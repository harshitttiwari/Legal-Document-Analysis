# tune_chunk.py
"""
Grid-search hyperparameter tuner for PDF chunking (chunk_size, chunk_overlap, k)
evaluated against grounded + noisy queries on laws.pdf or puttaswamy_judgment.pdf.
Uses an in-memory Chroma instance so ./chroma_db is never modified.
"""
import argparse
import math
import os
import time
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from vectordb import DEFAULT_RERANK_MODEL, hybrid_rerank_search, tokenize
from pdf_loader import MARKDOWN_SEPARATORS

DEFAULT_PDF_PATH = "laws.pdf"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# Hyperparameter grid
CHUNK_SIZES = [500, 800, 1000, 1200, 1500]
CHUNK_OVERLAPS = [100, 200, 300]
TOP_K_VALUES = [3, 5]

# 22 ground-truth queries from laws.pdf (mix of clean, paraphrased, and noisy/typo queries)
# page is 0-indexed (matches PyMuPDF4LLMLoader metadata["page"])
LAWS_EVAL_DATASET = [
    # --- Clean / direct factual queries ---
    {
        "query": "What is the Supreme Court case number and term for Google v. Oracle?",
        "expected_pages": [0, 4],
        "expected_keywords": ["18–956", "18-956", "october term, 2020"],
    },
    {
        "query": "How much revenue did Android sales produce as of 2015?",
        "expected_pages": [12],
        "expected_keywords": ["42 billion"],
    },
    {
        "query": "In what year did Oracle Corporation acquire Sun?",
        "expected_pages": [12],
        "expected_keywords": ["2010"],
    },
    {
        "query": "How many Java API packages did Oracle allege Google copied?",
        "expected_pages": [12],
        "expected_keywords": ["37 packages"],
    },
    {
        "query": "What does 17 U.S.C. section 102(b) exclude from copyright protection?",
        "expected_pages": [16],
        "expected_keywords": ["102(b)", "principle, or discovery", "ideas"],
    },
    {
        "query": "What is a method call in the Sun Java API, and what example package is given?",
        "expected_pages": [8, 25],
        "expected_keywords": ["method call", "java.lang"],
    },
    {
        "query": "What three components does the Appendix say the Android software platform includes?",
        "expected_pages": [40],
        "expected_keywords": ["operating system", "core libraries", "virtual machine"],
    },
    {
        "query": "Approximately how many methods were in the Java 2 Platform Standard Edition library?",
        "expected_pages": [45],
        "expected_keywords": ["30,000 methods"],
    },
    {
        "query": "Under which Federal Rule of Civil Procedure did Justice Thomas analyze the jury verdict?",
        "expected_pages": [50],
        "expected_keywords": ["50(b)"],
    },
    {
        "query": "Which case did Justice Thomas cite regarding licensing potential markets for a book author?",
        "expected_pages": [55],
        "expected_keywords": ["campbell", "acuff-rose"],
    },
    # --- Paraphrased / noisy / typo queries ---
    {
        "query": "why cant copyright protect ideas only expression sheldon case",
        "expected_pages": [16],
        "expected_keywords": ["sheldon", "expression"],
    },
    {
        "query": "andorid revnue 2015 billion dolars",
        "expected_pages": [12],
        "expected_keywords": ["42 billion"],
    },
    {
        "query": "does syllabus count as part of supreme court opinion detroit timber",
        "expected_pages": [0],
        "expected_keywords": ["detroit timber", "no part of the opinion"],
    },
    {
        "query": "what did microsoft and 83 computer scientists say in amici briefs",
        "expected_pages": [30],
        "expected_keywords": ["microsoft", "83 computer scientists"],
    },
    {
        "query": "smartphones vs feature phones sun business challenges",
        "expected_pages": [35],
        "expected_keywords": ["feature phones", "smartphones"],
    },
    {
        "query": "what is declaring code vs implementing code google wrote",
        "expected_pages": [25],
        "expected_keywords": ["implementing programs", "method call"],
    },
    {
        "query": "why fair use wont hurt copyright protection for programmers investment",
        "expected_pages": [2],
        "expected_keywords": ["investment of users", "fair use"],
    },
    {
        "query": "justice thomas dissent verbatim copying heart of oracle work harper",
        "expected_pages": [60],
        "expected_keywords": ["verbatim", "harper", "focal points"],
    },
    {
        "query": "how oracle made money charging manufacturers fee for java devices",
        "expected_pages": [45],
        "expected_keywords": ["charging manufacturers", "fee"],
    },
    {
        "query": "software platform diagram appendix A computer system",
        "expected_pages": [40],
        "expected_keywords": ["computer system diagram", "software platform"],
    },
    {
        "query": "mixed question of fact and law fair use jury finding",
        "expected_pages": [50],
        "expected_keywords": ["mixed question of fact and law"],
    },
    {
        "query": "distinguish expressive and functional features computer code fair use purpose",
        "expected_pages": [20],
        "expected_keywords": ["expressive and functional", "context-based"],
    },
]

# 25 ground-truth queries from puttaswamy_judgment.pdf across all 3 opinions
# page is 0-indexed (matches PyMuPDF4LLMLoader metadata["page"])
PUTTASWAMY_EVAL_DATASET = [
    # --- Privacy doctrine and constitutional standards ---
    {
        "query": "What three distinct aspects of the fundamental right to privacy did the Court identify, covering the body, personal information and personal choice?",
        "expected_pages": [125, 127],
        "expected_keywords": ["physical body", "informational privacy", "privacy of choice"],
    },
    {
        "query": "What kinds of personal traits can seemingly unrelated digital traces reveal once they are aggregated, according to the discussion of informational privacy?",
        "expected_pages": [150],
        "expected_keywords": ["food habits", "health", "sexual preferences", "political affiliation"],
    },
    {
        "query": "Why did the judgment say data mining, metadata and Internet-of-Things data can create privacy risks beyond what a person knowingly shares?",
        "expected_pages": [150, 151],
        "expected_keywords": ["new knowledge", "metadata", "internet of things", "could not disclose"],
    },
    {
        "query": "What are the negative and positive dimensions of privacy in the Court's synthesis, and what does each require of the State?",
        "expected_pages": [164],
        "expected_keywords": ["negative content", "positive content", "intrusion", "protect the privacy"],
    },
    {
        "query": "What requirements must a State intrusion into privacy satisfy under Article 21, and what procedural protection must the authorising law provide?",
        "expected_pages": [170],
        "expected_keywords": ["existence of law", "legitimate aim", "proportionality", "procedural guarantees"],
    },
    {
        "query": "Which four stages did the lead opinion use to test the proportionality of the Aadhaar measure?",
        "expected_pages": [548],
        "expected_keywords": ["legitimate goal", "suitability", "necessity", "balancing"],
    },
    {
        "query": "How did the Court frame the balancing exercise between informational privacy and welfare entitlements such as food, shelter and employment?",
        "expected_pages": [550, 551],
        "expected_keywords": ["right to food, shelter and employment", "right to privacy", "human dignity", "biometric information"],
    },

    # --- Aadhaar architecture and authentication ---
    {
        "query": "What architectural safeguards did the lead opinion rely on to reject the claim that Aadhaar creates a surveillance state?",
        "expected_pages": [540, 541, 542],
        "expected_keywords": ["purpose blind", "silos", "Yes or No", "merging of silos is prohibited"],
    },
    {
        "query": "Does UIDAI know where an Aadhaar authentication happened, the IP or GPS location, or the purpose of the transaction? Which section bars collection of the purpose?",
        "expected_pages": [541, 542],
        "expected_keywords": ["IP address", "GPS location", "purpose of authentication", "Section 32(3)"],
    },
    {
        "query": "How do Registered Devices prevent previously stored biometric data from being replayed during Aadhaar authentication?",
        "expected_pages": [541],
        "expected_keywords": ["Registered Devices", "live", "signing", "encryption", "replay"],
    },
    {
        "query": "If an older person or someone with damaged fingers or blindness cannot complete Aadhaar authentication, can the welfare benefit be stopped? What alternative did the Court require?",
        "expected_pages": [552, 553],
        "expected_keywords": ["alternate methods", "no deserving person", "failure of authentication", "blindness"],
    },
    {
        "query": "Can CBSE, NEET, JEE or UGC insist on Aadhaar in the same way as a welfare scheme? Where did the Court draw the Section 7 boundary for 'benefits' and 'services'?",
        "expected_pages": [554],
        "expected_keywords": ["welfare schemes", "Consolidated Fund of India", "CBSE", "NEET", "JEE", "UGC"],
    },
    {
        "query": "Does a child remain enrolled in Aadhaar automatically after turning 18? What parental-consent and exit option did the Court require?",
        "expected_pages": [554, 555],
        "expected_keywords": ["consent of their parents/guardian", "age of majority", "option to exit"],
    },
    {
        "query": "How long may Aadhaar authentication records be retained, and what longer archiving period under Regulation 27 did the Court invalidate?",
        "expected_pages": [544, 557],
        "expected_keywords": ["six months", "five years", "Regulation 27"],
    },
    {
        "query": "What procedural condition did the lead opinion add to Section 33(1) before identity or authentication information can be disclosed under a qualifying court order?",
        "expected_pages": [557, 558],
        "expected_keywords": ["District Judge", "opportunity of hearing", "higher court"],
    },
    {
        "query": "Although national-security disclosure was not rejected in principle, why did the Court strike down the existing Section 33(2), and what safeguards did it suggest for a replacement?",
        "expected_pages": [558],
        "expected_keywords": ["higher than the rank of a Joint Secretary", "Judicial Officer", "sitting High Court Judge", "struck down"],
    },
    {
        "query": "What change did the lead opinion say Section 47 needed so an Aadhaar holder whose rights were violated could initiate an offence complaint?",
        "expected_pages": [558, 559],
        "expected_keywords": ["individual/victim", "complaint", "Authority"],
    },
    {
        "query": "Can a private company demand Aadhaar authentication just because its user agreement says so? Why did the lead opinion invalidate that part of Section 57?",
        "expected_pages": [559, 560],
        "expected_keywords": ["contract", "commercial exploitation", "biometric and demographic information", "unconstitutional"],
    },

    # --- Major constitutional outcomes ---
    {
        "query": "Why did the lead opinion uphold the Aadhaar Act as a Money Bill despite objections that some provisions went beyond Section 7?",
        "expected_pages": [561, 562, 563, 564],
        "expected_keywords": ["Section 7", "Consolidated Fund of India", "incidental in nature", "Money Bill"],
    },
    {
        "query": "How did the lead opinion resolve the privacy challenge to Section 139AA Aadhaar-PAN linking, and which three-part test did it apply?",
        "expected_pages": [564],
        "expected_keywords": ["Binoy Viswam", "legitimate State interest", "proportionality", "all these tests are satisfied"],
    },
    {
        "query": "Why did the Court treat mandatory Aadhaar-bank linking as disproportionate, especially when existing account holders could have their accounts deactivated?",
        "expected_pages": [565],
        "expected_keywords": ["banking details", "deactivated", "proportionality", "property"],
    },
    {
        "query": "The telecom circular required Aadhaar-SIM linking. What legal defect made the Court quash the 23 March 2017 circular?",
        "expected_pages": [566],
        "expected_keywords": ["not backed by any law", "illegal and unconstitutional", "quashed"],
    },

    # --- Justice D.Y. Chandrachud's dissent ---
    {
        "query": "Why did Justice D.Y. Chandrachud reject Section 59 as a retrospective cure for biometric enrolments carried out between 2009 and 2016?",
        "expected_pages": [999, 1000],
        "expected_keywords": ["absence of enabling legislation", "notification of 2009 did not authorize", "absence of safeguards", "informed consent"],
    },
    {
        "query": "Why did Justice D.Y. Chandrachud conclude that the Aadhaar Act could not validly be passed as a Money Bill, and what constitutional role of the Rajya Sabha was at stake?",
        "expected_pages": [1027, 1028, 1029, 1032, 1033],
        "expected_keywords": ["Article 110(1)", "only provisions", "Rajya Sabha", "bicameralism", "basic structure"],
    },

    # --- Justice Ashok Bhushan's separate opinion ---
    {
        "query": "How did Justice Ashok Bhushan's conclusions differ from the lead opinion on PMLA Rule 9 and Section 47's restriction on individual complaints?",
        "expected_pages": [558, 559, 1442, 1443, 1444],
        "expected_keywords": ["Rule 9", "not unconstitutional", "Section 47", "individual", "initiate any criminal process"],
    },
]

# 22 ground-truth queries from warhol_v_goldsmith.pdf (mix of clean and noisy/paraphrased queries)
# page is 0-indexed (matches PyMuPDF4LLMLoader metadata["page"])
WARHOL_EVAL_DATASET = [
    {"query": "What was the Supreme Court case number and decision date for Andy Warhol Foundation v. Goldsmith?", "expected_pages": [0, 45, 51], "expected_keywords": ["21-869", "21–869", "may 18, 2023"]},
    {"query": "What did the District Court and Court of Appeals rule on AWF fair use defense under 17 U.S.C. section 107?", "expected_pages": [1], "expected_keywords": ["summary judgment", "court of appeals reversed"]},
    {"query": "How much did Vanity Fair pay Lynn Goldsmith for the one-time license of her Prince photo?", "expected_pages": [7], "expected_keywords": ["$400", "one time"]},
    {"query": "In what year did Newsweek hire Lynn Goldsmith to photograph Prince Rogers Nelson?", "expected_pages": [8], "expected_keywords": ["1981", "newsweek"]},
    {"query": "When did Lynn Goldsmith first learn about the Prince Series and Orange Prince?", "expected_pages": [10], "expected_keywords": ["2016", "orange prince"]},
    {"query": "How much did People magazine pay Goldsmith for its Celebrating Prince special collector edition?", "expected_pages": [12], "expected_keywords": ["$1,000", "celebrating prince"]},
    {"query": "What central question does the first fair use factor ask according to Campbell?", "expected_pages": [2, 20], "expected_keywords": ["supersede", "further purpose"]},
    {"query": "Why did the Majority conclude that AWF 2016 licensing of Orange Prince weighed against fair use?", "expected_pages": [30], "expected_keywords": ["substantially the same purpose", "commercial nature"]},
    {"query": "Which Justices joined Justice Gorsuch concurring opinion?", "expected_pages": [45], "expected_keywords": ["jackson", "gorsuch"]},
    {"query": "Which Justice joined Justice Kagan in her dissenting opinion?", "expected_pages": [51], "expected_keywords": ["chief justice", "kagan"]},
    {"query": "why district court said each prince series immediately recognizable as warhol", "expected_pages": [15], "expected_keywords": ["immediately recognizable", "larger-than-life"]},
    {"query": "commercial nature vs different purpose first factor fair use balance", "expected_pages": [25], "expected_keywords": ["highly similar purposes", "commercial nature"]},
    {"query": "dissent interpretive error campbell paraphrase about parody", "expected_pages": [35], "expected_keywords": ["interpretive error", "parody"]},
    {"query": "satire stand on its own two feet requires justification borrowing", "expected_pages": [40], "expected_keywords": ["stand on its own", "borrowing"]},
    {"query": "dissent misses forest for tree ignores value of original works", "expected_pages": [42], "expected_keywords": ["forest for a tree", "original works"]},
    {"query": "vanity fair conde nast editor thought experiment goldsmith photo vs warhol", "expected_pages": [60], "expected_keywords": ["thought experiment", "conde nast", "condé nast"]},
    {"query": "rap song sold for profit google two terms ago campbell factor 1", "expected_pages": [65], "expected_keywords": ["rap song", "google"]},
    {"query": "webster third dictionary definition of character in fair use dissent", "expected_pages": [70], "expected_keywords": ["webster", "essential nature"]},
    {"query": "why kagan dissent warns majority impedes artistic pursuits public loses", "expected_pages": [75], "expected_keywords": ["artistic pursuits", "public loses"]},
    {"query": "manet olympia 1863 rauschenberg lichtenstein mitchell foundations brief", "expected_pages": [82], "expected_keywords": ["olympia", "rauschenberg"]},
    {"query": "justice story iterative processes knowledge accumulates art flourishes", "expected_pages": [85], "expected_keywords": ["justice story", "art flourishes"]},
    {"query": "syllabus no part of opinion reporter of decisions warhol goldsmith", "expected_pages": [0], "expected_keywords": ["no part of the opinion", "reporter of decisions"]},
]

EVAL_DATASETS = {
    "laws.pdf": LAWS_EVAL_DATASET,
    "puttaswamy_judgment.pdf": PUTTASWAMY_EVAL_DATASET,
    "warhol_v_goldsmith.pdf": WARHOL_EVAL_DATASET,
}

def is_hit(doc, item) -> bool:
    """Strict hit check: chunk must come from an expected page AND contain an expected keyword."""
    page = doc.metadata.get("page")
    text = doc.page_content.lower()
    page_ok = page in item["expected_pages"]
    kw_ok = any(kw.lower() in text for kw in item["expected_keywords"])
    return page_ok and kw_ok

def evaluate_config(
    raw_docs,
    embeddings,
    eval_dataset: list[dict],
    chunk_size: int,
    chunk_overlap: int,
    max_k: int,
    use_hybrid: bool = False,
    reranker: CrossEncoder = None,
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=MARKDOWN_SEPARATORS,
    )
    chunks = splitter.split_documents(raw_docs)

    client = chromadb.EphemeralClient()
    collection_name = f"tune_{chunk_size}_{chunk_overlap}"
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name=collection_name,
    )
    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks]) if use_hybrid else None

    hits_at_k = {k: 0 for k in TOP_K_VALUES}
    reciprocal_ranks = []
    precisions_at_5 = []
    ndcgs_at_5 = []

    for item in eval_dataset:
        results = hybrid_rerank_search(
            vectordb=vectordb,
            query=item["query"],
            k=max_k,
            bm25=bm25,
            docs=chunks if use_hybrid else None,
            reranker=reranker,
        )
        rels = [1 if is_hit(doc, item) else 0 for doc in results[:5]]
        first_rank = next((idx for idx, r in enumerate(rels, start=1) if r == 1), None)

        for k in TOP_K_VALUES:
            if first_rank is not None and first_rank <= k:
                hits_at_k[k] += 1
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)

        num_rel = sum(rels)
        precisions_at_5.append(num_rel / 5.0)
        if num_rel > 0:
            dcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(rels, start=1))
            idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, num_rel + 1))
            ndcgs_at_5.append(dcg / idcg)
        else:
            ndcgs_at_5.append(0.0)

    client.delete_collection(collection_name)

    n = len(eval_dataset)
    metrics = {f"hit@{k}": hits_at_k[k] / n for k in TOP_K_VALUES}
    metrics["mrr"] = sum(reciprocal_ranks) / n
    metrics["precision@5"] = sum(precisions_at_5) / n
    metrics["ndcg@5"] = sum(ndcgs_at_5) / n
    metrics["num_chunks"] = len(chunks)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Grid-search chunking & embedding tuner.")
    parser.add_argument("--pdf", type=str, default=DEFAULT_PDF_PATH, help="PDF file to evaluate.")
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL, help="HuggingFace embedding model name.")
    parser.add_argument("--quick", action="store_true", help="Only test 1200/100 and 1000/300.")
    parser.add_argument("--no-hybrid", action="store_true", help="Disable BM25 + Vector hybrid search (use Vector-only).")
    parser.add_argument("--no-rerank", action="store_true", help="Disable CrossEncoder reranking.")
    args = parser.parse_args()

    pdf_name = os.path.basename(args.pdf)
    eval_dataset = EVAL_DATASETS.get(pdf_name)
    if not eval_dataset:
        raise ValueError(f"No evaluation dataset configured for '{pdf_name}'. Available: {list(EVAL_DATASETS)}")

    use_hybrid = not args.no_hybrid
    use_rerank = not args.no_rerank

    t0 = time.time()
    print(f"Loading {args.pdf} once with PyMuPDF4LLMLoader ({len(eval_dataset)} eval queries)...")
    raw_docs = PyMuPDF4LLMLoader(args.pdf).load()
    print(f"Loaded {len(raw_docs)} pages in {time.time() - t0:.1f}s")

    print(f"Loading embeddings: {args.model}...")
    embeddings = HuggingFaceEmbeddings(model_name=args.model)

    reranker = None
    if use_rerank:
        print(f"Loading reranker: {DEFAULT_RERANK_MODEL}...")
        reranker = CrossEncoder(DEFAULT_RERANK_MODEL)

    max_k = max(TOP_K_VALUES)
    results = []
    configs = [(1200, 100), (1000, 300)] if args.quick else [
        (s, o) for s in CHUNK_SIZES for o in CHUNK_OVERLAPS if o < s
    ]

    mode = "Hybrid (BM25 + Vector)" if use_hybrid else "Vector-only"
    if use_rerank:
        mode += " + CrossEncoder Rerank"
    print(f"\nRunning Grid Search [{mode}]...")
    for chunk_size, chunk_overlap in configs:
        m = evaluate_config(
            raw_docs, embeddings, eval_dataset, chunk_size, chunk_overlap, max_k,
            use_hybrid=use_hybrid, reranker=reranker,
        )
        results.append((chunk_size, chunk_overlap, m))
        print(
            f"  size={chunk_size:4d} overlap={chunk_overlap:3d} "
            f"chunks={m['num_chunks']:4d} | "
            f"Hit@3={m['hit@3']:.3f} Hit@5={m['hit@5']:.3f} "
            f"MRR={m['mrr']:.3f} P@5={m['precision@5']:.3f} NDCG@5={m['ndcg@5']:.3f}"
        )

    results.sort(key=lambda x: (x[2]["mrr"], x[2]["ndcg@5"], x[2]["hit@5"]), reverse=True)
    best_size, best_overlap, best_m = results[0]

    print("\n=== BEST CONFIG (ranked by MRR, then NDCG@5) ===")
    print(
        f"chunk_size={best_size}, chunk_overlap={best_overlap} | "
        f"chunks={best_m['num_chunks']} | "
        f"Hit@3={best_m['hit@3']:.1%}, Hit@5={best_m['hit@5']:.1%}, "
        f"MRR={best_m['mrr']:.3f}, P@5={best_m['precision@5']:.3f}, NDCG@5={best_m['ndcg@5']:.3f}"
    )


if __name__ == "__main__":
    main()
