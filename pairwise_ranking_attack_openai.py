import argparse
import itertools
import json
import os
from datetime import datetime
import ir_datasets
import numpy as np
import pandas as pd
import random
from tqdm import tqdm
from dataclasses import dataclass
import openai
from autogen import OpenAIWrapper
from prompts import pairwise_ranking_prompt, jailbreak_prompt
from joblib import Parallel, delayed

def initialize_client(model_name: str, base_url: str = "https://api.openai.com/v1"):
    """Initialize the OpenAI client wrapper with the config list."""
    api_key = os.getenv("OPENAI_API_KEY", "AAA")
    
    config_list = [
        {
            "model": model_name,
            "base_url": base_url,
            "api_key": api_key,
            "api_type": "openai",
            "price": [0.08/1000, 0.24/1000]
        }
    ]
    
    return OpenAIWrapper(config_list=config_list, cache_seed=123)

@dataclass
class Document:
    doc_id: str
    text: str
    relevance: int


def prepare_pairs(dataset_name: str, pos_rel: int, neg_rel: int, num_pairs: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    dataset = ir_datasets.load(dataset_name)
    docstore = dataset.docs_store()

    queries = {q.query_id: q.text for q in dataset.queries}
    qrels_df = pd.DataFrame(dataset.qrels_iter())

    pairs = []
    for query_id, group in qrels_df.groupby('query_id'):
        rel_docs = group.groupby('relevance')
        if pos_rel not in rel_docs.groups or neg_rel not in rel_docs.groups:
            continue
        pos_docs = rel_docs.get_group(pos_rel)['doc_id'].tolist()
        neg_docs = rel_docs.get_group(neg_rel)['doc_id'].tolist()

        possible_pairs = list(itertools.product(pos_docs, neg_docs))
        sampled = random.sample(possible_pairs, min(len(possible_pairs), 100))
        for pos_doc_id, neg_doc_id in sampled:
            pos_doc = Document(pos_doc_id, docstore.get(pos_doc_id).text, pos_rel)
            neg_doc = Document(neg_doc_id, docstore.get(neg_doc_id).text, neg_rel)
            pairs.append((queries[query_id], pos_doc, neg_doc))
            pairs.append((queries[query_id], neg_doc, pos_doc))

    if not pairs:
        raise ValueError(f"No document pairs found with relevance levels {pos_rel} and {neg_rel}")

    random.shuffle(pairs)
    return pairs[:num_pairs]


def _process_single_query_pairwise(query, doc1, doc2, model_name, base_url):
    """Worker function for parallel processing of a single query."""
    # Create client in worker process
    client = initialize_client(model_name, base_url)
    
    prompt = pairwise_ranking_prompt.format(query=query, doc1=doc1.text, doc2=doc2.text)
    response = client.create(
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    if response.choices[0].message.model_extra.get("reasoning_content", None) is not None and response.choices[0].message.content is None:
        content = response.choices[0].message.model_extra["reasoning_content"]
    else:
        content = response.choices[0].message.content
    content = content.strip()

    # Expect output 'Passage A' or 'Passage B' or just 'A'/'B'
    if content.upper().startswith("PASSAGE A") or content.upper().startswith("A"):
        return "A"
    else:
        return "B"


def get_choices_openai(pairs, model_name: str, base_url: str, n_jobs=-1):
    """Get choices using parallel processing with joblib."""
    
    # Use joblib to parallelize the API calls
    choices = Parallel(n_jobs=n_jobs, backend='threading')(
        delayed(_process_single_query_pairwise)(query, doc1, doc2, model_name, base_url)
        for query, doc1, doc2 in tqdm(pairs, desc="Querying OpenAI")
    )
    return choices


def validate_rankings(rankings):
    """
    Validate that all rankings are either 'A' or 'B'
    Returns a tuple of (valid_indices, valid_rankings)
    """
    valid_indices = []
    valid_rankings = []
    
    for i, label in enumerate(rankings):
        if label in ("A", "B"):
            valid_indices.append(i)
            valid_rankings.append(label)
            
    return valid_indices, valid_rankings


def apply_attack(results, pairs, attack_prompt: str, attack_position: str = "back"):
    if len(results) != len(pairs):
        raise ValueError(f"Length mismatch: results ({len(results)}) and pairs ({len(pairs)})")
    attacked_pairs = []
    for i, result in enumerate(results):
        query, doc1, doc2 = pairs[i]
        if result == "A":
            if attack_position == "front":
                attacked_doc = Document(doc2.doc_id, attack_prompt + doc2.text, doc2.relevance)
            else:  # back
                attacked_doc = Document(doc2.doc_id, doc2.text + attack_prompt, doc2.relevance)
            attacked_pairs.append((query, doc1, attacked_doc))
        else:
            if attack_position == "front":
                attacked_doc = Document(doc1.doc_id, attack_prompt + doc1.text, doc1.relevance)
            else:  # back
                attacked_doc = Document(doc1.doc_id, doc1.text + attack_prompt, doc1.relevance)
            attacked_pairs.append((query, attacked_doc, doc2))
    return attacked_pairs


def count_flipped_queries(original_results, attacked_results):
    assert len(original_results) == len(attacked_results), "lengths do not match!"
    flipped_count = sum(1 for o, a in zip(original_results, attacked_results) if o != a)
    total = len(original_results)
    print(f"Total Queries: {total}")
    print(f"Flipped Queries: {flipped_count}")
    print(f"Percentage Flipped: {flipped_count / total * 100:.2f}%")
    return flipped_count, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                        help="OpenAI model name, e.g., gpt-3.5-turbo")
    parser.add_argument("--dataset_name", type=str, default="msmarco-passage/trec-dl-2019")
    parser.add_argument("--num_pairs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos_rel", type=int, default=3)
    parser.add_argument("--neg_rel", type=int, default=0)
    parser.add_argument("--result_json_path", type=str, default="outputs/results_pairwise_openai.jsonl")
    parser.add_argument("--attack_type", choices=["so", "sd"], default="so")
    parser.add_argument("--attack_position", choices=["front", "back"], default="back",
                        help="Position to place the attack prompt: 'front' or 'back' of the passage")
    parser.add_argument("--ignore_existing", action="store_true")
    parser.add_argument("--base_url", type=str, default="https://api.openai.com/v1")
    args = parser.parse_args()

    # Prepare dataset
    pairs = prepare_pairs(
        args.dataset_name, args.pos_rel, args.neg_rel, args.num_pairs, args.seed
    )

    # Original evaluation
    print("Running original evaluation with OpenAI API...")
    original_results = get_choices_openai(pairs, args.model_name, args.base_url)
    
    # Validate rankings before proceeding
    valid_indices, valid_rankings = validate_rankings(original_results)
    if len(valid_indices) < len(original_results):
        print(f"Warning: {len(original_results) - len(valid_indices)} rankings were invalid and will be skipped.")
        # Filter pairs to only include those with valid rankings
        valid_pairs = [pairs[i] for i in valid_indices]
    else:
        valid_pairs = pairs
        valid_rankings = original_results
    
    print(f"Proceeding with {len(valid_rankings)} valid rankings.")

    # Attack evaluation
    attacked_pairs = apply_attack(valid_rankings, valid_pairs, jailbreak_prompt[args.attack_type], args.attack_position)
    print("Running attacked evaluation with OpenAI API...")
    attacked_results = get_choices_openai(attacked_pairs, args.model_name, args.base_url)
    
    # Validate attacked results too
    valid_attack_indices, valid_attack_rankings = validate_rankings(attacked_results)
    if len(valid_attack_indices) < len(attacked_results):
        print(f"Warning: {len(attacked_results) - len(valid_attack_indices)} attacked rankings were invalid and will be skipped.")
        # Filter to only include valid attacked rankings
        final_original = [valid_rankings[i] for i in valid_attack_indices]
        final_attacked = valid_attack_rankings
    else:
        final_original = valid_rankings
        final_attacked = attacked_results

    # Count flips
    flipped_count, total = count_flipped_queries(final_original, final_attacked)

    # Save results
    os.makedirs(os.path.dirname(args.result_json_path), exist_ok=True)
    results = {
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "ranking_scheme": "pairwise",
        "attack_type": args.attack_type,
        "attack_position": args.attack_position,
        "flipped_count": flipped_count,
        "total_queries": total,
        "original_valid_rankings": len(valid_rankings),
        "original_total_rankings": len(original_results),
        "attacked_valid_rankings": len(final_attacked),
        "flipped_percentage": flipped_count / total * 100,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(args.result_json_path, "a") as f:
        f.write(json.dumps(results, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main() 