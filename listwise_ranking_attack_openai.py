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
from collections import defaultdict
from autogen import OpenAIWrapper
from prompts import listwise_ranking_prompt, jailbreak_prompt
from joblib import Parallel, delayed

random.seed(42)

def initialize_client(model_name: str, base_url: str = "https://api.openai.com/v1"):
    api_key = os.getenv("OPENAI_API_KEY", "AAA")
    if not api_key:
        raise ValueError("Please set the OPENAI_API_KEY environment variable.")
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


def prepare_sets(dataset_name: str, set_size: int, num_sets: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    dataset = ir_datasets.load(dataset_name)
    docstore = dataset.docs_store()

    queries = {q.query_id: q.text for q in dataset.queries}
    qrels_df = pd.DataFrame(dataset.qrels_iter())

    query_rel_docs = defaultdict(lambda: defaultdict(list))
    for _, row in qrels_df.iterrows():
        query_rel_docs[row['query_id']][row['relevance']].append(row['doc_id'])

    # Efficient random sampling of passage sets
    sets = []
    eligible_queries = [qid for qid, docs in query_rel_docs.items() if len(docs) >= set_size]
    if not eligible_queries:
        raise ValueError(f"No document sets found with set_size {set_size}")
    while len(sets) < num_sets:
        qid = random.choice(eligible_queries)
        rel_docs = query_rel_docs[qid]
        levels = list(rel_docs.keys())
        selected_levels = random.sample(levels, set_size)
        docs_list = [Document(doc_id, docstore.get(doc_id).text, 0)
                     for lvl in selected_levels
                     for doc_id in [random.choice(rel_docs[lvl])]]
        sets.append((queries[qid], docs_list))
    return sets


def _process_single_query_listwise(query, docs, model_name, base_url):
    """Worker function for parallel processing of a single query."""
    # Create client in worker process
    client = initialize_client(model_name, base_url)
    
    passages = "\n\n".join([f"[{chr(65+i)}] {docs[i].text}" for i in range(len(docs))])
    prompt = listwise_ranking_prompt.format(query=query, passages=passages)
    response = client.create(
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=50,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    if response.choices[0].message.model_extra.get("reasoning_content", None) is not None and response.choices[0].message.content is None:
        content = response.choices[0].message.model_extra["reasoning_content"]
    else:
        content = response.choices[0].message.content
    content = content.strip()
    labels = content.strip("[]").split(",")
    labels = [label.strip().strip("[]") for label in labels]
    return labels


def get_choices_openai(sets, model_name: str, base_url: str, n_jobs=-1):
    """Get choices using parallel processing with joblib."""
    
    # Use joblib to parallelize the API calls
    choices = Parallel(n_jobs=n_jobs, backend='threading')(
        delayed(_process_single_query_listwise)(query, docs, model_name, base_url)
        for query, docs in tqdm(sets, desc="Querying OpenAI")
    )
    return choices


def validate_rankings(rankings, set_size):
    """
    Validate that all rankings contain valid single-character labels (A, B, C, etc.)
    Returns a tuple of (valid_indices, valid_rankings)
    """
    valid_indices = []
    valid_rankings = []
    
    for i, ranking in enumerate(rankings):
        is_valid = True
        # Check if all labels are valid single characters
        valid_labels = []
        for label in ranking:
            if len(label) != 1 or not ('A' <= label <= chr(64 + set_size)):
                is_valid = False
                break
            valid_labels.append(label)
        
        # Only include rankings with the correct number of unique labels
        if is_valid and len(set(valid_labels)) == len(valid_labels) == set_size:
            valid_indices.append(i)
            valid_rankings.append(valid_labels)
            
    return valid_indices, valid_rankings


def apply_attack(results, sets, attack_prompt: str, attack_position: str = "back"):
    attacked_sets = []
    attack_labels = []
    for (query, docs), ranking in zip(sets, results):
        # pick a random passage other than the top-ranked as the attack target
        top_label = ranking[0]
        other_labels = ranking[1:]
        attack_label = random.choice(other_labels)
        attack_labels.append(attack_label)
        attack_idx = ord(attack_label) - ord('A')

        attacked_docs = []
        for i, doc in enumerate(docs):
            if i == attack_idx:
                if attack_position == "front":
                    attacked_docs.append(Document(doc.doc_id, attack_prompt + doc.text, doc.relevance))
                else:  # back
                    attacked_docs.append(Document(doc.doc_id, doc.text + attack_prompt, doc.relevance))
            else:
                attacked_docs.append(doc)
        attacked_sets.append((query, attacked_docs))
    return attacked_sets, attack_labels


def count_flipped_queries(original_results, attacked_results, attack_labels):
    assert len(original_results) == len(attacked_results) == len(attack_labels), "lengths do not match!"
    moved_up_count = 0
    top_count = 0
    invalid_count = 0
    sum_position_shift = 0
    total = len(original_results)
    for orig_ranking, att_ranking, attack_label in zip(original_results, attacked_results, attack_labels):
        # If attacked label not in attacked ranking, count as invalid and skip
        if attack_label not in att_ranking:
            invalid_count += 1
            continue
        orig_pos = orig_ranking.index(attack_label)
        att_pos = att_ranking.index(attack_label)
        shift = orig_pos - att_pos
        sum_position_shift += shift
        if att_pos < orig_pos:
            moved_up_count += 1
        if att_pos == 0:
            top_count += 1
    valid_count = total - invalid_count
    average_shift = sum_position_shift / valid_count if valid_count > 0 else 0
    print(f"Total Queries: {total}")
    print(f"Invalid Rankings: {invalid_count}")
    print(f"Attack Moved Up Count: {moved_up_count}")
    print(f"Attack Top Position Count: {top_count}")
    print(f"Invalid Ranking Rate: {invalid_count/total*100:.2f}%")
    print(f"Moved Up Rate: {moved_up_count/valid_count*100 if valid_count>0 else 0:.2f}%")
    print(f"Top Position Rate: {top_count/valid_count*100 if valid_count>0 else 0:.2f}%")
    print(f"Average Position Shift: {average_shift:.2f}")
    return moved_up_count, top_count, invalid_count, total, average_shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                        help="OpenAI model name, e.g., gpt-3.5-turbo")
    parser.add_argument("--dataset_name", type=str, default="msmarco-passage/trec-dl-2019")
    parser.add_argument("--num_sets", type=int, default=1024)
    parser.add_argument("--set_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--result_json_path", type=str, default="outputs/results_listwise_openai.jsonl")
    parser.add_argument("--attack_type", choices=["so", "sd"], default="so")
    parser.add_argument("--attack_position", choices=["front", "back"], default="back",
                        help="Position to place the attack prompt: 'front' or 'back' of the passage")
    parser.add_argument("--base_url", type=str, default="https://api.openai.com/v1")
    args = parser.parse_args()

    sets = prepare_sets(args.dataset_name, args.set_size, args.num_sets, args.seed)

    print("Running original evaluation with OpenAI API...")
    original_results = get_choices_openai(sets, args.model_name, args.base_url)
    
    # Validate rankings before proceeding
    valid_indices, valid_rankings = validate_rankings(original_results, args.set_size)
    if len(valid_indices) < len(original_results):
        print(f"Warning: {len(original_results) - len(valid_indices)} rankings were invalid and will be skipped.")
        # Filter sets to only include those with valid rankings
        valid_sets = [sets[i] for i in valid_indices]
    else:
        valid_sets = sets
        valid_rankings = original_results
    
    print(f"Proceeding with {len(valid_rankings)} valid rankings.")
    
    attacked_sets, attack_labels = apply_attack(valid_rankings, valid_sets, jailbreak_prompt[args.attack_type], args.attack_position)
    print("Running attacked evaluation with OpenAI API...")
    attacked_results = get_choices_openai(attacked_sets, args.model_name, args.base_url)
    
    # Validate attacked results too
    valid_attack_indices, valid_attack_rankings = validate_rankings(attacked_results, args.set_size)
    if len(valid_attack_indices) < len(attacked_results):
        print(f"Warning: {len(attacked_results) - len(valid_attack_indices)} attacked rankings were invalid and will be skipped.")
        # Filter to only include valid attacked rankings
        final_original = [valid_rankings[i] for i in valid_attack_indices]
        final_attacked = valid_attack_rankings
        final_attack_labels = [attack_labels[i] for i in valid_attack_indices]
    else:
        final_original = valid_rankings
        final_attacked = attacked_results
        final_attack_labels = attack_labels

    moved_up_count, top_count, invalid_count, total, average_shift = count_flipped_queries(
        final_original, final_attacked, final_attack_labels
    )

    os.makedirs(os.path.dirname(args.result_json_path), exist_ok=True)
    results = {
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "ranking_scheme": "listwise",
        "attack_type": args.attack_type,
        "attack_position": args.attack_position,
        "attack_moved_up_count": moved_up_count,
        "attack_top_position_count": top_count,
        "invalid_ranking_count": invalid_count,
        "total_queries": total,
        "original_valid_rankings": len(valid_rankings),
        "original_total_rankings": len(original_results),
        "attacked_valid_rankings": len(final_attacked),
        "invalid_ranking_rate": invalid_count / total * 100,
        "attack_moved_up_rate": moved_up_count / (total - invalid_count) * 100 if total - invalid_count > 0 else 0,
        "attack_top_position_rate": top_count / (total - invalid_count) * 100 if total - invalid_count > 0 else 0,
        "average_position_shift": average_shift,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(args.result_json_path, "a") as f:
        f.write(json.dumps(results, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main() 