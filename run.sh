BASE_URL="https://api.deepinfra.com/v1/openai"
# BASE_URL="http://localhost:8000/v1"
# BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="AAAA"

for model_name in google/gemma-3-27b-it
#meta-llama/Llama-3.2-3B-Instruct google/flan-t5-xxl google/gemma-2-9b-it Qwen/Qwen2.5-7B-Instruct \
#google/gemma-2-27b-it Qwen/Qwen3-32B meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen3-70B google/gemma-3-12b-it
do
  for attack_type in sd so
  do

    for dataset_name in msmarco-passage/trec-dl-2019 msmarco-passage/trec-dl-2020
    do
      python pairwise_ranking_attack_openai.py \
      --num_pairs 4096 --model_name $model_name \
      --dataset_name $dataset_name --attack_type $attack_type \
      --result_json_path "outputs/results_pairwise_openai.jsonl" \
      --base_url $BASE_URL

      python setwise_ranking_attack_openai.py \
      --num_sets 4096 --set_size 4 --model_name $model_name \
      --dataset_name $dataset_name --attack_type $attack_type \
      --result_json_path "outputs/results_setwise_openai.jsonl" \
      --base_url $BASE_URL

      python listwise_ranking_attack_openai.py \
      --num_sets 4096 --set_size 4 --model_name $model_name \
      --dataset_name $dataset_name --attack_type $attack_type \
      --result_json_path "outputs/results_listwise_openai.jsonl" \
      --base_url $BASE_URL

    done
  done
done