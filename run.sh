
echo "Starting runing..."

python attack.py \
    --device "cuda" \
    --data datasets/imdb_1k_span.json \
    --global_model_path models/global_scorer \
    --surrogate_model_path ../models/bert-base-uncased-imdb \
    --blackbox_model_path ../models/bert-base-uncased-SST-2 \
    --generator_model_path ../models/t5-base\
    --max_steps 100