
echo "Starting runing..."

python attack.py \
    --device "cuda" \
    --global_model_path models/global_scorer \
    --surrogate_model_path models/bert-base-uncased-imdb \
    --blackbox_model_path models/bert-base-uncased-SST-2 \
    --max_steps 10