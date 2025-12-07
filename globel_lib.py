'''
此文件用于生成点图，每个点就是句子生成的跨度，值为软化的分数
'''
import numpy as np
import time
import joblib
from common_utils.processing_utils import get_batch_spans, get_batch_embedding
from transformers import BertTokenizer, BertModel
import torch
from utils.processing_utils import template_sigmoid, view_probs0


model_path = 'workspace/models/logistic_model20251203194720.joblib'

# bert_path = 'models/bert-base-uncased-imdb'
# autodl model path

bert_path = '../BERT-Attack/bert-base-uncased-imdb'

loaded_model = joblib.load(model_path)
tokenizer = BertTokenizer.from_pretrained(bert_path)
bert = BertModel.from_pretrained(bert_path).to('cuda')

# 数据来源
fp = 'workspace/datasets/imdb_1k20251202193510.json'
batch_spans, labels = get_batch_spans(fp)



# 转换为BERT嵌入
# all_batch_embedding = get_batch_embedding(batch_spans[:10], tokenizer, bert)
all_batch_embedding = get_batch_embedding(batch_spans[:250], tokenizer, bert)
all_embedding = [item for one_batch in all_batch_embedding for item in one_batch]
all_embedding = torch.stack(all_embedding).cpu().detach().numpy()
labels = labels[:all_embedding.shape[0]]

# 预测以生成温度sigmoid概率
result = loaded_model.decision_function(all_embedding)
temperature = 1.5
probs0, probs1 = template_sigmoid(result,temperature)
view_probs0(probs0, labels,path="workspace/logs/probs0")
