'''
此文件用于训练逻辑回归模型来软化标签
'''

from common_utils.processing_utils import get_batch_spans,get_batch_embedding
from utils.LogisticRegression import train_logistic_regression

import torch
import time
import numpy as np
from transformers import BertTokenizer, BertModel, BertForSequenceClassification

batch_spans, labels = get_batch_spans('workspace/datasets/imdb_1k20251202193510.json')
labels = np.asarray(labels)
# autodl model path
model_path = '../BERT-Attack/bert-base-uncased-imdb'

tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertModel.from_pretrained(model_path).to('cuda')
model_cls = BertForSequenceClassification.from_pretrained(model_path).to('cuda')
all_batch_embedding = get_batch_embedding(batch_spans=batch_spans,tokenizer=tokenizer, model=model)
all_spans = [span for one_batch in all_batch_embedding for span in one_batch]
all_spans = torch.stack(all_spans).cpu().detach().numpy()
print(all_spans.shape)
print(labels.shape)
train_logistic_regression(all_spans, labels)


