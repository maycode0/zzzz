from utils.feat import Span,Feature
from utils.extract_span import SpanSelector
import torc
import time
import numpy as np
from common_utils.processing_utils import gen_json,get_batch_spans,get_batch_embedding
# from rich import print
from utils.LogisticRegression import train_logistic_regression

'''
写入处理好的span文件
文件内容为：
[
    {
        "ids": 0,
        "label": 1,
        "text": "This is a test sentence.",
        "spans": [
            {
                "ids": 0,
                "text": "enjoy this",
                "start": 1270,
                "end": 1280,
                "label": "0",
                "type": "VP"
            },
            {
                "ids": 0,
                "text": "enjoy this",
                "start": 1270,
                "end": 1280,
                "label": "0",
                "type": "VP"
            }
        ]
    }
]

#span_selector = SpanSelector()
#gen_json(span_selector, fp='workspace/datasets/imdb_1k.tsv')
'''

'''
# 测试mask span 后生成的句子列表，作为种族

from utils.processing_utils import test_get_masked_sent
from common_utils.processing_utils import load_processed_dataset
data = load_processed_dataset('workspace/datasets/imdb_1k20251202193510.json')

for item in data:
    # text, spans = item['text'], item['spans']
    masked_sent = test_get_masked_sent(item)
    print(masked_sent)
    break
'''



'''
标准流程：
如果没有预先生成json文件，则先对文本进行进行预处理，提取跨度，然后生成类似的json文件。
如果存在预先生成的json文件，则直接加载json文件，加载的形式即json文件，所见即所得。
如果没有预先运行软化span情感极性的回归网络，则需要训练回归网络，来获得全局加权分数。
处理后的数据格式为：列表，每个成员为每个句子，句子是字典形式，每个字典包含原句，label和所有spans，
                spans是一个列表，每个成员是一个字典对象，有ids，text，start，end，label，type
[
    {
        'text':str,
        'lable':int,
        'spans':[
            {
                'ids':int,
                'text':str,
                'start':int,
                'end':int,
                'label':int,
                'type':str,
            },
            {},
            {}
        ]
    },
    {},
    {}
]
lib步骤：
    获取每个句子的跨度masked种族。
    计算mask掉span后的分类probs，获得topk个分数及其对应抹去的跨度。
    对比全局加权分数和topk分数，看是否大致一致
'''
'''
batch_spans, labels = get_batch_spans('workspace/datasets/imdb_1k20251202193510.json')

batch_spans = batch_spans[:3]
labels = np.asarray(labels)

from transformers import BertTokenizer, BertModel
tokenizer = BertTokenizer.from_pretrained('models/bert-base-uncased-imdb')
model = BertModel.from_pretrained('models/bert-base-uncased-imdb').to('cuda')
all_batch_embedding = get_batch_embedding(batch_spans=batch_spans,tokenizer=tokenizer, model=model)
all_spans = [span for one_batch in all_batch_embedding for span in one_batch]
all_spans = torch.stack(all_spans).cpu().detach().numpy()

# print(all_spans.shape)
'''
'''
# 如果是计算batch要注意有batch维度，给分类模型的维度应该为[batch, seq, dim]，这个seq是一个batch句子划分了多少个词
# 比如一个词划分了十个token，则一个句子应该为[1, 10, 768]
for batch_embedding in all_batch_embedding:
    # print(batch_embedding.shape)
    print(batch_embedding.unsqueeze(1).shape)
    outputs = model_cls(inputs_embeds=batch_embedding.unsqueeze(1))
    one_prob = outputs.logits[0].softmax(dim=-1)
    print(one_prob)
    # print(outputs.logits.shape)
    break
    for embedding in batch_embedding:
        print(embedding.shape)
        # break
        logics = model_cls(inputs_embeds=embedding.unsqueeze(0))
        print(logics)
        break
    break
'''
