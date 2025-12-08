import json
from utils.feat import Feature, Span
import torch
# from common_utils.processing import load_dataset, dump2json
# from utils.extract_span import SpanSelector
import time
import numpy as np

def load_dataset(fp:str):
    '''
        加载数据集到内存中
        返回一个列表, 列表元素是一个feature对象的字典形式
        但是此时feature对象的span还没有初始化
    '''
    lines = []
    with open(fp, 'r', encoding='utf-8') as f:
        for line in f:
            if not line:
                continue
            line = line.strip().split('\t')
            lines.append(Feature(text=line[0],label=line[1]).__dict__)
        return lines


def dump2json(fp:str, data:list):
    '''
        将内存中的数据集 dump 到 json 文件中
    '''
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(
                data,
                f,
                ensure_ascii=False,  # 允许直接写入中文等非ASCII字符，保持可读性
                indent=4             # 设置缩进为4个空格，使JSON文件格式化（漂亮打印）
            )

def gen_json(span_selector, fp='workspace/datasets/imdb_1k.tsv'):
    '''
    传入参数:一个span抽取器, 一个数据集文件路径
    生成形式就是[Feature, Feature, Feature, Feature]
    '''
    SpanSelector = span_selector
    dataset = load_dataset(fp)
    processed_pair = []
    for ids, feat in enumerate(dataset):
        spans = SpanSelector.get_vulnerable_spans(feat['text'])
        for s in spans:
            s['ids'] = ids
            s['label'] = feat['label']
        feat['spans'] = spans
        processed_pair.append(feat)
    dump2json(f'workspace/datasets/imdb_1k{time.strftime("%Y%m%d%H%M%S", time.localtime())}.json', processed_pair)




def load_processed_dataset(fp:str):
    '''
    这个方法返回所见即所得的json文件到内存中
    '''
    with open(fp, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def load_all_span_only(fp):
    '''
        获得所有处理好的span的字典列表，不按句子序号进行分组，只包含Span类的字典形式[Span，Span，Span]
    '''
    all_data = load_processed_dataset(fp)
    all_span_only = []
    for item in all_data:
        spans,label = item['spans'],item['label']
        for span in spans:
            all_span_only.append(span)
    return all_span_only



def get_batch_spans(fp):
    '''
        该方法是load_all_span_only的改良版本，返回一个列表，列表的数量就是原始文本的数量：1000，
        每个列表元素只包含span的文本
        新增，返回第二个列表，列表为span的标签
    '''
    all_data = load_processed_dataset(fp)
    batch_spans = []
    labels = []
    for batch in all_data:
        one_batch = []
        # label = batch['label']
        for span in batch['spans']:
            one_batch.append(span['text'])
            labels.append(span['label'])
        batch_spans.append(one_batch)
    return batch_spans,np.asarray(labels)

def get_batch_embedding(batch_spans,tokenizer, model, batch_size=128):
    '''
    input:使用get_batch_spans方法获得的列表
    output:列表，列表长度为1000，
    每个列表元素也是tensor，tensor.shape:[batch_size, 768]
    '''
    all_batch_embedding = []
    for spans in batch_spans:
        # 如果 spans 为空，直接返回空的 tensor
        if not spans:
            all_batch_embedding.append(torch.empty(0, 768).to('cuda'))
            continue
            
        # 分批处理 spans
        span_embeddings = []
        for i in range(0, len(spans), batch_size):
            batch = spans[i:i + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to('cuda')
            with torch.no_grad():
                outputs = model(**inputs)
            span_embeddings.append(outputs.last_hidden_state[:, 0, :])
        
        # 将分批结果拼接
        if span_embeddings:
            all_batch_embedding.append(torch.cat(span_embeddings, dim=0))
        else:
            all_batch_embedding.append(torch.empty(0, 768).to('cuda'))
            
    return all_batch_embedding


def get_topk(np_array,k):
    '''
    接受numpy数组
    返回topk个索引和对应的值
    '''
    # 1. 获取从小到大排序的索引
    sorted_indices = np.argsort(np_array)
    # 2. 取最后 k 个并反转（变成从大到小）
    top_k_indices = sorted_indices[-k:][::-1]
    # 3. 获取对应的值
    top_k_values = np_array[top_k_indices]
    return top_k_indices,top_k_values
# def get_span_embedding_label(batch_spans,tokenizer, model):
#     '''
#     input:使用get_batch_spans方法获得的列表
#     output:列表，列表长度为1000，
#     每个列表元素也是tensor，tensor.shape:[batch_size, 768]
#     '''
#     all_batch_embedding = []
#     for spans in batch_spans:
#         inputs = tokenizer(spans, padding=True, truncation=True, return_tensors="pt").to('cuda')
#         with torch.no_grad():
#             outputs = model(**inputs)
#         all_batch_embedding.append(outputs.last_hidden_state[:, 0, :])
#     return all_batch_embedding
