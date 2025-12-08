from common_utils.processing_utils import load_dataset, dump2json, load_processed_dataset
from utils.extract_span import SpanSelector
# from utils.feat import Span
from rich import print
import time

'''
fp1 = 'datasets/imdb_1k.tsv'
datas = load_dataset(fp1)
spanSelector = SpanSelector()
for feat in datas:
    feat['spans'] = spanSelector.get_vulnerable_spans(feat['text'])
# print(len(spans))
# print(spans[50:60])

dump2json(fp=f'die/datasets/imdb_1k_span{time.strftime("%Y%m%d%H%M%S", time.localtime())}.json',data=datas)
'''

data = load_processed_dataset('die/datasets/imdb_1k_span20251208122910.json')
for ids, feat in enumerate(data):
    label = feat['label']
    for span in feat['spans']:
        span['ids'] = ids
        span['label'] = label
dump2json(fp=f'die/datasets/imdb_1k_span{time.strftime("%Y%m%d%H%M%S", time.localtime())}.json',data=data)

'''
处理数据再写文件实例
fp1 = 'workspace/datasets/test_imdb_1k.tsv'

texts = load_dataset(fp1)
spans = [Span(0,'aaa',0,2,1).__dict__,Span(0,'bbb',2,4,1).__dict__]
dump2json('workspace/datasets/test_imdb_1k.json', texts)
texts[0]['spans'] = spans
dump2json('workspace/datasets/test_imdb_1k.json', texts)

# print(texts[0]['spans'])
# for text in texts:
#     print(f"text:{text.text}" )
#     print(f"label:{text.label}")
#     print(f'span:{text.spans}')
'''
'''
读取数据实例
fp2 = 'workspace/datasets/imdb_1k20251202193510.json'
processed_texts = load_processed_dataset(fp2)
print(len(processed_texts))

print(type(processed_texts))
for item in processed_texts[1:2]:
    # print(item['spans'])
    print(f"len(item['spans']):{len(item9iu['spans'])}")
    for span in item['spans']:
        print(span)
        break
    break
'''