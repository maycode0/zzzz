from common_utils.processing import load_dataset, dump2json, load_processed_dataset

from utils.feat import Span
from rich import print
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