class Feature:
    '''
    Feature：每个文本的特征
    1原始文本
    2标签
    3实体跨度
    '''
    def __init__(self, text:str, label:int, spans:list=[], adv:str=[], shadow_label=-1, victim_label=-1):
        self.text = text
        self.label = label
        self.spans= spans
        self.adv = adv
        self.shadow_label = shadow_label
        self.victim_label = victim_label

class Span:
    '''
    Span:跨度实体，包含
    1 属于哪个特征句子
    2 跨度的文本是什么
    3 跨度在原始文本的开始和结束位置
    4 跨度句所属词性
    5. 跨度的长度
    6. 是否被选中
    '''
    def __init__(self, text:str, start:int, end:int, ids=-1,label=-1, pos='null',selected=False):
        self.ids = ids
        self.text = text
        self.start = start
        self.end = end
        self.label = label
        self.pos = pos
        self.len = end - start
        self.selected = selected
'''
[
    {
        'text':'abjhkjasdhjka',
        'label':1,
        'span':
            [
                {
                    'ids':0,
                    'text':'a',
                    'start':0,
                    'end':1,
                    'label':1
                },
                {
                    'ids':0,
                    'text':'b',
                    'start':1,
                    'end':2,
                    'label':1
                }
            ]
    },
]


'''