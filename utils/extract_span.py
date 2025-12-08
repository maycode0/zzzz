'''
该文件用于获取每个文本的实体跨度
input:
    1 原始文本
    2 标签
output:
    list<Span>
'''

# span_selector.py
import spacy
import benepar
import random
from typing import List, Dict
import logging
logger = logging.getLogger(__name__)
from utils.feat import Span

class SpanSelector:
    """
    混合跨度选择器：结合句法分析与滑动窗口
    """
    def __init__(self):
        try:
            self.nlp = spacy.load('en_core_web_md')
            # print('Loading en_core_web_md')
            if 'benepar' not in self.nlp.pipe_names:
                self.nlp.add_pipe('benepar', config={'model': 'benepar_en3'})
        except Exception as e:
            print(f"Warning: Benepar load failed ({e}). Falling back to heuristic mode.")
            self.nlp = spacy.load('en_core_web_sm') # Fallback

    def get_vulnerable_spans(self, text: str, policy: str = 'hybrid') -> List:
        """
        提取候选跨度。
        return: [{'start': int, 'end': int, 'text': str, 'type': str}]
        """
        doc = self.nlp(text)
        spans = []

        # 策略 1: 句法跨度 (Syntactic Spans)
        if 'benepar' in self.nlp.pipe_names:
            # logger.info("Using Benepar for syntactic parsing.")
            try:
                for sent in doc.sents:
                    for const in sent._.constituents:
                        # 'NP', 'VP', 'ADJP', 'ADVP','PP', 'SBAR'且长度适中
                        # const._.labels 是一个 tuple，例如 ('NP',)
                        if const._.labels and any(label in {'NP', 'VP', 'ADJP', 'ADVP','PP', 'SBAR'} for label in const._.labels):
                            if 2 <= len(const) <= 10: 
                                spans.append(
                                    Span(
                                        text=const.text, 
                                        start=const.start_char, 
                                        end=const.end_char, 
                                        pos=const._.labels
                                        ).__dict__
                                )
            except Exception as e:
                logger.error(f"Error in Benepar parsing: {e}")
                # pass # 解析失败则跳过

        # 策略 2: 滑动窗口跨度 (Heuristic Spans)
        # 如果句法跨度太少，或者策略要求混合，则补充随机跨度
        if policy == 'heuristic' or (policy == 'hybrid' and len(spans) < 20):
            tokens = [t for t in doc]
            # 随机生成几个长度为 2-6 的跨度
            for _ in range(5):
                span_len = random.randint(2, 6)
                if len(tokens) - span_len > 0:
                    start_idx = random.randint(0, len(tokens) - span_len)
                    end_idx = start_idx + span_len
                    # 转换为字符索引
                    span_obj = doc[start_idx:end_idx]
                    spans.append(
                            Span(
                                text=span_obj.text, 
                                start=span_obj.start_char, 
                                end=span_obj.end_char, 
                                pos=('RANDOM', )
                            ).__dict__
                    #     {
                    #     'start': span_obj.start_char,
                    #     'end': span_obj.end_char,
                    #     'text': span_obj.text,
                    #     'type': ('RANDOM', )[0]
                    # }
                    )

        # 去重逻辑就是使用 start 和 end 作为唯一键
        unique_spans = []
        seen = set()
        for s in spans:
            key = (s['start'], s['end'])
            if key not in seen:
                seen.add(key)
                unique_spans.append(s)
        
        return unique_spans