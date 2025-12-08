import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

class T5Generator:
    def __init__(self, model_name='models/t5-base', device='cuda'):
        self.device = device
        print(f"Loading T5 Generator: {model_name}...")
        try:
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
            self.model.eval()
        except Exception as e:
            print(f"Error loading T5: {e}")
            self.model = None

    def generate_candidates(self, text, span, num_candidates=10):
        """
        使用 T5 对 text 中的 span 进行填空
        :param text: 原始句子
        :param span: 需要替换的 span 文本
        :return: list of candidate strings
        """
        if not self.model:
            return []
            
        # 1. 构造 T5 输入: 将 span 替换为 <extra_id_0>
        # T5 的 pattern: "replace me <extra_id_0> end"
        masked_text = text.replace(span, "<extra_id_0>", 1)
        
        input_ids = self.tokenizer(masked_text, return_tensors="pt").input_ids.to(self.device)
        
        # 2. 生成
        with torch.no_grad():
            # 使用多样性采样 (Sampling) 或 Beam Search
            outputs = self.model.generate(
                input_ids, 
                num_return_sequences=num_candidates,
                do_sample=True, # 开启采样以获得多样性
                top_k=100, 
                temperature=1.2,
                top_p=0.95,
                max_length=10 # 填充的词通常不长
            )
            
        # 3. 解码
        candidates = []
        for output in outputs:
            decoded = self.tokenizer.decode(output, skip_special_tokens=True)
            # T5 有时会生成乱码或空的，需要过滤
            if decoded.strip() and decoded.strip() != span:
                candidates.append(decoded.strip())
                
        return list(set(candidates)) # 去重
