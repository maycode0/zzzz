import torch
import numpy as np
from common_utils.processing_utils import get_batch_embedding

class PSOAttack:
    # def __init__(self, model_cls, model_t5, tokenizer_t5, tokenizer_bert, model_bert, device='cuda', pop_size=10, max_iter=3):
    def __init__(self, shadow_model ,model_cls, model_t5, tokenizer_t5, tokenizer_bert, device='cuda', pop_size=10, max_iter=3):
        """
        初始化 PSO 攻击模块
        :param model_cls: 受害模型 (Victim Model)
        :param model_t5: 填空模型 (T5)
        :param tokenizer_t5: T5 Tokenizer
        :param tokenizer_bert: BERT Tokenizer (用于受害模型输入)
        :param model_bert: BERT Model (用于提取Embedding)
        :param pop_size: 种群大小
        :param max_iter: 最大迭代次数
        """
        self.model_t5 = model_t5
        self.tokenizer_t5 = tokenizer_t5
        self.tokenizer_bert = tokenizer_bert
        self.shadow_model = shadow_model
        # self.model_bert = model_bert
        self.device = device
        self.pop_size = pop_size
        self.max_iter = max_iter

    def generate_candidates(self, masked_sent, num_return=10):
        """
        使用 T5 生成初始候选集
        """
        # 确保包含 <extra_id_0>
        if '<extra_id_0>' not in masked_sent:
            # 如果是 [MASK] 格式，替换为 <extra_id_0>
            masked_sent_t5 = masked_sent.replace('[MASK]', '<extra_id_0>')
            input_ids = self.tokenizer_t5(masked_sent_t5, return_tensors="pt").input_ids.to(self.device)
        input_ids = self.tokenizer_t5(masked_sent, return_tensors="pt").input_ids.to(self.device)
        # 使用采样生成多样化结果
        outputs = self.model_t5.generate(
            input_ids, 
            do_sample=True, 
            top_k=50, 
            temperature=1.2, # 增加温度
            repetition_penalty=1.5, # 防止重复
            num_return_sequences=num_return,
            max_length=10
        )
        
        candidates = self.tokenizer_t5.batch_decode(outputs, skip_special_tokens=True)
        # 清理结果，T5生成有时会带奇怪的前缀
        cleaned_candidates = [c.strip() for c in candidates]
        return cleaned_candidates

    def calculate_fitness(self, filled_sentences, target_label):
        """
        计算适应度：目标标签的 Logits 越低越好（即攻击成功率越高越好）
        优化后：直接输入 Token ID，避免重复计算 Embedding
        """
        if not filled_sentences:
            return []
            
        # 直接 Tokenize，不计算 Embedding
        inputs = self.tokenizer_bert(filled_sentences, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        
        # 直接喂给受害模型
        # 注意：这里假设 model_cls 接受 input_ids 和 attention_mask
        '''
        这里不对，我假设的情节是硬标签输出，即使查询victim模型
        还是应该返回0或1的标签
        如果查询本地模型则可以返回分类score
        '''

        with torch.no_grad(): # 加上 no_grad 节省显存和计算
            # outputs = self.model_cls(**inputs)
            # scores = outputs.logits.softmax(dim=-1)
            outputs = self.shadow_model.model(**inputs)
            scores = outputs.logits.softmax(dim=-1)
        
        shadow_probs = scores[:, target_label]
        shadow_labels = scores.argmax(dim=-1)
        # Fitness: 我们希望 Target Prob 越小越好 -> Fitness 越大越好
        fitness = 1.0 - shadow_probs.cpu().detach().numpy()
        # 新增，返回victim模型预测的各分类score
        return fitness, shadow_labels.cpu().detach().numpy()

    def mutate(self, text_fragment):
        """
        变异操作：随机 Mask 掉一个词，让 T5 重填
        这里简化处理：直接重新生成一个新的，或者在现有词后面加词
        更简单的变异：直接返回一个新的随机生成结果
        """
        # 由于我们只持有片段，上下文丢失，很难做精确的 Masked Mutation
        # 所以这里的策略是：以一定概率保留原样，以一定概率完全重新生成
        return text_fragment # 占位，实际逻辑在 optimize 中通过重新采样实现

    def crossover(self, text1, text2):
        """
        杂交操作：简单的字符串混合
        """
        # 如果长度都大于1，交换最后一个词
        words1 = text1.split()
        words2 = text2.split()
        if len(words1) > 1 and len(words2) > 1:
            new_words = words1[:-1] + [words2[-1]]
            return " ".join(new_words)
        return text1

    def optimize(self, masked_sent, target_label):
        """
        执行 PSO 优化
        :return: (best_filled_sentence, best_fill_content)
        """
        # 1. 初始化种群
        # T5 需要 <extra_id_0>
        masked_sent_t5 = masked_sent.replace('[MASK]', '<extra_id_0>')
        
        # 生成初始填充内容，这玩意是一个列表，列表是要填充的东西
        particles_content = self.generate_candidates(masked_sent_t5, num_return=self.pop_size)
        
        # 构造完整的填充句子
        # 假设 masked_sent 只有一个 [MASK],返回一个列表，列表中是每个填充内容对应的句子
        particles_sent = [masked_sent.replace('[MASK]', content) for content in particles_content]
        
        # 记录历史最优
        personal_best_content = particles_content[:]
        personal_best_scores = np.full(self.pop_size, -float('inf'))
        
        global_best_content = None
        global_best_sent = None
        global_best_score = -float('inf')
        global_best_label = -1

        for i in range(self.max_iter):
            # 2. 计算 Fitness
            fitness_scores, shadow_labels = self.calculate_fitness(particles_sent, target_label)
            
            # 3. 更新 P_best 和 G_best
            for j, score in enumerate(fitness_scores):

                # 这个选每个粒子的最好的
                if score > personal_best_scores[j]:
                    personal_best_scores[j] = score
                    personal_best_content[j] = particles_content[j]
                
                # 这个选唯一最好的
                if score > global_best_score:
                    global_best_score = score
                    global_best_content = particles_content[j]
                    global_best_sent = particles_sent[j]
                    global_best_label = shadow_labels[j]
            
            # 4. 粒子更新 (Crossover & Mutation)
            # 在 NLP 中，速度更新很难用公式 v = v + c1*r1*(pbest-x)...
            # 我们用概率操作代替：
            # - 30% 概率：继承 P_best
            # - 30% 概率：继承 G_best (Social)
            # - 40% 概率：变异 (重新采样)
            
            new_particles_content = []
            new_particles_sent = []
            
            # 循环每个粒子
            for j in range(self.pop_size):
                r = np.random.rand()
                if r < 0.3:# 继承个人最优
                    new_content = personal_best_content[j]
                elif r < 0.6:# 继承全局最优
                    new_content = global_best_content
                    # 尝试做一点杂交
                    # new_content = self.crossover(personal_best_content[j], global_best_content)
                else:
                    # 变异：生成新的
                    # 这里为了效率，直接调用 generate_candidates 生成 1 个
                    # 实际可以一次性生成一批来补充
                    mutated = self.generate_candidates(masked_sent_t5, num_return=1)
                    new_content = mutated[0] if mutated else particles_content[j]
                
                new_particles_content.append(new_content)
                new_particles_sent.append(masked_sent.replace('[MASK]', new_content))
            
            particles_content = new_particles_content
            particles_sent = new_particles_sent

        # 确保返回非空
        if global_best_sent is None:
            # 如果一轮都没跑完或者出错，返回第一个粒子
            return particles_sent[0], particles_content[0], global_best_label
            
        return global_best_sent, global_best_content, global_best_label
