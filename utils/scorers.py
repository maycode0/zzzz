import torch
import random
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import numpy as np
import logging
from torch.optim import AdamW




logger = logging.getLogger(__name__)

class GlobalScorer:
    """
    全局打分器 (Global Prior Scorer)
    使用轻量级 Transformer (DistilRoBERTa) 预测短语的通用情感/易损性。
    该模型应当在一个通用的、带有软标签的数据集上进行过预训练/蒸馏。
    """
    def __init__(self, model_path='models/distilbert-base-uncased', device='cuda'):
        self.device = device
        # logger.info(f"Loading Global Scorer from: {model_path}...")
        
        # try:
        # 回归任务: num_labels=1，输出一个分，使用均方差损失
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        config = AutoConfig.from_pretrained(model_path, num_labels=1)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, config=config)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, spans, batch_size=32):
        """
        对一批短语进行打分
        :param spans: list of str
        :return: numpy array of scores [0, 1]
        """
        if not spans:
            return np.array([])
            
        all_scores = []
        
        for i in range(0, len(spans), batch_size):
            batch_spans = spans[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch_spans, 
                padding=True, 
                truncation=True, 
                return_tensors="pt", 
                max_length=64
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # 输出层没有 Sigmoid，需要手动加 (假设训练时用了 MSEWithLogits 或者模型输出是 Logits)
                # 这里假设模型输出 logits，我们需要映射到 0-1
                scores = torch.sigmoid(outputs.logits).squeeze(-1)
                all_scores.append(scores.cpu().numpy())
                
        return np.concatenate(all_scores)

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Global Scorer saved to {path}")




# ==========================================
# 1. 定义极其轻量的 Dataset (为了速度)
# ==========================================
class FastListDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

class ReservoirBuffer:
    def __init__(self, buffer_size=200):
        self.buffer_size = buffer_size
        self.texts = [] 
        self.labels = []
        self.seen_count = 0

    def add(self, new_texts, new_labels):
        for text, label in zip(new_texts, new_labels):
            self.seen_count += 1
            if len(self.texts) < self.buffer_size:
                self.texts.append(text)
                self.labels.append(label)
            else:
                idx = random.randint(0, self.seen_count - 1)
                if idx < self.buffer_size:
                    self.texts[idx] = text
                    self.labels[idx] = label
                else:
                    print('-'*10+'error: idx out of range'+'-'*10)

    def sample(self, n_samples):
        if not self.texts: return [], []
        # 如果缓冲区数据不够，就全部返回
        k = min(len(self.texts), n_samples)
        indices = random.sample(range(len(self.texts)), k)
        return [self.texts[i] for i in indices], [self.labels[i] for i in indices]

class LocalScorer:
    """
    局部打分器 (Local Context Scorer)
    基于本地代理模型 (Surrogate Model) 计算每个span在当前句子中的重要性。
    """
    def __init__(self, surrogate_model, tokenizer, rate=1, buffer_size=200, device='cuda'):
        self.model = surrogate_model
        self.tokenizer = tokenizer
        self.device = device
        self.rate = rate
        self.buffer = ReservoirBuffer(buffer_size=buffer_size)
        # 优化器：由于只训练最后一层，学习率可以稍微大一点点 (1e-4 或 5e-5)
        # 注意：这里我们把 optimizer 设置为持久化，带momentum
        self.optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=1e-4)
        # --- 关键策略：冻结 BERT 主体，只训练分类头 ---
        # 这样即使只有10条数据，也不会导致模型崩坏
        for name, param in self.model.named_parameters():
            if "classifier" not in name: # 仅保留 classifier 层的梯度
                param.requires_grad = False
            else:
                print(f"将训练参数: {name}") # 确认一下只训练了头
        self.model.eval()
    def get_importance(self, sentence, spans, batch_size=64):
        # 1. 首先计算原始句子的预测结果 (Target Class)
        # 单独处理原始句子，避免和大量 Masked 句子一起且防止重复计算
        inputs_orig = self.tokenizer(sentence, return_tensors="pt", max_length=512, truncation=True).to(self.device)
        with torch.no_grad():
            outputs_orig = self.model(**inputs_orig)
            probs_orig = torch.softmax(outputs_orig.logits, dim=-1)[0] # Shape: [num_labels]
            target_class = torch.argmax(probs_orig).item()
            orig_prob_score = probs_orig[target_class]

        # 2. 分批处理 Masked Sentences，防止 OOM
        importance_scores_list = []
        
        # 预先生成所有 Masked 文本
        masked_sents_all = [sentence.replace(span['text'], "[MASK]") for span in spans]
        
        for i in range(0, len(masked_sents_all), batch_size):
            batch_sents = masked_sents_all[i : i + batch_size]
            
            inputs_batch = self.tokenizer(
                batch_sents, 
                return_tensors="pt", 
                max_length=512, 
                padding=True, 
                truncation=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs_batch = self.model(**inputs_batch)
                probs_batch = torch.softmax(outputs_batch.logits, dim=-1) # Shape: [batch, num_labels]
                
                # 获取 target_class 对应的概率
                batch_scores = probs_batch[:, target_class]
                importance_scores_list.append(batch_scores)
        
        if not importance_scores_list:
            return np.array([])

        # 拼接所有批次结果
        masked_probs = torch.cat(importance_scores_list)
        
        # 3. 计算重要性分数: 原始概率 - Mask后概率
        importance_scores = orig_prob_score - masked_probs
        
        # 归一化
        min_score = importance_scores.min()
        max_score = importance_scores.max()     
        if max_score > min_score:
            importance_scores = (importance_scores - min_score) / (max_score - min_score)
        else:
            importance_scores = torch.zeros_like(importance_scores)

        return importance_scores.cpu().numpy()



    def update(self, new_texts, new_labels, epochs=5, min_batch_size=32):
        """
        每轮调用此函数进行微调
        :param min_batch_size: 每次微调时的最小数据量。
                               如果 (新数据 + 回放数据) < min_batch_size，
                               会自动增加回放数据的数量来填补。
        """
        self.model.train()
        
        # 1. 确定回放数量
        # 基础回放量: 按 rate 比例
        n_replay_base = int(len(new_texts) * self.rate)
        
        # 补足量: 如果 (新数据 + 基础回放) 还没达到 min_batch_size，就多回放一点
        current_total = len(new_texts) + n_replay_base
        n_needed = max(0, min_batch_size - current_total)
        
        n_replay_final = n_replay_base + n_needed
        
        # 2. 从缓冲区采样
        replay_texts, replay_labels = self.buffer.sample(n_replay_final)
        
        # 3. 组合数据 (新数据必选 + 回放数据)
        combined_texts = list(new_texts) + list(replay_texts)
        combined_labels = list(new_labels) + list(replay_labels)
        
        print(f"Update: 新数据 {len(new_texts)} + 回放 {len(replay_texts)} | Total: {len(combined_texts)}")
        
        # 如果连凑都凑不够 min_batch_size (说明池子也空)，那有多少算多少
        if not combined_texts:
            return 0.0

        # 4. 数据预处理
        encodings = self.tokenizer(combined_texts, truncation=True, padding=True, max_length=128)
        dataset = FastListDataset(encodings, combined_labels)
        # batch_size 设为 len(dataset) 或者小一点，这里数据少，直接全量或者 8
        loader = DataLoader(dataset, batch_size=8, shuffle=True)

        # 3. 极速训练循环 (Native PyTorch Loop)
        total_loss = 0
        for epoch in range(epochs):
            total_loss = 0
            for batch in loader:
                # 搬运数据到 GPU
                batch = {k: v.to(self.device) for k, v in batch.items()}
                # 前向传播
                outputs = self.model(**batch)
                loss = outputs.loss
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            # (可选) 打印 loss 监控收敛
            # print(f"  Epoch {epoch+1} Loss: {total_loss/len(loader):.4f}")

        # 5. 训练完后，把新数据加入缓冲区，供未来回放
        self.buffer.add(new_texts, new_labels) 
        self.model.eval()
        return total_loss/len(loader)

    def save_model(self, save_path):
        """
        保存完整模型和分词器到本地
        """
        print(f"正在保存模型到: {save_path} ...")
        # 保存模型权重和配置文件
        self.model.save_pretrained(save_path)
        # 保存分词器
        self.tokenizer.save_pretrained(save_path)
        print("模型保存完成!")

