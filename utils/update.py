'''
在线训练文件

'''
import torch
import random
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW


# ==========================================
# 2. 带有蓄水池采样的缓冲区 (学术界标准)
# ==========================================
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

    def sample(self, n_samples):
        if not self.texts: return [], []
        # 如果缓冲区数据不够，就全部返回
        k = min(len(self.texts), n_samples)
        indices = random.sample(range(len(self.texts)), k)
        return [self.texts[i] for i in indices], [self.labels[i] for i in indices]

# ==========================================
# 3. 核心：在线 BERT 学习器
# ==========================================
class OnlineBertLearner:
    def __init__(self, model, tokenizer, device, rate=2 ,buffer_size=200):
        self.device = device
        # print(f"正在加载模型: {model} 到 {self.device}...")
        
        self.model = model
        # self.model.to(self.device)
        self.tokenizer = tokenizer
        self.rate = rate
        
        # --- 关键策略：冻结 BERT 主体，只训练分类头 ---
        # 这样即使只有10条数据，也不会导致模型崩坏
        for name, param in self.model.named_parameters():
            if "classifier" not in name: # 仅保留 classifier 层的梯度
                param.requires_grad = False
            else:
                print(f"将训练参数: {name}") # 确认一下只训练了头
        
        # 初始化缓冲区
        self.buffer = ReservoirBuffer(buffer_size=buffer_size)
        
        # 优化器：由于只训练最后一层，学习率可以稍微大一点点 (1e-4 或 5e-5)
        # 注意：这里我们把 optimizer 设置为持久化，带momentum
        self.optimizer = AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=1e-4)

    def update(self, new_texts, new_labels, epochs=5):
        """
        每轮调用此函数进行微调
        """
        self.model.train()
        
        # 1. 经验回放：从缓冲区捞一点旧数据
        # 策略：混合 1:rate 的新旧数据
        replay_texts, replay_labels = self.buffer.sample(len(new_texts)*self.rate)
        
        if(type(new_texts)==[]):
            combined_texts = new_texts + replay_texts
            combined_labels = new_labels + replay_labels
        else:
            combined_texts = list(new_texts) + list(replay_texts)
            combined_labels = list(new_labels) + list(replay_labels)
        print(f"Update: 新数据 {len(new_texts)} + 回放 {len(replay_texts)} | Total: {len(combined_texts)}")

        # 2. 数据预处理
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

        # 4. 训练完后，把新数据加入缓冲区，供未来回放
        self.buffer.add(new_texts, new_labels)
        return total_loss/len(loader)

    def predict(self, texts):
        self.model.eval()
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return torch.argmax(logits, dim=-1).cpu().tolist()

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