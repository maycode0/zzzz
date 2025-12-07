'''
在线训练文件

'''


import torch
import random
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
import time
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

# ==========================================
# 模拟你的业务流程
# ==========================================
'''
tokenizer = BertTokenizer.from_pretrained("models/bert-base-uncased-imdb")
model = BertForSequenceClassification.from_pretrained("models/bert-base-uncased-imdb", num_labels=2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
learner = OnlineBertLearner(model, tokenizer, device) # 加载 bert-base-imdb

# 模拟 3 轮
epochs = 5
new_text = [
    ['The sunrise this morning was absolutely breathtaking.', 0],
    ['I am incredibly disappointed with the service I received.', 1],
    ['She has a wonderful personality that lights up the room.', 0],
    ['My flight was delayed for over five hours, ruining my plans.', 1],
    ['This is the best gift I have ever received!', 0],
    ['I feel so lonely and isolated right now.', 1],
    ['The team did a fantastic job on the project.', 0],
    ['The food at that restaurant was cold and tasteless.', 1],
    ['I am so grateful for all the support my friends gave me.', 0],
    ['My car broke down in the middle of nowhere.', 1],
    ['Winning the championship felt like a dream come true.', 0],
    ['I regret buying this phone; it is full of bugs.', 1],
    ['The movie was a masterpiece of storytelling.', 0],
    ['I have a terrible headache that won\'t go away.', 1],
    ['Her laughter is contagious and makes everyone smile.', 0],
    ['The rudeness of the staff was unacceptable.', 1],
    ['I finally got the promotion I worked so hard for.', 0],
    ['This was a complete waste of my time and money.', 1],
    ['The concert was an unforgettable experience.', 0],
    ['I am extremely anxious about the upcoming interview.', 1],
    ['It is such a joy to watch my children grow up.', 0],
    ['The news about the accident was devastating.', 1],
    ['I love how easy this software is to use.', 0],
    ['I am sick of dealing with these constant errors.', 1],
    ['The vacation was relaxing and exactly what I needed.', 0],
    ['I felt humiliated when he shouted at me in public.', 1],
    ['This chocolate cake is simply divine.', 0],
    ['The ending of the book was confusing and unsatisfying.', 1],
    ['I am so proud of what we achieved together.', 0],
    ['The noise from the construction site is driving me crazy.', 1],
    ['Receiving that letter made my whole week.', 0],
    ['I felt betrayed by my best friend\'s lies.', 1],
    ['Everything is going exactly according to plan.', 0],
    ['The traffic jam caused me to miss the meeting.', 1],
    ['I admire her courage and determination.', 0],
    ['The hotel room was dirty and smelled awful.', 1],
    ['Thank you for being so kind and understanding.', 0],
    ['I am completely exhausted and burnt out.', 1],
    ['The view from the top of the mountain was spectacular.', 0],
    ['I am worried that I won\'t be able to pay the bills.', 1],
    ['He is always so helpful and generous with his time.', 0],
    ['I feel trapped in a job I despise.', 1],
    ['The surprise party was a huge success.', 0],
    ['The instructions were unclear and very frustrating.', 1],
    ['I feel refreshed and full of energy today.', 0],
    ['Losing my wallet caused me a lot of stress.', 1],
    ['The customer support team was very responsive and polite.', 0],
    ['It is heartbreaking to see so much suffering.', 1],
    ['I am optimistic about the future.', 0],
    ['The constant criticism is really hurting my self-esteem.', 1]
]
for round_id in range(epochs):
    print(f"\n--- Round {round_id+1} ---")
    setp = 0
    # 你的算法产生了 10 条数据 (假设一半是0，一半是1)
    new_texts, new_labels = zip(*new_text[setp:setp+10])
    setp += 10
    # 更新模型
    learner.update(new_texts, new_labels)
    
    # 验证逼近效果
    test_pred = learner.predict(["The food at that restaurant was cold and tasteless."])
    print(f"The food at that restaurant was cold and tasteless. 的预测: {test_pred[0]}")

# 所有轮次结束后保存模型
save_dir = f"workspace/saved_models/online_bert_final_{time.strftime('%Y%m%d%H%M%S', time.localtime())}"
learner.save_model(save_dir)
'''