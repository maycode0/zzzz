import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=32, num_heads=4):
        """
        Attention-based Policy Network
        结合 Self-Attention 机制，实现上下文感知的跨度选择。
        """
        super(PolicyNetwork, self).__init__()
        
        # 1. 特征映射: 将低维特征映射到高维隐空间
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # 2. Self-Attention: 捕捉跨度之间的依赖关系
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # 3. 决策层
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1) 

    def forward(self, x):
        # x shape: (batch_size, num_spans, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(0)
            
        # Projection
        x_emb = self.embedding(x)
        
        # Attention
        attn_output, _ = self.attention(x_emb, x_emb, x_emb)
        
        # Residual + Norm (标准的 Transformer Block 操作)
        x = self.layer_norm(x_emb + attn_output)
        
        # MLP
        x = self.fc1(x)
        x = self.relu(x)
        weights = self.fc2(x) 
        
        return weights.squeeze(-1)

class RLAgent:
    def __init__(self, input_dim=8, hidden_dim=32, lr=0.001, device='cuda'):
        self.device = device
        self.policy = PolicyNetwork(input_dim, hidden_dim).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.saved_log_probs = []
        self.saved_entropies = [] # 新增：存储熵
        self.rewards = []
        self.loss_history = []

    def select_action(self, features, k=1):
        """
        根据特征选择动作（跨度索引）。
        features: numpy array, shape (num_spans, input_dim)
        k: 选择多少个跨度
        """
        if len(features) == 0:
            return []
            
        features = torch.from_numpy(features).float().to(self.device)
        
        # 1. 网络打分
        # PolicyNetwork 会自动处理维度，输出 (1, num_spans)
        scores = self.policy(features) 
        
        # 2. 计算概率 (Softmax)
        probs = torch.softmax(scores, dim=1)
        
        # 3. 根据概率采样 (Sampling)
        # 这一步体现了“探索”，不再是每次都选分数最高的
        try:
            m = torch.distributions.Categorical(probs)
            # 如果 k 超过了跨度总数，就限制 k
            num_spans = features.shape[0]
            real_k = min(k, num_spans)
            
            # sample 参数：sample_shape
            # 注意：Categorical.sample 可能会返回重复的索引，如果 k > 1
            # 如果不允许重复，需要用 multinomial 或者循环采样
            # 这里简单起见，如果 k 比较小，直接采样；如果有重复，去重后再补
            action_indices = m.sample(sample_shape=torch.Size([real_k]))
            
            # 4. 记录 log_prob 用于后续反向传播
            # 这里记录的是这次选择的总 log_prob
            # self.saved_log_probs.append(m.log_prob(action_indices).sum())
            # 记录熵，用于正则化 (鼓励探索)
            # self.saved_entropies.append(m.entropy().mean())
            # 修改为
            log_probs = m.log_prob(action_indices) # shape: (k,)
            if log_probs.dim() == 0: # 处理 k=1 的情况
                log_probs = log_probs.unsqueeze(0) # shape: (1,)
            # 将 tensor 拆分为 list 并 extend
            # 注意：为了保持计算图，不要 .item()，而是存 tensor 列表
            for lp in log_probs:
                self.saved_log_probs.append(lp)
            # 对于熵，由于是同一个分布，每个 action 共享同一个 entropy
            dist_entropy = m.entropy().mean()
            for _ in range(len(log_probs)):
                self.saved_entropies.append(dist_entropy)
            # 展平并转为 list
            indices = action_indices.squeeze().tolist()
            if isinstance(indices, int):
                return [indices]
            return indices
            
        except Exception as e:
            # 如果出现数值不稳定等问题，回退到随机选择或最大值选择
            print(f"RL Sampling Error: {e}, falling back to top-k")
            _, indices = torch.topk(scores, k=min(k, scores.size(1)))
            return indices.squeeze().tolist()

    def store_reward(self, reward):
        self.rewards.append(reward)

    def update(self,entropy_coef=0.01):
        """
        根据一轮攻击的结果更新网络
        """
        if not self.saved_log_probs:
            return

        # 检查对齐问题 (Critical Fix)
        if len(self.saved_log_probs) != len(self.rewards):
            # 如果不一致，截断到最短长度，防止报错，但打印警告
            min_len = min(len(self.saved_log_probs), len(self.rewards))
            print(f"[RL Warning] Log_probs ({len(self.saved_log_probs)}) and Rewards ({len(self.rewards)}) length mismatch! Truncating to {min_len}.")
            self.saved_log_probs = self.saved_log_probs[:min_len]
            self.saved_entropies = self.saved_entropies[:min_len]
            self.rewards = self.rewards[:min_len]
        R = 0
        policy_loss = []
        returns = []
        
        # 计算折扣回报
        for r in self.rewards[::-1]:
            R = r + 0.99 * R # 0.99 是折扣因子
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        
        # 归一化回报，稳定训练
        if returns.std() > 1e-5:
            returns = (returns - returns.mean()) / (returns.std() + 1e-5)
        
        # 对齐长度（防止 update 被调用时 log_probs 和 rewards 数量不一致）
        n = min(len(self.saved_log_probs), len(returns))
        
        for i in range(n):
            log_prob = self.saved_log_probs[i]
            entropy = self.saved_entropies[i]
            R = returns[i]
            # 损失函数 = - log_prob * Reward
            loss = -log_prob * R - entropy_coef * entropy
            policy_loss.append(loss)
            # policy_loss.append(-log_prob * R)
            
        if policy_loss:
            self.optimizer.zero_grad()
            loss = torch.stack(policy_loss).sum()
            loss.backward()
            self.optimizer.step()
            self.loss_history.append(loss.item())
        
        # 清空缓存
        self.saved_log_probs = []
        self.saved_entropies = [] # 新增：清空熵缓存
        self.rewards = []
        
    def save_model(self, path):
        torch.save(self.policy.state_dict(), path)
        
    def load_model(self, path):
        self.policy.load_state_dict(torch.load(path))
