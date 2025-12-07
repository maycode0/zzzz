import numpy as np
import torch

class AttackEnvironment:
    def __init__(self, local_model, target_model, fill_in_blank_model, sensitivity_model):
        self.target_model = target_model
        self.local_model = local_model
        self.fib_model = fill_in_blank_model
        self.sensitivity_model = sensitivity_model
        
    def get_state(self, sentence):
        # 1. 抽取跨度
        spans = extract_spans(sentence)
        # 2. 计算全局敏感性 (你的模型)
        global_scores = self.sensitivity_model(sentence, spans)
        # 3. 计算本地模型对各跨度Mask后的预测变化
        local_scores = self.get_local_impact(sentence, spans)
        
        # 状态向量：融合敏感性和本地影响
        state = np.concatenate([global_scores, local_scores])
        return state, spans

class PSO_Infiller:
    """
    PSO 用于在给定 Mask 位置后，寻找最佳的填空内容
    """
    def __init__(self, fib_model, population_size=20):
        self.fib_model = fib_model
        self.pop_size = population_size
        
    def optimize(self, masked_sentence, target_label):
        # 初始化粒子：从填空模型的 Top-K 预测中随机采样
        particles = self.initialize_particles(masked_sentence)
        global_best_sentence = None
        global_best_score = -float('inf')

        for iteration in range(self.max_iter):
            for p in particles:
                # 1. 生成对抗样本
                adv_sentence = p.generate_sentence()
                
                # 2. 计算 Fitness
                # Fitness = 攻击成功率 (Logits差值) + 语义相似度Penalty
                fitness = self.calculate_fitness(adv_sentence, target_label)
                
                # 3. 更新粒子 (PSO 核心公式)
                # 在这里，速度(Velocity)可以定义为“在词向量空间移动的方向”
                # 或者简单的离散操作：以一定概率替换为 Global Best 中的词
                p.update_velocity(global_best_sentence)
                p.update_position()
                
                if fitness > global_best_score:
                    global_best_score = fitness
                    global_best_sentence = adv_sentence
                    
        return global_best_sentence, global_best_score

class RL_SpanSelector:
    """
    RL 用于决定 Mask 哪些位置
    """
    def __init__(self):
        self.policy_net = PolicyNetwork() # 输入状态，输出跨度选择的概率
        self.optimizer = torch.optim.Adam(self.policy_net.parameters())

    def select_action(self, state):
        # 根据敏感性分数 State，选择要 Mask 的跨度索引
        probs = self.policy_net(state)
        action = torch.distributions.Categorical(probs).sample()
        return action

    def update(self, rewards, log_probs):
        # 标准的 Policy Gradient 更新
        loss = -torch.mean(rewards * log_probs)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

# --- 主循环 ---
def main_attack_flow(sentence, label):
    env = AttackEnvironment(...)
    rl_agent = RL_SpanSelector()
    pso_optimizer = PSO_Infiller(...)

    state, spans = env.get_state(sentence)
    
    # 1. RL 决定攻击位置
    span_idx = rl_agent.select_action(state)
    masked_sent = apply_mask(sentence, spans[span_idx])
    
    # 2. PSO 决定攻击内容 (填什么词)
    best_adversarial_example, reward = pso_optimizer.optimize(masked_sent, label)
    
    # 3. 反馈给 RL
    # 如果 PSO 找到了非常棒的对抗样本，RL 就会记住“选这个跨度是对的”
    rl_agent.update(reward, ...)
    
    return best_adversarial_example