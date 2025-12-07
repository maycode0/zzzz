import numpy as np
'''
动态置信因子模块:不依赖于victim模型的输出，依赖于攻击轮次，开环
'''


def alpha_t(global_probs,ori_probs,new_probs,it=20):
    confidence_scores = a_t * global_probs + (1-a_t) * (ori_probs - new_probs)
    a_t = a_t + (it+1) * 0.2
    return confidence_scores

'''
动态置信因子模块:依赖与交付给victim模型的输出，闭环
'''

class FidelityManager:
    def __init__(self, initial_alpha=0.8, smooth_factor=0.9):
        self.fidelity_history = initial_alpha # 初始契合度
        self.beta = smooth_factor   # 平滑因子 (EMA)
        
    def update(self, shadow_labels, victim_labels):
        """
        根据本轮 Batch 的一致性更新契合度
        """
        # shadow_labels: [0, 1, 1...] (Shadow 的硬标签预测)
        matches = (shadow_labels == victim_labels).mean()
        
        # 指数移动平均 (EMA) 更新
        self.fidelity_history = self.beta * self.fidelity_history + (1 - self.beta) * matches
        print('全局因子更新...')
        
    def get_alpha(self):
        """
        计算动态置信因子 alpha
        Fidelity 越低 (Shadow不可信) -> alpha 越大 (信赖 Global)
        """
        # 简单的线性映射，或者使用之前讨论的非线性截断
        # 限制 alpha 在 [0.1, 0.9] 之间
        raw_alpha = self.fidelity_history
        return np.clip(raw_alpha, 0.1, 0.99)

def test():

    s_l1 = [1,0,1,1,0]
    s_l2 = [0,1,0,0,1]
    v_l = [1,0,1,1,0]

    fidelity_manager = FidelityManager()
    epochs = 10
    for epoch in range(epochs):
        fidelity_manager.update(s_l1,v_l)
        alpha = fidelity_manager.get_alpha()
        print(f"Epoch {epoch+1}:{alpha}")
# test()