import difflib
import math
try:
    from sentence_transformers import SentenceTransformer, util
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False

class RewardCalculator:
    def __init__(self, semantic_weight=5.0, step_penalty=0.1, device='cuda'):
        self.semantic_weight = semantic_weight
        self.step_penalty = step_penalty
        
        # 加载轻量级语义模型 (SBERT - 性能优于 USE)
        self.sim_model = None
        if HAS_SBERT:
            try:
                # print("Loading Semantic Model (all-MiniLM-L6-v2)...")
                # 'all-MiniLM-L6-v2' 是目前性价比最高的模型，速度快且效果好
                self.sim_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
            except Exception as e:
                print(f"Warning: Failed to load SentenceTransformer: {e}")
        else:
            print("Warning: sentence-transformers not installed. Using difflib for similarity.")

    def calculate(self, blackbox_success, orig_prob, new_prob, orig_text, new_text, steps):
        """
        计算混合奖励
        """
        # 1. 硬奖励 (Hard Reward)
        r_hard = 10.0 if blackbox_success else 0.0
        
        # 2. 软奖励 (Soft Reward)
        prob_drop = max(0, orig_prob - new_prob)
        r_soft = prob_drop * 10.0 
        
        # 3. 语义惩罚 (Semantic Penalty)
        if self.sim_model:
            # 计算 Embedding 的余弦相似度
            emb1 = self.sim_model.encode(orig_text, convert_to_tensor=True)
            emb2 = self.sim_model.encode(new_text, convert_to_tensor=True)
            similarity = util.cos_sim(emb1, emb2).item()
        else:
            # Fallback: 字符级编辑距离
            similarity = difflib.SequenceMatcher(None, orig_text, new_text).ratio()
        
        r_sem = 0.0
        # 阈值惩罚：如果相似度低于 0.8，给予惩罚
        if similarity < 0.8:
            r_sem = -self.semantic_weight * (0.8 - similarity)
            
        # 4. 步数惩罚 (Step Cost)
        r_step = -self.step_penalty * steps
        
        total_reward = r_hard + r_soft + r_sem + r_step
        
        return total_reward, {
            "r_hard": r_hard,
            "r_soft": r_soft,
            "r_sem": r_sem,
            "r_step": r_step,
            "sim": similarity
        }
