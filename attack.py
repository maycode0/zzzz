import torch
import numpy as np
import argparse
import logging
from tqdm import tqdm

# 引入我们的组件
from utils.extract_span import SpanSelector
from utils.scorers import GlobalScorer, LocalScorer
from utils.rl_module import RLAgent
from utils.rewards import RewardCalculator
from utils.generator import T5Generator
# 假设黑盒模型和本地代理模型需要在这里加载
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import BertTokenizer, BertForSequenceClassification
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttackSystem:
    def __init__(self, args):
        self.device = args.device
        
        # 1. 加载组件
        logger.info("Initializing components...")
        # self.span_selector = SpanSelector()
        
        # Global Scorer
        logger.info("Loading Global Scorer...")

        self.global_scorer = GlobalScorer(
            model_path=args.global_model_path, 
            device=self.device
            )
        # 加载黑盒模型victim
        logger.info("Loading Blackbox Model...")
        blackbox_name = args.blackbox_model_path
        try:
            self.blackbox_model = AutoModelForSequenceClassification.from_pretrained(blackbox_name).to(self.device)
            self.blackbox_tokenizer = AutoTokenizer.from_pretrained(blackbox_name)
        except Exception as e:
            logger.error(f"Failed to load blackbox model: {e}")
            raise e
        
        # Local Scorer (Surrogate)
        # 这里使用一个标准的 BERT 作为 Surrogate，实际使用时请替换为你训练好的模型路径
        surrogate_name = args.surrogate_model_path
        logger.info(f"Loading Surrogate: {surrogate_name}")
        try:
            surrogate_model = AutoModelForSequenceClassification.from_pretrained(surrogate_name).to(self.device)
            surrogate_tokenizer = AutoTokenizer.from_pretrained(surrogate_name)
            self.local_scorer = LocalScorer(
                surrogate_model=surrogate_model, 
                tokenizer=surrogate_tokenizer, 
                rate=1, 
                buffer_size=200,
                device=self.device
                )
        except Exception as e:
            logger.error(f"Failed to load surrogate: {e}")
            raise e
        
        # Generator
        self.generator = T5Generator(
            model_name=args.generator_model_path,
            device=self.device
            )
        
        # RL Agent (8维特征)
        self.rl_agent = RLAgent(
            input_dim=8, 
            hidden_dim=32, 
            device=self.device
            )
        
        # Reward Calculator
        self.reward_calc = RewardCalculator(device=self.device)
        
        self.max_steps = args.max_steps

    def get_features(self, text, spans):
        """
        构造 RL 所需的特征矩阵
        [Global, Local, POS(5), Length(1)] -> 8 dims
        """
        if not spans:
            return np.array([]), 0.0, 0

        # 1. Global Scores
        span_texts = [s['text'] for s in spans]
        # 这里返回的就是0或1
        global_scores = self.global_scorer.predict(span_texts)
        # 2. Local Scores (Gradient-based)
        # 获取 Target Label (本地模型预测的)
        inputs = self.local_scorer.tokenizer(
            text, 
            return_tensors='pt', 
            truncation=True, 
            max_length=512
            ).to(self.device)
        with torch.no_grad():
            logits = self.local_scorer.model(**inputs).logits
            target_label = torch.argmax(logits).item()
            orig_prob = torch.softmax(logits, dim=1)[0, target_label].item()

        # 这里返回所有span的归一化后重要性分数
        local_scores = self.local_scorer.get_importance(text, spans)
        
        # 3. POS & Length
        features = []
        pos_map = {'NP': 0, 'VP': 1, 'ADJP': 2, 'ADVP': 3, 'PP': 4}
        
        for i, span in enumerate(spans):
            # POS One-hot
            pos_vec = [0] * 5
            for p in span['pos']:
                if p in pos_map:
                    pos_vec[pos_map[p]] = 1
            # pos_type = span.get('type', 'NP') 
            # if pos_type in pos_map:
            #     pos_vec[pos_map[pos_type]] = 1
            
            # Length (Normalized, max 10 words)
            length_val = span['len'] / 10.0
            
            # 确保 global_scores[i] 是标量
            g_score = global_scores[i] if len(global_scores) > i else 0.5
            l_score = local_scores[i]
            
            feat = [g_score, l_score] + pos_vec + [length_val]
            features.append(feat)
            
        return np.array(features), orig_prob, target_label

    def attack_single_sentence(self, original_text, spans):
        """
        攻击单条句子
        :param blackbox_model: function(text) -> int (0/1)
        """
        current_text = original_text
        # 这里使用黑盒模型查一次？
        orig_blackbox_label = blackbox(
            current_text, 
            self.blackbox_model, 
            self.blackbox_tokenizer
            )
        success = None
        for step in range(self.max_steps):
            # 1. 提取跨度
            # spans = self.span_selector.get_vulnerable_spans(current_text)
            if not spans:
                break
                
            # 2. 计算特征
            features, orig_prob, target_label = self.get_features(current_text, spans)
            if len(features) == 0: 
                break
            
            # 3. RL Selection
            # 传入 mask 逻辑可以在这里加
            action_idx = self.rl_agent.select_action(features)
            if isinstance(action_idx, list): action_idx = action_idx[0]
            
            if action_idx >= len(spans): action_idx = 0 # Safety check
            selected_span = spans[action_idx]
            
            # 4. T5 生成候选
            candidates = self.generator.generate_candidates(current_text, selected_span['text'])
            
            # 5. Local Scorer 筛选最佳候选
            best_candidate = None
            best_prob_drop = -float('inf')
            best_new_prob = orig_prob
            
            if not candidates:
                self.rl_agent.store_reward(-0.5) # 没有生成候选的惩罚
                continue

            for cand in candidates:
                print(f'-------cand{cand}-------')
                cand_text = current_text.replace(selected_span['text'], cand, 1)
                # Query Local Model
                inputs = self.local_scorer.tokenizer(cand_text, return_tensors='pt', truncation=True, max_length=512).to(self.device)
                with torch.no_grad():
                    logits = self.local_scorer.model(**inputs).logits
                    new_prob = torch.softmax(logits, dim=1)[0, target_label].item()
                    
                prob_drop = orig_prob - new_prob
                if prob_drop > best_prob_drop:
                    best_prob_drop = prob_drop
                    best_candidate = cand_text
                    best_new_prob = new_prob

            
            if best_candidate is None:
                self.rl_agent.store_reward(-1.0)
                continue
                
            # 6. 黑盒查询
            # blackbox_label = blackbox_model(best_candidate)
            blackbox_label = blackbox(best_candidate,self.blackbox_model, self.blackbox_tokenizer)
            success = (blackbox_label != orig_blackbox_label)
            # 在 attack.py 的循环里
            print(f"DEBUG: Span='{selected_span['text']}' -> Cand='{best_candidate}'")
            print(f"DEBUG: Local Prob Change: {orig_prob:.4f} -> {best_new_prob:.4f}")
            print(f"DEBUG: Blackbox Label: {blackbox_label} (Orig: {orig_blackbox_label})")
            # 7. 计算奖励
            reward, _ = self.reward_calc.calculate(
                success, orig_prob, best_new_prob, original_text, best_candidate, step
            )
            self.rl_agent.store_reward(reward)
            
            # 8. 在线微调
            # 如果本地模型认为依然是 target_label (best_new_prob > 0.5), 但黑盒已经翻转了 -> 微调
            # 或者本地模型认为翻转了，但黑盒没翻转 -> 微调
            # 简单逻辑：只要不一致就微调
            local_pred = target_label if best_new_prob > 0.5 else (1 - target_label)
            if local_pred != blackbox_label:
                # logger.info("Online Finetuning Surrogate...")
                self.local_scorer.update([best_candidate], [blackbox_label])
            
            # 更新文本
            current_text = best_candidate
            
            if success:
                logger.info(f"Attack Success! Step {step}: {orig_blackbox_label} -> {blackbox_label}")
                break
            else:
                logger.info(f"Attack Failed! Step {step}: {orig_blackbox_label} -> {blackbox_label}")

                
        
        # 9. Episode 结束，更新 RL
        self.rl_agent.update()
        return current_text, success

# Mock for testing

def blackbox(text, model, tokenizer):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        # 输出预测分类结果0还是1
        logits = model(**inputs).logits
        pred = torch.argmax(logits, dim=1).item()
    return pred





from common_utils.processing_utils import load_processed_dataset


parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--data", type=str, default='datasets/imdb_1k_span.json')
parser.add_argument("--global_model_path", type=str, default="distilroberta-base") # 使用默认
parser.add_argument("--surrogate_model_path", type=str, default="textattack/bert-base-uncased-imdb")
parser.add_argument("--blackbox_model_path", type=str, default="textattack/bert-base-uncased-SST-2")
parser.add_argument("--generator_model_path", type=str, default="../models/generator_model_path")
parser.add_argument("--max_steps", type=int, default=10)
args = parser.parse_args()

attacker = AttackSystem(args)
# 黑盒
# 数据
data = load_processed_dataset(args.data)
# Test
# sample_text = "The movie was absolutely terrible and I hated it."
total = 0
success = 0
for sample in data[0:10]:
    text = sample['text']
    label = sample['label']

    spans = sample['spans']
    adv_text, flag = attacker.attack_single_sentence(text,spans)
    if flag:
        success += 1
    total += 1
    print(f"Total: {total}, Success: {success}")
    # print(f"Original: {text}")
    # print(f"Adversarial: {adv_text}")
print(f"Success Rate: {success / total}")



