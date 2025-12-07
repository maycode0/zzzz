from transformers import BertTokenizer, BertModel, BertForSequenceClassification, T5Tokenizer, T5ForConditionalGeneration
import joblib
import random
from utils.extract_span import SpanSelector
from utils.processing_utils import get_vitim_scores, template_sigmoid,view_fine_tune_loss
from common_utils.processing_utils import gen_json, load_processed_dataset,get_batch_embedding
from common_utils.processing_utils import get_topk
from model_fill import fill_mask
import numpy as np
from utils.feat import Feature
import time
import json
import math
from rich import print
from utils.alpha_t import FidelityManager
from utils.update import OnlineBertLearner
from utils.rl_module import RLAgent
from utils.pso_module import PSOAttack


model_path = 'models/bert-base-uncased-imdb'
fill_model_name = 'models/t5-base'
victim_model_path = 'models/bert-base-uncased-SST-2'
# autodl model path
# model_path = '../BERT-Attack/bert-base-uncased-imdb'
# fill_model_name = '../models/t5-base'
# victim_model_path = '../models/bert-base-uncased-SST-2'
global_model_path = 'die/models/logistic_model20251203194720.joblib'
device = 'cuda'
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertModel.from_pretrained(model_path).to(device)
model_cls = BertForSequenceClassification.from_pretrained(victim_model_path).to(device)
shadow_model = BertForSequenceClassification.from_pretrained(model_path).to(device)
learner = OnlineBertLearner(shadow_model, tokenizer, device)
tokenizer_t5 = T5Tokenizer.from_pretrained(fill_model_name,legacy=False)
model_t5 = T5ForConditionalGeneration.from_pretrained(fill_model_name).to(device)
global_model = joblib.load(global_model_path)
fidelity_manager = FidelityManager()


def attack(global_model,model,shadow_model,model_cls,tokenizer,model_t5,tokenizer_t5,device):

    # 准备模型
    success = 0
    total = 0
    success_advs = []
    fine_tune_loss = []
    loss = 0
    # 参数设置
    temperature = 1.0
    k = 10
    rl_agent = RLAgent(input_dim=3, device=device)
    # rl_agent = RLAgent(input_dim=2, device=device)

    pso_attacker = PSOAttack(shadow_model ,model_cls, model_t5, tokenizer_t5, tokenizer, device=device)

    # 准备数据
    # ori_data_fp = 'workspace/datasets/imdb_1k.tsv'
    # span_selector = SpanSelector()
    # gen_json(span_selector, fp=ori_data_fp)
    # 此处是处理完了
    data_fp = 'die/datasets/imdb_1k20251202193510.json'
    # 所有数据在这
    data = load_processed_dataset(data_fp)
    # random.shuffle(data)
    data = data[0:3]
    for text in data:
        total += 1
        # 获取每个句子产生的span的start和end
        span_length = len(text['spans'])
        k = min(k,math.ceil(span_length*0.2))
        masked_sent = []
        spans = text['spans']
        label = int(text['label'])
        # 计算所有跨度的全局分数
        all_span = [span['text'] for span in spans]
        all_span_embedding = get_batch_embedding([all_span],tokenizer,model)[0].cpu().numpy()
        logics = global_model.decision_function(all_span_embedding)
        global_probs = template_sigmoid(logics, temperature)[label]

        # 计算原始预测分数
        text = text['text']
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to('cuda')
        ori_probs = shadow_model.model(**inputs).logits.softmax(dim=-1).max(dim=-1).values.cpu().detach().numpy()
        
        for span in spans:
            start, end = span['start'], span['end']
            # 然后将span位置给mask掉
            masked_ = text[:start] + '[MASK]' + text[end:]
            masked_sent.append(masked_)
        one_sent_embedding = get_batch_embedding([masked_sent],tokenizer,model)[0].unsqueeze(1)

        # 使用本地模型计算计算mask掉的句子的prob得分
        scores = get_vitim_scores(one_sent_embedding, shadow_model.model)
        # 获取mask后模型预测还是原标签分类的概率是多少
        new_probs = scores[:,label].cpu().detach().numpy()
        # new_labels = scores.max(dim=-1).indices.cpu().detach().numpy()
        # 计算公式为：(原预测分数-mask掉span后的预测分数)*(1-全局加权分数)+(原预测label!=mask掉跨度后的label)*全局加权分数
        # mask_important_scores = (ori_probs - new_probs) * (1 - global_probs) + (new_labels != label) * global_probs
        
        '''
        新的计算方法：
            score = a(t) * I_G(s) + (1-a(t)) * I_L(s)
                a(t) 是温度参数
                I_G(s) 是全局跨度极性模型的分数 = global_probs
                I_L(s) 是本地跨度极性模型的分数 = P_shadow(y_ori | s) - P_shadow(y_ori | s/[mask])
        '''
        attack_timer = 5
        try_time = 0
        for _ in range(attack_timer):
            flag = False
            a_t = fidelity_manager.get_alpha()
            # shadow_scores = a_t * global_probs + (1-a_t) * (ori_probs - new_probs)
            # shadow_scores = (1-a_t) * global_probs + a_t * (ori_probs - new_probs)
            '''
            核心算法改进点1，使用强化学习或PSO寻找合适的跨度进行扰动
            '''
            # top_indices, top_values = get_topk(shadow_scores,k)
            
            # --- RL 模块集成 ---
            local_scores = ori_probs - new_probs
            alpha_column = np.full((len(global_probs), 1), a_t)
            # 拼接特征: [global_score, local_score, alpha_t]
            # global_probs 是 shape (num_spans,), 需要 reshape 成 (num_spans, 1)
            # local_scores 是 shape (num_spans,), 需要 reshape 成 (num_spans, 1)
            span_features = np.stack([global_probs, local_scores], axis=1) # (num_spans, 2)
            span_features = np.concatenate([span_features, alpha_column], axis=1) # (num_spans, 3)
            
            top_indices = rl_agent.select_action(span_features, k=k)
            # 确保 top_indices 是 list
            if isinstance(top_indices, int): top_indices = [top_indices]
            
            topk_span_sents = [masked_sent[i] for i in top_indices]
            '''
            核心算法改进点2，使用强化学习或PSO对所选跨度的填词进行约束，来增强攻击可能性
            '''
            # filled_sents,fill_content = fill_mask(topk_span_sents,model_t5,tokenizer_t5)
            
            # --- PSO 模块集成 ---
            # PSO 针对每个 masked_sentence 进行优化
            filled_sents = []
            fill_content = []
            '''
                对新生成的句子使用shadow模型来预测结果
            '''
            shadow_labels = []
            # 现在的逻辑每次循环只返回一个句子，即一个span产生的句子只会产生一个新句子
            for m_sent in topk_span_sents:
                # 针对当前句子进行 PSO 搜索
                # 注意：PSOAttack.optimize 返回 (best_sent, best_content)
                best_sent, best_content, best_label = pso_attacker.optimize(m_sent, label)
                filled_sents.append(best_sent)
                fill_content.append(best_content)
                shadow_labels.append(best_label)
            filled_embedding = get_batch_embedding([filled_sents],tokenizer,model)[0].unsqueeze(1)
            '''
                对新生成的句子使用vitim模型来预测结果
            '''
            vitim_scores = get_vitim_scores(filled_embedding, model_cls)
            # filled_scores = vitim_scores[:,label].cpu().detach().numpy()
            vitim_labels = vitim_scores.max(dim=-1).indices.cpu().detach().numpy()
            # shadow_probs = get_vitim_scores(filled_embedding, shadow_model.model)
            # shadow_filled_scores = shadow_probs[:,label].cpu().detach().numpy()
            # shadow_labels = shadow_probs.max(dim=-1).indices.cpu().detach().numpy()
            '''
            什么叫扰动样本？
            1. shadow认为是原标签，victim认为是原标签，攻击失败，放入经验池,强化认知
            2. shadow认为是原标签，victim认为是对抗标签，攻击成功，放入经验池，强化认知
            3. shadow认为是对抗标签，victim认为是原标签，攻击失败，不应该放入经验池,增加一定探索性
            4. shadow认为是对抗标签，victim认为是对抗标签，攻击成功，放入经验池，强化认知
            '''
            buffer_text = []
            buffer_label = []
            buffer_index = 0
            current_step_reward = 0.0
            for s_p, v_p in zip(shadow_labels, vitim_labels): # 经验回放训练,将难负样本放入经验回放缓冲区
                try_time += 1
                buffer_label.append(vitim_labels[buffer_index])
                buffer_text.append(filled_sents[buffer_index])
                if s_p == label and v_p == label:
                    # 1. shadow认为是原标签，victim认为是原标签，攻击失败，放入经验池
                    # 保持一致性
                    # current_step_reward -= 0.1
                    rl_agent.store_reward(-0.1)
                elif s_p == label and v_p != label:
                    # 2. shadow认为是原标签，victim认为是对抗标签，攻击成功，放入经验池
                    # “你太迟钝了，这个样本其实是可以攻击成功的”
                    if not flag: 
                        print(f'句{total}第{try_time}次攻击成功!')
                        success += 1
                        success_advs.append(
                            Feature(
                                text=text, 
                                label=label, 
                                shadow_label=int(shadow_labels[buffer_index]), 
                                victim_label=int(vitim_labels[buffer_index]), 
                                spans=[spans[top_indices[buffer_index]],
                                fill_content[buffer_index]],
                                adv=filled_sents[buffer_index]
                                ).__dict__)
                    flag = True
                    # --- RL Reward: Success ---
                    # 攻击成功，给予正向奖励，尝试次数越少奖励越高
                    rl_reward = 10.0 - (0.5 * try_time)
                    # current_step_reward += rl_reward
                    rl_agent.store_reward(rl_reward) # 直接存
                elif s_p != label and v_p == label:
                    # 3. shadow认为是对抗标签，victim认为是原标签，攻击失败，放入经验池
                    # “你太敏感了，这个样本其实并没有攻击成功”
                    # --- RL Reward: Fail (Shadow fooled but Victim not) ---
                    # 这种情况比较复杂，可能是本地模型太弱，给个小惩罚
                    # current_step_reward-=0.5
                    rl_agent.store_reward(-0.5)
                elif s_p != label and v_p != label:
                    # 4. shadow认为是对抗标签，victim认为是对抗标签，攻击成功，放入经验池
                    if not flag: 
                        success += 1
                        print(f'句{total}第{try_time}次攻击成功!')
                        success_advs.append(
                            Feature(
                                text=text, 
                                label=label, 
                                shadow_label=int(shadow_labels[buffer_index]), 
                                victim_label=int(vitim_labels[buffer_index]), 
                                spans=[spans[top_indices[buffer_index]],
                                fill_content[buffer_index]],
                                adv=filled_sents[buffer_index]
                                ).__dict__)
                    flag = True
                    # --- RL Reward: Success ---
                    rl_reward = 10.0 - (0.5 * try_time)
                    # current_step_reward += rl_reward
                    rl_agent.store_reward(rl_reward) # 直接存
                buffer_index += 1
            
            # 如果这一轮所有 buffer 里的都试过了还没成功（或者没进 buffer）
            # if not flag:
            #     # --- RL Reward: Fail ---
            #     # 整个 batch 都没成功，给个惩罚
            #     current_step_reward-=1.0
            # rl_agent.store_reward(current_step_reward)
            rl_agent.update()
        
            # fidelity_manager.update(shadow_labels, vitim_labels) # 全局因子更新
            # 更新模型
            if len(buffer_text) > 0:
                print(f'buffer加入{len(buffer_text)}条样本')
                loss = shadow_model.update(buffer_text, buffer_label)
                fine_tune_loss.append(loss)
            else:
                fine_tune_loss.append(loss)
            if flag:
                print(f'攻击{try_time}次, 成功攻击!停止攻击:{success}/{total}')
                break
            print(f'第{total}句攻击失败，总攻击{try_time}次!')
        print(f'已攻击{total}个样本')
    save_dir = f"die/saved_models/online_bert_final_{time.strftime('%Y%m%d%H%M%S', time.localtime())}"
    shadow_model.save_model(save_dir)
    print(f'攻击成功数:{success}')
    print(f'攻击总数:{total}')
    print(f'攻击成功率:{success/total}')
    # 保存成功攻击样本
    with open(f'die/datasets/success_log_{time.strftime("%Y%m%d%H%M%S", time.localtime())}.json', 'w', encoding='utf-8') as f:
        json.dump(success_advs, f, ensure_ascii=False, indent=4)
        print(f'已保存{success}个成功攻击样本到文件')
    
    # --- 保存 RL 模型 ---
    rl_save_path = f"die/saved_models/rl_agent_{time.strftime('%Y%m%d%H%M%S', time.localtime())}.pth"
    rl_agent.save_model(rl_save_path)
    print(f'已保存 RL 策略网络到: {rl_save_path}')
    
    # --- 保存 RL Loss ---
    # rl_loss_log_path = f"workspace/datasets/rl_loss_{time.strftime('%Y%m%d%H%M%S', time.localtime())}.json"
    # with open(rl_loss_log_path, 'w', encoding='utf-8') as f:
    #     json.dump(rl_agent.loss_history, f)
    #     print(f'已保存 RL Loss 历史到: {rl_loss_log_path}')
        
    print("绘制本地模型微调 Loss:")
    view_fine_tune_loss(fine_tune_loss)
    
    # if len(rl_agent.loss_history) > 0:
    print("绘制 RL 训练 Loss:")
    view_fine_tune_loss(rl_agent.loss_history,path="die/logs/rl_loss")
       
attack(global_model,model,learner,model_cls,tokenizer,model_t5,tokenizer_t5,device=device)
