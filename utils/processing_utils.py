import matplotlib.pyplot as plt
import numpy as np
import time


def get_masked_sent(ori_text, spans):
    """
    此方法是为了把单个句子产生一批子代，子代的产生由mask跨度产生
    返回列表，列表是分别mask掉所有span的句子
    """
    # words = ori_text.split(' ')
    masked_pops = []
    for span in spans:
        mask_pop = ori_text[:span['start']]+'[MASK]'+ori_text[span['end']:]
        masked_pops.append(mask_pop)
        #print(f"masked_pops:{masked_pops}")
    return masked_pops
'''
def test_get_masked_sent(item):
    text, spans = item['text'], item['spans']
    masked_pops = get_masked_sent(text, spans)
    return masked_pops
'''
def template_sigmoid(logits, temperature):
    '''
    对logits进行带温度softmax
    '''
    damped_logit = logits / temperature
    batch_prob1 = 1 / (1 + np.exp(-damped_logit))
    batch_prob0 = 1 - batch_prob1
    return [batch_prob0, batch_prob1]



def get_vitim_scores(one_sent_embedding, model_cls):
    logits = model_cls(inputs_embeds=one_sent_embedding).logits
    probs = logits.softmax(dim=-1)
    return probs



def view_probs0(probs0, labels,path="workspace/logs/probs0"):
    x_indices = np.arange(len(probs0))
    y_values = probs0
    labels_ = labels
    colors = np.where(labels_ == "0", 'blue', 'red')
    plt.figure(figsize=(12, 6)) # 设置图表大小，使横坐标更清晰
    plt.scatter(
        x_indices,
        y_values,
        c=colors,  # 使用计算好的颜色数组
        s=5,      # 点的大小
        alpha=0.75, # 透明度
        marker='.' # 标记形状
    )
    plt.ylim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(path+f"{time.strftime('%Y%m%d%H%M%S', time.localtime())}.png")

def view_fine_tune_loss(fine_tune_loss,path="workspace/logs/fine_tune_loss"):
    plt.figure(figsize=(12, 6)) # 设置图表大小，使横坐标更清晰
    plt.plot(fine_tune_loss, c='blue', markersize=5, alpha=0.75, marker='.')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(path+f"{time.strftime('%Y%m%d%H%M%S', time.localtime())}.png")