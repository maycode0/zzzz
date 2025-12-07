import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import time
from transformers import BertTokenizer
from sklearn.utils import shuffle
import joblib

def train_logistic_regression(spans_embedding,labels):
    # ==========================================
    # 1. 模拟数据 (替换为你真实的 BERT 向量和标签)
    # ==========================================
    # 假设有 90,000 条数据，BERT 向量维度为 768
    '''
    n_samples = 90000
    n_features = 768

    print(f"正在生成模拟数据 ({n_samples}x{n_features})...")
    # 这里随机生成数据仅供演示代码运行
    X = np.random.randn(n_samples, n_features)
    # 随机生成 0/1 标签
    y = np.random.randint(0, 2, n_samples)
    # 划分训练集和测试集 (保留 20% 验证)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    '''
    X_train, y_train = shuffle(spans_embedding, labels, random_state=42)
    # 关键参数配置详解：
    # solver='lbfgs': 官方推荐的默认优化器，内存效率高，跑 9万条数据非常快。
    # penalty='l2':   标准正则化，防止过拟合，平滑权重。
    # C=0.1:          【关键点】正则化强度的倒数。
    #                 默认是 1.0。
    #                 设为 0.1 或 0.01 可以"强行"限制模型权重，
    #                 让输出的概率更克制、更向 0.5 靠拢（削弱极端极性）。
    # max_iter=1000:  增加迭代次数，确保模型在 9万条数据上完全收敛。

    print("开始训练逻辑回归模型...")
    clf = LogisticRegression(
        solver='lbfgs', 
        penalty='l2',   
        C=0.1,          # <--- 想要概率更平滑/保守，把这个数改小 (如 0.01)
        max_iter=1000, 
        n_jobs=-1,      # 使用所有 CPU 核心加速
        class_weight='balanced',
        random_state=42
    )
    clf.fit(X_train, y_train)
    print("训练完成！")
    joblib.dump(clf, f'workspace/models/logistic_model{time.strftime("%Y%m%d%H%M%S")}.joblib')
    print("模型已保存！")
    # ==========================================
    # 3. 预测与概率获取
    # ==========================================
    # 注意：我们不要 predict() 的 0/1 结果，我们要 predict_proba() 的概率
'''
    # 获取测试集的前 5 个样本的概率
    probs = clf.predict_proba(X_test[:5])

    print("\n--- 预测结果示例 (前5条) ---")
    print(f"{'Sample ID':<10} | {'P(Class 0/负面)':<15} | {'P(Class 1/正面)':<15} | {'预测判定'}")
    print("-" * 60)

    for i, prob in enumerate(probs):
        p0, p1 = prob[0], prob[1]
        
        # 这里展示了如何根据概率判断
        label = "正面" if p1 > 0.5 else "负面"
        
        # 格式化输出
        print(f"{i:<10} | {p0:.4f}          | {p1:.4f}          | {label}")

    # ==========================================
    # 4. 查看模型的"系数" (可选)
    # ==========================================
    # 这一步可以让你看到模型到底学到了什么
    # clf.coef_ 就是那个 W 向量 (形状 1x768)
    # clf.intercept_ 就是那个 b 偏置
    print(f"\n模型权重统计: 均值={np.mean(clf.coef_):.6f}, 最大值={np.max(clf.coef_):.6f}")
    print("注：如果 C 值设置得很小，你会发现权重的绝对值都很小，这就是'平滑'的效果。")
    '''