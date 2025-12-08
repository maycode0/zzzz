import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.scorers import GlobalScorer
import numpy as np
from tqdm import tqdm
from common_utils.processing_utils import load_processed_dataset


# --- 2. 教师模型 (Teacher) ---
class TeacherScorer:
    def __init__(self, model_path="cardiffnlp/twitter-roberta-base-sentiment-latest", device='cuda'):
        # 使用一个高质量的情感分析模型作为 Teacher
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(device)
        self.model.eval()
        self.device = device

    def score_spans(self, spans, batch_size=64):
        """
        给短语打分。
        Target: 我们希望知道这个短语的"极性强度"。
        这里我们可以定义 Score = P(Positive) - P(Negative) 归一化到 0-1
        或者简单点，Score = P(Positive) (如果是针对正向生成)
        或者 Score = max(P(Pos), P(Neg)) (如果只关心是否带有强烈情感)
        
        为了对抗攻击（易损性），通常带有强烈情感的词更易损。
        我们假设 Score = Probability of Dominant Class (0.5 - 1.0)
        或者 Score = |P(Pos) - P(Neg)| (0 - 1)
        """
        scores = []
        for i in tqdm(range(0, len(spans), batch_size), desc="Teacher Scoring"):
            batch = spans[i:i+batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
            
            with torch.no_grad():
                output = self.model(**inputs)
                probs = torch.softmax(output.logits, dim=1) 
                # Labels: 0 -> Negative, 1 -> Neutral, 2 -> Positive
                
                # 策略：易损性分数 = 情感极性的强度
                # Score = P(Pos) + P(Neg) (即 1 - P(Neutral))
                # 越不是中性，分数越高
                polarity_strength = 1.0 - probs[:, 1] 
                scores.extend(polarity_strength.cpu().numpy().tolist())
                
        return scores

# --- 3. 主流程 ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="die/datasets/imdb_1k_span.json", required=True, help="Path to raw text file")
    parser.add_argument("--save_path", type=str, default="models/global_scorer", help="Path to save trained scorer")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Step 1: Load Data & Extract Spans
    print("Loading data...")
    fp = args.input_file
    processed_data = load_processed_dataset(fp)
    print(f"Loaded {len(processed_data)} sentences.")
    print("Extracting spans...")
    # 由于 SpanSelector 设计是针对单句的，我们需要批量处理
    # 为了演示，我们重写一个简单的提取循环
    all_span_texts = set()
    for sent_spans in tqdm(processed_data, desc="Extracting"): # 限制数量用于演示
        for span in sent_spans['spans']:
            all_span_texts.add(span['text'])
    
    span_list = list(all_span_texts)
    print(f"Unique spans extracted: {len(span_list)}")
    
    # Step 2: Teacher Scoring
    teacher = TeacherScorer(model_path="models/twitter-roberta-base-sentiment", device=device)
    scores = teacher.score_spans(spans=span_list, batch_size=64)
    
    # Step 3: Train Student (Global Scorer)
    print("Training Global Scorer...")
    student = GlobalScorer(device=device) # Load base model
    
    # Prepare DataLoader
    # Tokenize once for dataset (or do it in collate_fn)
    # 这里简单起见，我们在 Dataset 里只存 text，在 loop 里 tokenize
    # 为了效率，应该预处理。但 DistilRoBERTa 很快。
    
    optimizer = torch.optim.AdamW(student.model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    
    student.model.train()
    
    for epoch in range(args.epochs):
        total_loss = 0
        # Shuffle
        indices = np.random.permutation(len(span_list))
        
        for i in tqdm(range(0, len(indices), args.batch_size), desc=f"Epoch {epoch+1}"):
            batch_idx = indices[i:i+args.batch_size]
            batch_spans = [span_list[j] for j in batch_idx]
            batch_scores = torch.tensor([scores[j] for j in batch_idx], dtype=torch.float).to(device)
            
            inputs = student.tokenizer(batch_spans, padding=True, truncation=True, return_tensors="pt").to(device)
            
            optimizer.zero_grad()
            outputs = student.model(**inputs)
            # 假设输出是 logits，且只有一维
            preds = torch.sigmoid(outputs.logits).squeeze(-1)
            
            loss = loss_fn(preds, batch_scores)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} Loss: {total_loss / (len(span_list)/args.batch_size)}")

    # Step 4: Save
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    student.save(args.save_path)

if __name__ == "__main__":
    main()