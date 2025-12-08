from utils.scorers import GlobalScorer

fp = './die/models/global_scorer'
model = GlobalScorer(fp, device='cuda')


span = 'how justin long is becoming increasingly popular'
scores = model.predict([span])


print(scores)
