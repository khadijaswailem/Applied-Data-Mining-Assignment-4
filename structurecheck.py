#just checking the structure of the corpus.pkl file

import pickle

with open("corpus.pkl", "rb") as f:
    corpus = pickle.load(f)

print(f"Number of passages: {len(corpus)}")
print(f"\nFirst entry:")
print(corpus[0])
print(f"\nLast entry:")
print(corpus[-1])