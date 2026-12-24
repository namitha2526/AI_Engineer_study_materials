"""Lesson 1 build exercise — tokens + cosine similarity.
Run:  pip install tiktoken   (once)
      python lesson-01-exercise.py
Then change the sentences/vectors and re-run. Type your observations yourself.
"""
import math

SENTENCES = [
    "I want my money back",
    "refund policy",
    "unbelievable tokenization",
    "मुझे अपना पैसा वापस चाहिए",          # Hindi, Devanagari
    "mujhe apna paisa wapas chahiye",      # same idea, Hinglish
    "def refund(amount): return amount * 0.9",
    "Order 1234567890 costs 4999 rupees",
]

def tokenize_demo():
    try:
        import tiktoken
    except ImportError:
        print("tiktoken not installed. Run: pip install tiktoken\n")
        return
    enc = tiktoken.get_encoding("cl100k_base")
    for s in SENTENCES:
        ids = enc.encode(s)
        pieces = [enc.decode([i]) for i in ids]
        print(f"{s!r}\n  tokens={len(ids)}  pieces={pieces}\n  ids={ids}\n")

# Hand-made toy embeddings: [money-ness, account-ness, document-ness]
VECTORS = {
    "refund":     [0.95, 0.10, 0.20],
    "money back": [0.90, 0.15, 0.10],
    "invoice":    [0.60, 0.20, 0.85],
    "password":   [0.05, 0.95, 0.10],
}

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

def similarity_demo():
    query = "refund"
    ranked = sorted(
        ((cosine(VECTORS[query], v), name) for name, v in VECTORS.items() if name != query),
        reverse=True,
    )
    print(f"Cosine similarity to {query!r}:")
    for score, name in ranked:
        print(f"  {name:12s} {score:.3f}")
    print("\nQuestion: why would TF-IDF miss the top match here?")

if __name__ == "__main__":
    tokenize_demo()
    similarity_demo()
