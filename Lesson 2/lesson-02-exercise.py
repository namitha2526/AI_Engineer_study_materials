import math

# Lesson 2 exercise: vectors, dot product, cosine, probability, softmax
# Run: python3 lesson-02-exercise.py

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def length(a):
    return math.sqrt(sum(x * x for x in a))

def cosine(a, b):
    return dot(a, b) / (length(a) * length(b))

def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    biggest = max(scaled)
    exps = [math.exp(s - biggest) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]

print("1) Dot product")
a = [1, 2]
b = [3, 4]
print("a =", a, "b =", b, "dot =", dot(a, b))
print("Meaning: big positive means strong match.\n")

print("2) Cosine similarity with toy meaning vectors")
refund = [0.95, 0.90, 0.10]
money_back = [0.92, 0.88, 0.12]
invoice = [0.70, 0.55, 0.30]
password = [0.05, 0.10, 0.95]
for name, vec in [("money back", money_back), ("invoice", invoice), ("password", password)]:
    print(f"refund vs {name}: dot={dot(refund, vec):.3f}, cosine={cosine(refund, vec):.3f}")
print("Meaning: cosine near 1 means very similar meaning.\n")

print("3) Why cosine ignores length")
small = [1, 1]
big = [10, 10]
other = [1, 0]
print("small vs other: dot =", dot(small, other), "cosine =", round(cosine(small, other), 3))
print("big vs other: dot =", dot(big, other), "cosine =", round(cosine(big, other), 3))
print("Meaning: dot changed because numbers became big. Cosine stayed same because direction stayed same.\n")

print("4) Softmax: raw scores to probabilities")
words = ["mat", "floor", "roof", "banana"]
logits = [3.0, 2.0, 1.0, -1.0]
for temp in [0.5, 1.0, 2.0]:
    probs = softmax(logits, temperature=temp)
    print(f"temperature {temp}:", {w: round(p, 3) for w, p in zip(words, probs)}, "sum =", round(sum(probs), 3))
print("Meaning: low temperature makes top word stronger. High temperature makes choice softer and more random.\n")

print("Your turn:")
print("Change the logits, predict which word gets highest probability, then run again.")
print("Change money_back numbers and see when cosine goes down.")
