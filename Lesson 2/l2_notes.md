# Lesson 2 — Maths intuition AI actually uses
Date: 25 Dec 2026

## The simple story
Yesterday you learned that embeddings describe meaning using numbers, and attention weights how much each token listens to other tokens. Today you learn the small maths behind both. A vector is a list of numbers that describes something. An embedding is a vector because it describes the meaning of a word or sentence using many numbers. Similar meanings get similar lists of numbers, so their vectors point in a similar direction.

Dot product is one way to check how strongly two vectors match. We multiply the matching numbers and add everything. If the answer is big and positive, the vectors match strongly. If the answer is near zero, they do not match much. If the answer is negative, they point in opposite directions. The small problem is that big numbers can make the dot product big even when the meaning is not more similar.

Cosine similarity fixes that problem. It checks only the direction of the vectors and ignores their length. The score is between minus one and one. A score near one means very similar meaning. A score near zero means not related. A score near minus one means opposite meaning. This is why semantic search uses cosine similarity to find “money back” when you search for “refund”.

Probability means chance. It is always between zero and one. Zero means impossible, one means fully sure, and 0.5 means fifty percent chance. An LLM gives probability to many possible next tokens, and all those probabilities add up to one because the model must choose one next token.

Softmax is the function that turns raw scores into probabilities. The model first gives raw scores called logits to possible next tokens. Logits can be any number, positive or negative, and they do not add up to one. Softmax converts them into clean probabilities between zero and one that add up to one. Bigger logits get bigger probability, but softmax still keeps some chance for smaller options. Temperature controls how sharp or soft this choice becomes. Low temperature makes the model choose the top token more often, so answers are more fixed and safe. High temperature gives more chance to other tokens, so answers become more random and creative.

## Interview lines
A vector is a list of numbers that describes something, and an embedding is a vector that describes meaning.
Dot product checks how strongly two vectors match, but it is affected by vector length.
Cosine similarity checks only direction, so it is better for comparing embedding meaning.
Probability is chance between zero and one, and next-token probabilities add up to one.
Softmax turns raw logits into probabilities, and temperature controls how random the final choice is.

## Teach-back questions
What is a vector, and why is an embedding called a vector?
What is dot product, and what does a big positive value mean?
Why is cosine similarity better than dot product alone for embeddings?
What is probability, and why do next-token probabilities add up to one?
What does softmax do, and what happens when temperature is low or high?
