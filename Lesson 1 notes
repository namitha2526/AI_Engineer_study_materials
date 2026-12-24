# Lesson 1 — Tokens → IDs → Embeddings → Attention
24 Dec 2026, 9:00–11:00 AM. Build block 11:15 AM–12:45 PM. Teach-back 7:00 PM.

## The one pipeline to remember
Text → **tokens** (pieces) → **token IDs** (numbers) → **embeddings** (meaning vectors + position) → **attention layers** (context mixing) → prediction of next token.

## 1. Tokens
- A token is a piece of text from a fixed vocabulary (often subword pieces, e.g. "un" + "believ" + "able"). Common words are often one token; rare/long words, numbers, code, emoji and non-English text often split into more tokens.
- Each token maps to an integer ID. The model never sees letters — it sees IDs.
- Why pieces, not whole words? Small fixed vocabulary, reuse of prefixes/suffixes/roots, rare or new words can still be built from known pieces (no "unknown word" wall), and shorter sequences than character-level.
- Why not characters only? Sequences become very long, meaning is harder to learn, compute cost rises.
- Engineering consequences: cost and context limits are counted in tokens; Hindi/other scripts and code often cost more tokens per word; token boundaries can break numbers, spelling and counting tasks.
- Tokenizers: BPE (GPT-style), WordPiece, SentencePiece/Unigram. Same text, different tokenizer = different token count.

**Interview line:** "Tokens are subword pieces from a fixed vocabulary, each mapped to an ID. Subwords balance vocabulary size and sequence length, reuse common pieces, and let rare words be composed instead of becoming unknown."

## 2. Embeddings
- An embedding turns a token ID into a vector (list of numbers, e.g. 768 or 4096 dimensions) learned during training.
- Geometry = meaning: similar meanings end up close (small distance / high cosine similarity); directions can encode relationships.
- This is why retrieval works in her support agent: "refund" and "money back" are close even with zero shared words — exactly where TF-IDF fails.
- Token embedding alone has no context: "bank" starts the same in river/finance sentences. Position information is added so order matters.
- Sentence/document embeddings (for RAG) are a related but different use: one vector for a whole chunk, compared by cosine similarity in FAISS/pgvector.

**Interview line:** "Embeddings map tokens or text into vectors where distance reflects semantic similarity, so meaning becomes geometry we can search and compute with."

## 3. Attention
- For each token, attention computes how relevant every other token is (query/key matching), turns relevance into weights (softmax), and mixes the other tokens' value vectors by those weights.
- Result: each token's representation becomes context-aware. "it" in "the animal didn't cross the street because it was tired" pulls in "animal".
- Multi-head attention = several relevance patterns in parallel (grammar, reference, topic...). Stacked layers build richer context.
- Causal masking in decoder LLMs: a token can only attend to previous tokens, which is how next-token prediction is trained and generated.
- Cost: attention grows roughly with sequence length squared — one reason long context is slow and expensive (her optimization gap, coming later).

**Interview line:** "Attention lets each token weight and mix information from other tokens by relevance, turning static embeddings into context-aware representations."

## Build exercise (11:15 AM block)
1. Install/use `tiktoken` (cl100k_base). Tokenize and print pieces + IDs + count for: an English sentence, the same idea in Hindi (Devanagari and Hinglish), a code snippet, a long number, and "unbelievable tokenization".
2. Note which inputs cost surprisingly many tokens and why.
3. Tiny cosine-similarity exercise in pure Python: given hand-made 3-D vectors for refund / money-back / password / invoice, compute cosine similarity of "refund" to each and rank them. Connect back to FAISS retrieval in her support agent.
4. Report back: token counts table, one surprise, similarity ranking, and one line on why TF-IDF would miss the top match.

## Teach-back (7 PM) — pass criteria
Explain without notes, with one example each: why subword tokens, what embedding geometry gives us, what attention weights and mixes, and walk the full pipeline from a sentence to a next-token prediction.
