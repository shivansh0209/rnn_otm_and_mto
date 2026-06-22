This project implements and compares various Recurrent Neural Network (RNN) architectures across two foundational Natural Language Processing (NLP) tasks: Many-to-One Sentiment Analysis and One-to-Many Character-Level Text Generation.

## Part 1: Sentiment Analysis (Many-to-One)
**Dataset:** IMDB Movie Reviews (Binary Classification)  
**Sequence Length:** Extracted and constrained to exactly 500 tokens to observe sequence dependencies and optimization behaviors.

### Architectures Implemented & Evaluated:
1. **Simple RNN Baseline** * **Observation:** Suffers severely from the **Vanishing Gradient Problem** over the 500-timestep sequence length. Accuracy plateaus around **50%** (equivalent to random coin-flip guessing), showing that vanilla memory cells fail to preserve early context over long sequences.
2. **Stacked RNN (Depth vs. Performance)** * **Observation:** Multi-layer architecture using a funnel structure (64 units $\rightarrow$ 32 units with `return_sequences=True` on intermediate layers). Stacking baseline Simple RNN layers failed to break the 50% barrier, demonstrating that structural depth alone cannot mitigate the gradient degradation inherent to standard recurrent cells.
3. **Bidirectional RNN** * **Observation:** Processes the text forward (left-to-right) and backward (right-to-left) simultaneously. Concatenating both hidden states preserves fresh context from both ends of the review, successfully neutralizing the long-distance vanishing gradient effect. Accuracy dramatically improves to **60% - 70%**.

---

## Part 2: Character-Level Text Generation (One-to-Many)
**Dataset:** Plain-text raw corpus (The Complete Works of William Shakespeare)  
**Task:** Given a sliding window seed of 40 characters, predict the 41st character ($X \rightarrow y$).

### Key Features:
* **Manual Pipeline Vectorization:** Text is mapped down to individual unique characters (vocabulary size $\approx$ 65-80), tokenized, and converted into one-hot encoded binary matrices.
* **Temperature-Scaled Sampling:** Avoids the repetitive, infinite loops caused by standard greedy decoding (`np.argmax`) by transforming raw model logits with a customizable temperature factor ($T=0.6$) to sample variations realistically.
* **Future Upgrade Pathways:** Replaced baseline `SimpleRNN` layers with gated **LSTM / GRU** architectures to enhance long-term spelling consistency, syntax generation, and overall text composition fluency over extended training epochs.