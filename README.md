# Clarification Agent for Customer Support (Q-Learning)

A study of when a customer-support agent should ask a clarifying question versus answer immediately, framed as a reinforcement learning problem. This extends my earlier published work on reinforcement learning for customer service dialogue management, applying the same question to a measurable, reproducible toy setting.

## Problem

A customer's first message is often vague ("cancel", "my order"). Answering immediately risks a wrong answer; asking a clarifying question costs the customer's patience. The agent must choose, at each turn: **ask**, **answer**, or **hand over to a human**.

## Data

Intent labels and customer utterances come from the [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (26,872 utterances, 27 intents, CDLA-Sharing-1.0 license). This is a synthetic/templated dataset, not real customer logs, and is described as such throughout.

An intent classifier (TF-IDF + logistic regression) is trained on the full utterances, reaching 99.4% accuracy — expected, given the templated nature of the data, and not a claim about real-world performance.

To create a realistic test of uncertainty, each test message is cut down to 2 words to simulate a vague first message. On these vague messages:

| Confidence band | Messages | Accuracy |
|---|---|---|
| 0.00–0.30 | 2,320 | 0.24 |
| 0.30–0.60 | 1,204 | 0.64 |
| 0.60–0.85 | 1,047 | 0.80 |
| 0.85–1.00 | 804 | 0.97 |

This confirms the classifier's confidence is a genuine, usable signal of correctness — the foundation the agent's state is built on.

## Method

- **State:** (confidence band of the classifier's top prediction, number of questions asked so far)
- **Actions:** ask a clarifying question (reveals more of the message), answer with the top predicted intent, or hand over to a human
- **Reward:** +10 correct answer, −10 wrong answer, −3 handover, and a configurable cost per question (tested at −0.5, −1.0, −2.0, −4.0)
- **Agent:** tabular Q-learning, 20,000 episodes, ε-greedy exploration decaying from 1.0 to 0.05
- **Baselines:** "always answer immediately" and the best of several fixed confidence thresholds, selected on the training split

## Results (5 seeds, held-out customers)

| Ask cost | Always answer | Best fixed threshold | Q-learning |
|---|---|---|---|
| −0.5 | −5.81 ± 0.00 | 7.54 ± 0.00 | 7.56 ± 0.00 |
| −1.0 | −5.81 ± 0.00 | 6.65 ± 0.00 | 6.50 ± 0.30 |
| −2.0 | −5.81 ± 0.00 | 5.06 ± 0.00 | 4.81 ± 0.25 |
| −4.0 | −5.81 ± 0.00 | 1.99 ± 0.00 | 0.40 ± 1.75 |

![Reward vs question cost](agent_comparison.png)

**Honest finding:** both policies that ask questions dramatically outperform always answering. However, **Q-learning never clearly beats the hand-tuned fixed threshold**, and it becomes less reliable (high variance across seeds) as the cost of asking a question rises. This is the headline result — not a claim that reinforcement learning "wins."

## Qualitative examples

Two single-turn examples from the live demo, both with the classifier very confident:

| Message | Predicted intent | Confidence | Always answer | Fixed threshold | Q-learning |
|---|---|---|---|---|---|
| "cancel" | cancel_order | 0.90 | Answer directly | Answer directly | Ask a clarifying question |
| "cancel order 1234 and refund me" | cancel_order | 0.98 | Answer directly | Answer directly | Ask a clarifying question |

In both cases the fixed threshold correctly answers immediately, while the Q-learning agent still asks — even at 98% confidence. This matches the quantitative result above: the agent's action mix shows it asking in roughly 91% of turns versus 81% for the tuned threshold. With a question costing only 1 point against a 10-point penalty for a wrong answer, the learned policy appears to have settled into an "ask by default" habit rather than learning to fully trust high-confidence predictions. This is a concrete illustration of why the threshold rule is, if anything, the more practical policy in this setting.

## Limitations

- The dataset is synthetic; vague messages are artificially created by truncating real utterances to two words, not drawn from real ambiguous customer input.
- The state space (4 confidence bands × 3 question counts) is small and tabular; this is a controlled pilot, not a production system.
- Q-learning shows high variance at high question costs — likely under-trained for that reward regime (more episodes, better exploration schedules, or a richer state are natural next steps).
- A single fixed threshold search over 5 candidate values is a strong, simple baseline in this setting; it is not guaranteed to generalize to other environments.
- Results are from one dataset and one simulated vagueness procedure, and should not be read as a general claim about RL versus rule-based policies for clarification.

## Demo

A Gradio app (`app.py`) lets you type a customer message and see each policy's decision (ask / answer / handover) side by side, along with the classifier's confidence.

```bash
pip install -r requirements.txt
python app.py
```

## Future work

1. Richer state (e.g. margin between top two intents), trained with more episodes at high question costs.
2. Real ambiguous customer data rather than truncated synthetic messages.
3. Extend to a multi-agent setting, connecting to my published work on hierarchical multi-agent reinforcement learning for dialogue management.

## Files

- `clarification_agent.ipynb`: full notebook (classifier, environment, training, evaluation, sweep)
- `app.py`: Gradio demo
- `agent_comparison.png`: reward vs. question-cost plot
- `requirements.txt`: dependencies
