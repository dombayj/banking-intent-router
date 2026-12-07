---
license: apache-2.0
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert-base-uncased
datasets:
  - PolyAI/banking77
metrics:
  - accuracy
  - f1
---

# DistilBERT fine-tuned on BANKING77 (banking intent router)

Classifies a bank customer message into one of the 77 BANKING77 intents. This is the
model served by the [Banking Support Intent Router](https://github.com/dombayj/banking-intent-router),
which also routes low-confidence messages to a human.

## Results (BANKING77 test set, all 3,080 messages)

| Model | Accuracy | Macro F1 |
|---|---|---|
| This model (seed 44) | 0.917 | 0.917 |
| Same setup, 3 seeds | 0.921 ± 0.005 | 0.921 ± 0.005 |
| TF-IDF + logistic regression baseline | 0.906 | 0.906 |

Confidence routing: messages with confidence below **0.863** go to a human. The threshold
was chosen on the validation split for 97% precision; on test, 88.7% of messages are
handled automatically and 96.9% of those are correct.

Latency: about 20 ms per message on a laptop CPU (Apple M2, batch 1).

## Training

- Base model: `distilbert-base-uncased`
- Data: BANKING77 train split minus a stratified 10% validation split (fixed seed);
  the test split was used only for the final numbers.
- Learning rate 2e-4, batch size 32, 5 epochs, best epoch (4) chosen by validation macro F1;
  no class weights; seed 44.

Full details, the comparison with a prompted LLM, and everything that didn't help are in
the GitHub repository.

## Use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="dombayj/banking77-distilbert-router")
clf("I still haven't received my new card")
# [{'label': 'card_arrival', 'score': 0.99...}]
```

## Limitations

- English only, banking customer-service messages only. Anything else gets a forced
  choice among the 77 banking intents (usually with low confidence, so it is routed to a
  human).
- Trained on BANKING77, which has some overlapping intents (e.g. card arrival vs card
  delivery estimate); most remaining errors are between such pairs.
