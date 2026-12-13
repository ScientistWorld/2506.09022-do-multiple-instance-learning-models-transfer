# Paper Method

The paper evaluates supervised transfer for computational-pathology multiple
instance learning (MIL). A whole-slide image is a bag of pre-extracted patch
embeddings. A trainable MIL aggregator maps the bag to a slide embedding and
slide-level logits.

The reference implementation (`method/abmil.py`, `method/train_transfer.py`)
is the paper's ABMIL path:

1. Dropout 0.1 on the input patch features, then a patch-level linear layer
   (64 -> 512) with ReLU and dropout 0.25.
2. Gated attention (attention dim 384, MIL-Lab default) gives one score per
   patch. The scores are softmax-normalised over the bag.
3. The slide embedding is the attention-weighted sum of patch embeddings. A
   linear head predicts the slide label (~0.43M parameters for 64-d input).
4. Supervised pretraining on the 24-class source task (the "pancancer"
   analogue).
5. Transfer: copy the pretrained patch layer and attention into a fresh
   target model with a new head, then fine-tune all weights on each target
   task.
6. Few-shot: the same transfer on tasks with 4 labelled slides per class.
7. Frozen transfer: the pretrained model's slide embedding, scored with
   k-NN (k = 20).

Training follows the paper (Section 3.2 / B.2):

- AdamW, learning rate 1e-4, weight decay 1e-5, cosine decay, batch size 1;
- cross-entropy with class-weighted random sampling;
- at most 20 epochs with early stopping on validation loss (patience 5,
  minimum 10 epochs);
- tasks without a validation set (few-shot) train for 10 epochs.

Comparison rows:

- `random_init`: the same architecture and recipe from random weights.
- `reset_attention`: transfer, then re-initialise the attention layers
  (paper Table 5).
- `knn_random_features`: embeddings of a randomly initialised model.

Every trained model is exported as a TorchScript module in the submission
format of `briefing/evaluation.md`.
