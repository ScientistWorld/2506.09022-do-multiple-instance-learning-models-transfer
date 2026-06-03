# Paper Method

The paper evaluates supervised transfer for computational pathology multiple
instance learning (MIL). A whole-slide image is first represented as a bag of
pre-extracted patch embeddings. A trainable MIL aggregator maps the bag to a
slide embedding and slide-level logits.

The reproduced method implements the ABMIL path used in the paper:

1. Apply a patch-level feed-forward embedding layer to every instance in a bag.
2. Compute gated attention scores over instances.
3. Softmax-normalize the attention scores across the bag.
4. Pool a slide embedding as the attention-weighted sum of instance embeddings.
5. Predict slide labels with a linear classifier.
6. Pretrain the MIL model on a supervised source task using cross-entropy.
7. Transfer the pretrained patch-embedding and attention-pooling weights to a
   target-task model with a new target classifier head.
8. Fine-tune all target model weights, and separately evaluate frozen slide
   embeddings with k-nearest neighbors.

Training follows the paper's practical setup at reduced scale: AdamW,
learning rate `1e-4`, cosine learning-rate decay, weight decay `1e-5`, dropout,
batch size 1, class-weighted sampling, validation early stopping, and fixed
train/validation/test splits.
