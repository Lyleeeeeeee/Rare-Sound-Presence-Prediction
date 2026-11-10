# Phan-inspired CNN

This experimental method follows the CNN block topology described in
DCASE2017_Phan_174.pdf:

```text
conv1 -> conv2 -> pool2 -> conv3 -> conv4 -> pool4 -> fc1 -> fc2 -> output
```

The paper uses 64 x 64 x 3 static/delta/acceleration log-Gammatone images.
This repository adaptation uses the cached 40-bin log-mel features, forms
64-frame windows with static/delta/acceleration channels, and max-pools window
logits into a clip-level presence score trained with BCE. It is intentionally
registered as a new `phan_inspired_2017` method; the older
`phan_aednet_2017` implementation and its checkpoints are preserved unchanged.
