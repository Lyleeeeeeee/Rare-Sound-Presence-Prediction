# Phan-DNN presence-only baseline

Prespecified on 2026-11-10 before the new TEST evaluation. All nine fits will be included.

- Source: Phan et al., DCASE 2017 technical report, Table 1 DNN; hidden widths 512/256/512. The paper's binary background-rejection branch uses dropout 0.5.
- Adaptation: shared 40-bin log-mel, 40-ms Hamming / 20-ms hop / FFT 2048, five-frame context with replicated edge frames, hidden ReLU/dropout 0.5, scalar frame logits, maximum over all frames. Total 366,337 trainable parameters. The original paper uses log-Gammatone features and timing-supervised/two-stage objectives; this experiment does not reproduce those components.
- Task: three independent recording-presence classifiers, using complete official 30-second mixtures. No extra audio, source remixing, frame labels, onset/offset loss or external pretrained model.
- TRAIN/VAL/TEST: official devtrain/devtest/evaltest, identical recording IDs to the existing benchmark. TRAIN counts 500/500/491; VAL 500/500/496; TEST 500 per class, balanced.
- Seeds 0/1/2, 360 optimizer updates, effective batch 32, AdamW learning rate 0.001, weight decay 0.0001, unweighted clip BCE. Same batch schedule function as the existing baselines. Microbatch and device are chosen solely for hardware efficiency before the fits.
- VAL AP checked every 24 updates. Select highest AP, earliest tie. Accuracy and low-FPR thresholds are chosen only on VAL. The latter target at most 1%/5% VAL FPR; TEST FPR must be reported separately.
- Finish all TRAIN/VAL fits and freeze source/config/cache/checkpoint hashes before preparing/scoring TEST. Do not change the protocol based on TEST results. TEST has been examined in earlier project work, so this is an exploratory course-project comparison rather than a newly untouched benchmark.
- Existing feature arrays may be reused after exact learning-manifest/order checks. Their copy time is not an extraction benchmark. Training time includes validation; cached-feature inference time excludes audio decoding/frontend. Profile weights are discarded.
- No old Phan-AED-Net scores are reused or replaced. No Overleaf changes are included.

Reference: https://dcase.community/documents/challenge2017/technical_reports/DCASE2017_Phan_174.pdf
