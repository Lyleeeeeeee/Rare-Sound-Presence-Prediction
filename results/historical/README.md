# Historical aggregates

The custom Temporal CNN + attention implementation is preserved in `src/rare_sound/models/temporal_cnn_attention.py`. Its earlier 91.42% macro accuracy was labeled Phan AED-Net in the previous project summary. The architecture has two 2-D convolutions, two temporal 1-D convolutions and attention pooling (915,906 parameters). It is a custom method.

The JSON preserves those reported aggregates and their source. Raw per-recording outputs and original fit logs are unavailable, so these numbers are outside the verified main comparison. Preserving matching code does not by itself verify which checkpoint produced the scores. Use the dedicated configuration for any future rerun.
