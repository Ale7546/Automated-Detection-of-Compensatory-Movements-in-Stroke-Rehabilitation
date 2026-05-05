"""
model.py  —  Upgraded Bi-LSTM + Attention model
================================================
Changes from v1 that boost accuracy:
  • BatchNormalization after each BiLSTM  (stabilises training)
  • Attention mechanism  (model learns WHICH frames matter most)
  • Larger hidden units: 128 / 64  (more capacity)
  • Extra Dense layer with residual-style dropout
  • Label smoothing in loss  (reduces overconfident wrong predictions)
  • Per-exercise model option  (train one model per exercise)

Input  : (100, 8)
Output : (2,)  softmax  →  [P(Correct), P(Incorrect)]
"""

try:
    import keras
    from keras import layers, Model
    from keras.regularizers import l2
    from keras.optimizers import Adam
    from keras.metrics import AUC, Precision, Recall
    from keras.losses import CategoricalCrossentropy
    HAS_KERAS3 = True
except ImportError:
    HAS_KERAS3 = False
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.regularizers import l2
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.metrics import AUC, Precision, Recall
    from tensorflow.keras.losses import CategoricalCrossentropy


# ── Attention layer (works in both Keras 2 and 3) ────────────────────────────
import tensorflow as tf2  # always available

class TemporalAttention(layers.Layer):
    """
    Soft self-attention over the time axis.
    Learns a scalar weight per frame → weighted sum of LSTM outputs.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attn_w", shape=(input_shape[-1], 1),
            initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(
            name="attn_b", shape=(1,),
            initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, x, mask=None):
        # x: (batch, T, features)
        score = tf2.nn.tanh(tf2.matmul(x, self.W) + self.b)   # (batch, T, 1)
        score = tf2.squeeze(score, -1)                          # (batch, T)
        if mask is not None:
            score += (1.0 - tf2.cast(mask, tf2.float32)) * -1e9
        weights = tf2.nn.softmax(score, axis=1)                 # (batch, T)
        weights = tf2.expand_dims(weights, -1)                  # (batch, T, 1)
        context = tf2.reduce_sum(x * weights, axis=1)           # (batch, features)
        return context

    def get_config(self):
        return super().get_config()


def build_bilstm_model(
    seq_length   = 100,
    num_features = 8,
    lstm1_units  = 128,    # increased from 64
    lstm2_units  = 64,     # increased from 32
    dense1_units = 64,     # increased from 16
    dense2_units = 32,     # new layer
    dropout_rate = 0.4,
    num_classes  = 2,
    l2_reg       = 1e-4,
) -> Model:

    inputs = layers.Input(shape=(seq_length, num_features), name="input")
    x      = layers.Masking(mask_value=0.0, name="masking")(inputs)

    # ── BiLSTM Block 1 ────────────────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(lstm1_units, return_sequences=True,
                    kernel_regularizer=l2(l2_reg),
                    recurrent_regularizer=l2(l2_reg),
                    name="lstm_1"),
        merge_mode="concat", name="bilstm_1")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(dropout_rate, name="drop_1")(x)

    # ── BiLSTM Block 2 ────────────────────────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(lstm2_units, return_sequences=True,   # keep sequences for attention
                    kernel_regularizer=l2(l2_reg),
                    recurrent_regularizer=l2(l2_reg),
                    name="lstm_2"),
        merge_mode="concat", name="bilstm_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(dropout_rate, name="drop_2")(x)

    # ── Temporal Attention ────────────────────────────────────────────────────
    x = TemporalAttention(name="attention")(x)             # (batch, 128)

    # ── Dense Head ────────────────────────────────────────────────────────────
    x = layers.Dense(dense1_units, activation="relu",
                     kernel_regularizer=l2(l2_reg), name="dense_64")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="drop_3")(x)
    x = layers.Dense(dense2_units, activation="relu",
                     kernel_regularizer=l2(l2_reg), name="dense_32")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return Model(inputs=inputs, outputs=outputs, name="BiLSTM_Attention_Detector")


def compile_model(model: Model, learning_rate: float = 5e-4,
                  label_smoothing: float = 0.1) -> Model:
    """
    label_smoothing=0.1 prevents the model from being overconfident,
    which is the main reason for 95%+ incorrect predictions on live data.
    """
    model.compile(
        optimizer=Adam(learning_rate, clipnorm=1.0),   # gradient clipping
        loss=CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            "accuracy",
            AUC(name="auc"),
            Precision(name="precision"),
            Recall(name="recall"),
        ],
    )
    return model


if __name__ == "__main__":
    m = compile_model(build_bilstm_model())
    m.summary()
    import numpy as np
    out = m.predict(np.random.rand(4, 100, 8).astype("float32"), verbose=0)
    print("Output shape:", out.shape, "| Row sums:", out.sum(1).round(4))
