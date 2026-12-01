
import tensorflow as tf

# =====================================
# STEP 1: Define Model Dimensions
# =====================================

sequence_length = 5
embedding_dim = 8
num_heads = 2
key_dim = 4

# =====================================
# STEP 2: Create Sample Input
# =====================================

input_data = tf.random.normal(
    shape=(1, sequence_length, embedding_dim)
)

print("Input Shape:", input_data.shape)


# =====================================
# STEP 3: First Layer Normalization
# =====================================

layer_norm1 = tf.keras.layers.LayerNormalization()

normalized_input = layer_norm1(input_data)


# =====================================
# STEP 4: Multi-Head Self-Attention
# =====================================

attention = tf.keras.layers.MultiHeadAttention(
    num_heads=num_heads,
    key_dim=key_dim
)

attention_output, attention_scores = attention(
    query=normalized_input,
    key=normalized_input,
    value=normalized_input,
    use_causal_mask=True,
    return_attention_scores=True
)

print("Attention Output Shape:", attention_output.shape)
print("Attention Scores Shape:", attention_scores.shape)


# =====================================
# STEP 5: First Residual Connection
# =====================================

residual_output1 = input_data + attention_output

print("First Residual Shape:", residual_output1.shape)


# =====================================
# STEP 6: Second Layer Normalization
# =====================================

layer_norm2 = tf.keras.layers.LayerNormalization()

normalized_output = layer_norm2(residual_output1)


# =====================================
# STEP 7: Feed-Forward Network
# =====================================

ffn = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation="gelu"),
    tf.keras.layers.Dense(embedding_dim)
])

ffn_output = ffn(normalized_output)

print("FFN Output Shape:", ffn_output.shape)


# =====================================
# STEP 8: Second Residual Connection
# =====================================

transformer_output = residual_output1 + ffn_output


# =====================================
# STEP 9: Final Output
# =====================================

print("\nFinal Transformer Block Output Shape:")
print(transformer_output.shape)

print("\nFirst Token Representation:")
print(transformer_output[0, 0])

print("\nTransformer Block Completed!")
