
import tensorflow as tf

# Vocabulary size and embedding dimensions
vocab_size = 50257
embedding_dim = 768

# Create an embedding layer
embedding_layer = tf.keras.layers.Embedding(
    input_dim=vocab_size,
    output_dim=embedding_dim
)

# GPT-2 token ID for "love"
love_token_id = 1842

# Convert token ID into a TensorFlow tensor
token_id = tf.constant([love_token_id])

# Get the embedding vector
love_embedding = embedding_layer(token_id)

print("Love Embedding:")
print(love_embedding)

print("Embedding Shape:", love_embedding.shape)


# Same token ID repeated four times
love_tokens = tf.constant([1842, 1842, 1842, 1842])

# Get embeddings
love_embeddings = embedding_layer(love_tokens)

print("Output Shape:", love_embeddings.shape)

# Check whether all four embeddings are identical
print(
    "Are embeddings identical?",
    tf.reduce_all(
        tf.equal(love_embeddings[0], love_embeddings[1])
    ).numpy()
)
