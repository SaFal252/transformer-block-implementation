
import tensorflow as tf

# Maximum sequence length
max_length = 10

# Embedding dimension
embedding_dim = 768

# Create positional embedding layer
position_embedding = tf.keras.layers.Embedding(
    input_dim=max_length,
    output_dim=embedding_dim
)

# Positions of 5 tokens
positions = tf.range(start=0, limit=5, delta=1)

# Get positional embeddings
position_vectors = position_embedding(positions)

print("Positions:", positions.numpy())
print("Positional Embedding Shape:", position_vectors.shape)
print("First Position Embedding:")
print(position_vectors[0])

print("Second Position Embedding:")
print(position_vectors[1])
result = tf.reduce_all(
    tf.equal(position_vectors[0], position_vectors[1])
)

print("Are both position embeddings identical?", result.numpy())

# Create token embedding layer
token_embedding = tf.keras.layers.Embedding(
    input_dim=50257,
    output_dim=768
)

# Example: 5 token IDs
token_ids = tf.constant([40, 1842, 10850, 18252, 9552])

# Generate token embeddings
token_vectors = token_embedding(token_ids)

# Generate positional embeddings
position_vectors = position_embedding(tf.range(5))

# Combine both embeddings
final_embeddings = token_vectors + position_vectors

print("Token Embedding Shape:", token_vectors.shape)
print("Position Embedding Shape:", position_vectors.shape)
print("Final Embedding Shape:", final_embeddings.shape)