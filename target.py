import numpy as np

# ─────────────────────────────────────────
#  ACTIVATION FUNCTIONS
# ─────────────────────────────────────────

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    # Subtract max for numerical stability
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)


# ─────────────────────────────────────────
#  WEIGHT INITIALIZATION
# ─────────────────────────────────────────

def initialize_parameters(layer_dims):
    """
    layer_dims: list of layer sizes e.g. [4, 5, 3, 1]
                means: 4 inputs → hidden(5) → hidden(3) → 1 output
    """
    np.random.seed(42)
    parameters = {}

    for l in range(1, len(layer_dims)):
        # He initialization (works well with ReLU)
        parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2 / layer_dims[l-1])
        parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))

    return parameters


# ─────────────────────────────────────────
#  FORWARD PROPAGATION
# ─────────────────────────────────────────

def linear_forward(A_prev, W, b):
    """
    Computes the linear part: Z = W · A_prev + b
    """
    Z = np.dot(W, A_prev) + b
    return Z

def forward_propagation(X, parameters, hidden_activation="relu"):
    """
    Full forward pass through the network.

    X          : input data, shape (n_features, n_samples)
    parameters : dict of weights and biases
    hidden_activation: 'relu' or 'sigmoid' for hidden layers
                        (last layer always uses sigmoid for binary or softmax for multi-class)

    Returns:
        AL    : final output (predictions)
        cache : stores all Z and A values (needed later for backprop)
    """
    cache = {}
    A = X
    L = len(parameters) // 2   # number of layers

    # Hidden layers
    for l in range(1, L):
        W = parameters[f"W{l}"]
        b = parameters[f"b{l}"]

        Z = linear_forward(A, W, b)

        if hidden_activation == "relu":
            A = relu(Z)
        else:
            A = sigmoid(Z)

        cache[f"Z{l}"] = Z
        cache[f"A{l}"] = A

    # Output layer (sigmoid for binary classification)
    W = parameters[f"W{L}"]
    b = parameters[f"b{L}"]
    Z = linear_forward(A, W, b)
    AL = sigmoid(Z)             # Change to softmax() for multi-class

    cache[f"Z{L}"] = Z
    cache[f"A{L}"] = AL

    return AL, cache


# ─────────────────────────────────────────
#  DEMO: Run a forward pass
# ─────────────────────────────────────────

if __name__ == "__main__":
    # Network architecture: 3 inputs → 4 hidden → 4 hidden → 1 output
    layer_dims = [3, 4, 4, 1]

    # Fake input: 3 features, 5 training examples
    # Shape must be (n_features, n_samples)
    X = np.array([
        [0.5, 0.1, 0.9, 0.3, 0.7],   # feature 1
        [0.2, 0.8, 0.4, 0.6, 0.1],   # feature 2
        [0.9, 0.3, 0.7, 0.2, 0.5],   # feature 3
    ])

    # Initialize weights
    parameters = initialize_parameters(layer_dims)

    # Run forward propagation
    AL, cache = forward_propagation(X, parameters, hidden_activation="relu")

    # ── Results ──
    print("=" * 45)
    print("        NEURAL NETWORK FORWARD PASS")
    print("=" * 45)
    print(f"\nArchitecture : {layer_dims}")
    print(f"Input  shape : {X.shape}  (features × samples)")
    print(f"Output shape : {AL.shape}")

    print("\n── Weights & Biases ──")
    L = len(layer_dims) - 1
    for l in range(1, L + 1):
        print(f"  Layer {l}: W{l} {parameters[f'W{l}'].shape}, b{l} {parameters[f'b{l}'].shape}")

    print("\n── Layer Activations ──")
    for l in range(1, L + 1):
        label = "output" if l == L else "hidden"
        print(f"  A{l} ({label}): {cache[f'A{l}'].shape}")
        print(f"    {cache[f'A{l}']}")

    print("\n── Final Predictions (AL) ──")
    for i, pred in enumerate(AL[0]):
        print(f"  Sample {i+1}: {pred:.4f}")

    print("\n✓ Forward propagation complete!\n")