import numpy as np

def sigmoid(z):
    return 1/(1+ np.exp(-z))
def relu(z):
    return np.maximum(0,z)
def softmax(z):
    exp_z = np.exp(z-np.max(z,axis =0,keepdims =True))
    return exp_z/np.sum(exp_z,axis = 0,keepdims =True)
## weights
def initialize_parameters(layer_dims):
    np.random.seed(42)
    parameters ={}
    for l in range(1, len(layer_dims)):
       
        parameters[f"W{l}"] =np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2/layer_dims[l-1])
        parameters[f"b{l}"]= np.zeros((layer_dims[1],1))
    return parameters
def linear_forward(A_prev,W,b):
    Z = np.dot(W,A_prev)+b
    return Z
def forward_propagation(X,parameters,hidden_activation="relu"):
    cache = {}
    A= X
    L = len(parameters)//2
    for l in range (1,L):
        W = parameters[f"W{l}"]
        b = parameters[f"b{l}"]
        Z = linear_forward(A,W,b)
        if hidden_activation == "relu":
            A= relu(Z)
        else:
            A = sigmoid(Z)
        
        cache[f"Z{l}"] = Z
        cache[f"A{l}"]= A
    W = parameters[f"W{L}"]
    b = parameters[f"b{L}"]
    Z = linear_forward(A,W,b)
    AL = sigmoid(Z)
    cache[f"Z{L}"]= Z
    cache[f"A{L}"]= AL
    return AL,cache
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
