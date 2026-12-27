import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from NeuralNetwork import *
import nnfs
nnfs.init()
from nnfs.datasets import spiral_data

# Create dataset
X, y = spiral_data(samples=100, classes=2)
X_test, y_test = spiral_data(samples=100, classes=2)

y = y.reshape(-1, 1)
y_test = y_test.reshape(-1, 1)


# Instantiate the model
model = Model()
# Add layers
model.add(Dense_layer(2, 64, weight_regularizer_l2=5e-4, bias_regularizer_l2=5e-4))
model.add(Activation_ReLU())
model.add(Dense_layer(64, 1))
model.add(Activation_Sigmoid())

# Set loss, optimizer and accuracy objects
model.set(
    loss=Loss_BinaryCrossentropy(),
    optimizer=Optimizer_Adam(decay=5e-7),
    accuracy=Accuracy_categorical(binary=True)
)

# Finalize the model
model.finalize()
# Train the model
model.train(X, y, epochs=10000, print_every=100, validation_data=(X_test, y_test))