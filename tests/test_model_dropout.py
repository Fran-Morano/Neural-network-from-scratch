import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from NeuralNetwork import *
import nnfs
nnfs.init()
from nnfs.datasets import spiral_data

# Create dataset
X, y = spiral_data(samples=1000, classes=3)
X_test, y_test = spiral_data(samples=100, classes=3)

# Instantiate the model
model = Model()
# Add layers
model.add(Dense_layer(2, 512, weight_regularizer_l2=5e-4, bias_regularizer_l2=5e-4))
model.add(Activation_ReLU())
model.add(layer_dropout(0.1))
model.add(Dense_layer(512, 3))
model.add(Activation_Softmax())

# Set loss, optimizer and accuracy objects
model.set(
    loss=Loss_CategoricalCrossentropy(),
    optimizer=Optimizer_Adam(learning_rate=0.05, decay=5e-5),
    accuracy=Accuracy_categorical()
)

# Finalize the model
model.finalize()
# Train the model
model.train(X, y, epochs=10000, print_every=100, validation_data=(X_test, y_test))