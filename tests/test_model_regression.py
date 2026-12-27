import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from NeuralNetwork import *
import nnfs
nnfs.init()
from nnfs.datasets import sine_data

# Create dataset
X, y = sine_data()


# Instantiate the model
model = Model()
# Add layers
model.add(Dense_layer(1, 64))
model.add(Activation_ReLU())
model.add(Dense_layer(64, 64))
model.add(Activation_ReLU())
model.add(Dense_layer(64, 1))
model.add(Activation_linear())
# Set loss, optimizer and accuracy objects
model.set(
    loss=Loss_MeanSquaredError(),
    optimizer=Optimizer_Adam(learning_rate=0.005, decay=1e-3),
    accuracy=Accuracy_Regression()
)

# Finalize the model
model.finalize()
# Train the model
model.train(X, y, epochs=10000, print_every=100)