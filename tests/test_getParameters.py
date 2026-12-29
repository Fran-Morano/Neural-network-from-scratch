import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from NeuralNetwork import *
import nnfs
nnfs.init()
from nnfs.datasets import spiral_data

X, y, X_test, y_test = create_data_mnist('fashion_mnist_images')

keys = np.array(range(X.shape[0]))
np.random.shuffle(keys)
X = X[keys]
y = y[keys]

X = (X.reshape(X.shape[0], -1).astype(np.float32) - 127.5) / 127.5
X_test = (X_test.reshape(X_test.shape[0], -1).astype(np.float32) - 127.5) / 127.5

# Instantiate the model
model = Model()
# Add layers
model.add(Dense_layer(X.shape[1], 128))
model.add(Activation_ReLU())
model.add(Dense_layer(128, 128))
model.add(Activation_ReLU())
model.add(Dense_layer(128, 10))
model.add(Activation_Softmax())

# Set loss, optimizer and accuracy objects
model.set(
    loss=Loss_CategoricalCrossentropy(),
    optimizer=Optimizer_Adam(decay=5e-5),
    accuracy=Accuracy_categorical()
)

# Finalize the model
model.finalize()
# Train the model
model.train(X, y, validation_data=(X_test, y_test), epochs=5, batch_size=128, print_every=100)

parameters = model.get_parameters()


model = Model()

model.add(Dense_layer(X.shape[1], 128))
model.add(Activation_ReLU())
model.add(Dense_layer(128, 128))
model.add(Activation_ReLU())
model.add(Dense_layer(128, 10))
model.add(Activation_Softmax())

model.set(
 loss=Loss_CategoricalCrossentropy(),
 accuracy=Accuracy_categorical()
)

model.finalize()
model.set_parameters(parameters)
model.evaluate(X_test, y_test)

