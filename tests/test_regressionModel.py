import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from NeuralNetwork import *
import nnfs
nnfs.init()
from nnfs.datasets import sine_data

# Create dataset
X, y = sine_data()

dense1 = Dense_layer(1, 64)

# Create ReLU activation (to be used with Dense layer):
activation1 = Activation_ReLU()

dense2 = Dense_layer(64, 64)

# Create ReLU activation (to be used with Dense layer):
activation2 = Activation_ReLU()


# Create third Dense layer with 64 input features (as we take output
# of previous layer here) and 1 output values (output values)
dense3 = Dense_layer(64, 1)

# Create sigmoid classifier's combined loss and activation
activation3 = Activation_linear()

#Loss function
loss_function  = Loss_MeanSquaredError()

# Create optimizer
optimizer = Optimizer_Adam()

accuracy_precision = np.std(y) / 250

for epoch in range(10001):
    dense1.forward(X)

    activation1.forward(dense1.output)

    dense2.forward(activation1.output)

    activation2.forward(dense2.output)

    dense3.forward(activation2.output)
    
    activation3.forward(dense3.output)

    data_loss = loss_function.calculate(activation3.output, y)
  
    regularization_loss = loss_function.regularization_loss(dense1) + loss_function.regularization_loss(dense2) + loss_function.regularization_loss(dense3)
   
    loss = data_loss + regularization_loss
   
    predictions = activation3.output
    accuracy = np.mean(np.absolute(predictions -y) < accuracy_precision)
    
    if not epoch % 100:
        print(f'epoch: {epoch}, ' +
        f'acc: {accuracy:.3f}, '+
        f'loss: {loss:.3f} (' +
        f'data_loss: {data_loss:.3f}, ' +
        f'reg_loss: {regularization_loss:.3f}), ' +
        f'lr: {optimizer.current_learning_rate}')
    # Backward pass
    loss_function.backward(activation3.output, y)
    activation3.backward(loss_function.dinputs)
    dense3.backward(activation3.dinputs)
    activation2.backward(dense3.dinputs)
    dense2.backward(activation2.dinputs)
    activation1.backward(dense2.dinputs)
    dense1.backward(activation1.dinputs)
    # Update weights and biases
    optimizer.pre_update_params()
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    optimizer.update_params(dense3)
    optimizer.post_update_params()
   

import matplotlib.pyplot as plt
X_test, y_test = sine_data()

dense1.forward(X_test)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
activation2.forward(dense2.output)
dense3.forward(activation2.output)
activation3.forward(dense3.output)

plt.plot(X_test, y_test)
plt.plot(X_test, activation3.output)
plt.show()