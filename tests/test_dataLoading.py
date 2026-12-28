import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(linewidth=200)

labels = os.listdir('fashion_mnist_images/train')
print(labels)
files = os.listdir('fashion_mnist_images/train/0')
print(files[:10])
print(len(files))

image_data = cv2.imread('fashion_mnist_images/train/7/0002.png', cv2.IMREAD_UNCHANGED)
print(image_data)

plt.imshow(image_data)
plt.show()

image_data2 = cv2.imread('fashion_mnist_images/train/4/0011.png', cv2.IMREAD_UNCHANGED)
plt.imshow(image_data2, cmap='gray')
plt.show()

labels = os.listdir('fashion_mnist_images/train')
# Create lists for samples and labels
X = []
y = []
# For each label folder
for label in labels:
    # And for each image in given folder
    for file in os.listdir(os.path.join('fashion_mnist_images', 'train', label)):
    # Read the image
        image = cv2.imread(os.path.join('fashion_mnist_images/train', label, file), cv2.IMREAD_UNCHANGED)
        # And append it and a label to the lists
        X.append(image)
        y.append(label)