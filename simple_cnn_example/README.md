# Simple CNN Example

## Overview

***

This directory contains a small convolutional neural network (CNN), a synthetic
data generator, and notebooks that train and inspect the model. The explicit
system multiplies two input fields element by element. The CNN asks the same
computational-reduction question as the main lab in its simplest form: can a
short learned mapping reproduce the output of a known rule on a bounded input
distribution?

## Components

***


#### **cnn_model.py**

A customizable CNN for processing and combining two image inputs, ideal for regression on data that can be interpreted through a geospatial lens (e.g., raster data of geophysical variables).

##### Key Features

* Dual input paths with shared convolutional layers.
* Configurable parameters: image_size, hidden_size, kernel_size.
* Fully connected layers for feature aggregation and prediction.
* The fully connected input size is derived from the configured image and
  kernel sizes rather than hard-coded for one shape.


#### **config.py**

Defines key parameters for the CNN and training process.


#### **data_generation.py**

This script generates synthetic datasets for training and evaluation, used for tasks such as image prediction or comparison.

##### Key Features

* Data Generation:
	* X1: Generated as variations of the sine function, modified by random multipliers, additions, and rotations.
	* X2: Generated similarly, but using the cosine function with different random transformations.
	* y: The target data is the element-wise product of X1 and X2.
* Data Splitting:
	* The synthetic data is split into training and evaluation datasets based on num_images_train, with corresponding DataLoader objects for each set.


#### **evaluate_model.py**

This code evaluates the trained PyTorch model on a dataset and visualizes the results.

##### Key Features

* The evaluate_model function evaluates a model's performance on a given dataset using Mean Squared Error (MSE) loss.
* Automatically detects whether a GPU (CUDA) is available and moves the model and data to the appropriate device (CPU or GPU).
* Uses nn.MSELoss() to compute the loss between the model's predictions and the true labels.
* Visualizes the first batch's inputs, outputs, and labels.
* Calculates and prints the average evaluation loss after processing the entire dataset.


#### **train_model.py**

The train_model function trains the neural network model using the synthetic dataset.


#### **simple_cnn.ipynb**

This is an interactive notebook that demonstrates training and evaluation of the SimpleCNN model using synthetic data. It imports and runs scripts for data generation, model definition, training, and evaluation. The notebook logs loss values and final evaluation metrics, showing how performance improves over multiple epochs.

To run, install dependencies (pip install torch numpy matplotlib) and execute the notebook sequentially.


## Problems

***
* This remains a deliberately small two-convolution model, not a general image
  architecture.
* Changing the image or kernel size must still leave room for two valid
  convolutions and one pooling operation.

## Future Development

This example of basic image-based CNN serves to show a way that they can be trained to analyze patterns. Future work should be aimed at making the network more robust so that it can be adapted to a wider array of uses and applications. 
