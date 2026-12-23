# CIFAR-10 Image Classifier with a Custom Residual CNN

An image classifier that sorts small colour photos into 10 classes, such as airplane, cat and truck. The network is designed from scratch with residual (skip) connections in TensorFlow/Keras, without a pretrained model.

## Results

**80.2% accuracy on 9,000 test images** (macro F1 0.801), with 2.5 million parameters.

| Best classes (F1) | Weakest classes (F1) |
|---|---|
| Automobile 0.91 | Cat 0.67 |
| Ship 0.91 | Dog 0.72 |
| Truck 0.88 | Frog 0.74 |

The most common mix-up is between cats and dogs, and the model also tends to call cats and deer "frog".

![Confusion matrix](images/confusion_matrix.png)

## What I did

- Split 60,000 images 70/15/15, keeping the classes balanced in every part.
- Built a fast `tf.data` input pipeline with augmentation (flips, rotation, zoom, shift, shear) on the training images only.
- Designed the residual network with batch normalisation, dropout and weight decay.
- Trained with early stopping, which ended training at epoch 46 and kept the weights from epoch 36.
- Used Grad-CAM to see which parts of an image drove each prediction, including the mistakes.

![Training curves](images/training_curves.png)

## Run it

Open `cifar10_residual_cnn.ipynb` in Google Colab, choose a T4 GPU runtime and select **Run all**. When asked, upload `cifar-10-python.tar.gz` from the [CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html).

## Built with

Python, TensorFlow/Keras, scikit-learn, NumPy, pandas, Matplotlib
