# fashion-mnist-vae
A PyTorch implementation of a Variational Autoencoder (VAE) for image reconstruction and latent space representation using the FashionMNIST dataset.
# FashionMNIST Variational Autoencoder (VAE)

This repository contains a PyTorch implementation of a Variational Autoencoder (VAE) for image reconstruction using the FashionMNIST dataset. VAEs are generative models that learn a latent representation of input data by mapping it to a distribution, allowing for the generation of new samples and efficient reconstruction.

## Project Overview
The model follows the standard VAE architecture consisting of an **Encoder** that maps images to a latent space distribution (defined by mean $\mu$ and log-variance $\log\sigma^2$) and a **Decoder** that reconstructs images from sampled latent vectors.

## Architecture
### Encoder
- **Input:** Flattened 28x28 grayscale images (784 units).
- **Hidden Layer:** Fully connected layer with 400 units and ReLU activation.
- **Latent Space:** Two parallel linear layers producing 20-dimensional vectors for $\mu$ and $\log\sigma^2$.

### Reparameterization Trick
To enable backpropagation through stochastic sampling, the model uses:
$$z = \mu + \epsilon \cdot \sigma$$
where $\epsilon \sim \mathcal{N}(0, I)$.

### Decoder
- **Hidden Layer:** Fully connected layer with 400 units and ReLU activation.
- **Output:** Fully connected layer with 784 units and Sigmoid activation to reconstruct the normalized pixel values.

## Loss Function
The total loss is the sum of two components:
1. **Binary Cross-Entropy (BCE):** Measures how well the reconstructed image matches the input.
2. **Kullback-Leibler Divergence (KLD):** Regularizes the latent space by measuring the divergence between the learned distribution and a standard normal distribution $\mathcal{N}(0, I)$.

## Training Details
- **Optimizer:** Adam with a learning rate of $1 \times 10^{-3}$.
- **Batch Size:** 128.
- **Epochs:** 10.

| Epoch | Average Loss |
|-------|--------------|
| 1     | 284.3904     |
| 5     | 245.9450     |
| 10    | 242.5402     |



## Usage
### Requirements
Ensure you have the following installed:
- Python 3.x
- PyTorch
- Torchvision
- Matplotlib

```bash
pip install torch torchvision matplotlib
