import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np

class AutoEncoder(nn.Module):
    def __init__(self):
        super(AutoEncoder, self).__init__()
        image_dim = 784
        latent_dim = 40
        middle_dim = 128

        self.encoder_fc1 = nn.Linear(image_dim, middle_dim)
        self.encoder_fc2 = nn.Linear(middle_dim, latent_dim)

        self.decoder_fc1 = nn.Linear(latent_dim, middle_dim)
        self.decoder_fc2 = nn.Linear(middle_dim, image_dim)

    def encode(self, x):
        z = self.encoder_fc2(F.relu(self.encoder_fc1(x)))
        return z

    def decode(self, z):
        x = torch.sigmoid(self.decoder_fc2(F.relu(self.decoder_fc1(z))))
        return x

    def forward(self, x):
        z = self.encode(x.view(-1, 28 * 28))
        x_reconstructed = self.decode(z)
        return x_reconstructed

def auto_encoder_loss(reconstructed_x, x):
    cross_entropy = F.binary_cross_entropy(reconstructed_x, x.view(-1, 28 * 28), reduction='mean')
    return cross_entropy

def train_autoencoder(ds, device):
    dl = DataLoader(ds, batch_size=128, shuffle=True)
    model = AutoEncoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(10):
        print(f'Auto Encoder - epoch {epoch}')
        for images, _ in dl:
            images = images.to(device)
            optimizer.zero_grad()
            reconstructed_images = model(images)
            loss = auto_encoder_loss(reconstructed_images, images)
            loss.backward()
            optimizer.step()

    return model

def visualize_autoencoder_reconstruction(model, ds, device):
    dl = DataLoader(ds, batch_size=8, shuffle=True)
    images, _ = next(iter(dl))

    model.eval()
    with torch.no_grad():
        reconstructed_images = model(images.view(-1, 28 * 28).to(device))

    np_reconstructed_images = reconstructed_images.view(8, 28, 28).detach().cpu()
    np_images = images.view(8, 28, 28).detach().cpu()

    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i in range(8):
        axes[0, i].imshow(np_images.squeeze()[i], cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(np_reconstructed_images[i], cmap='gray')
        axes[1, i].axis('off')

    plt.suptitle('AutoEncoder input images vs. reconstructed images')
    plt.tight_layout()
    plt.show()

def generate_new_images_from_autoencoder(model, device):
    model.eval()
    with torch.no_grad():
        sample = torch.randn(16, 40).to(device)
        generated_images = model.decode(sample).detach().cpu()

    images = generated_images.view(16, 28, 28)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap='gray')
        ax.axis('off')

    plt.suptitle('Generated images from Auto Encoder latent space')
    plt.tight_layout()
    plt.show()

def visualize_auto_encoder_latent_space(model, ds, device):
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    images, labels = next(iter(dl))
    model.eval()

    with torch.no_grad():
        z_vectors = model.encode(images.view(-1, 28 * 28).to(device)).detach().cpu()

    z_2d = TSNE(n_components=2).fit_transform(z_vectors)
    plt.scatter(z_2d[:, 0], z_2d[:, 1])
    plt.title('2D t-SNE of Auto Encoder latent space')
    plt.show()

    for iii in range(10):
        indices = np.where(labels == iii)
        plt.scatter(z_2d[indices, 0], z_2d[indices, 1])
    plt.title('2D t-SNE of Auto Encoder latent space')
    plt.show()

def generate_new_images_from_autoencoder_clusters(model, ds, device):
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    images, labels = next(iter(dl))
    model.eval()

    with torch.no_grad():
        z_vectors = model.encode(images.view(-1, 28 * 28).to(device)).detach().cpu()

    for digit in range(10):
        indices = np.where(labels == digit)
        digit_z_vectors = z_vectors[indices, :].squeeze()
        digit_mean = digit_z_vectors.mean(axis=0)
        digit_std = digit_z_vectors.std(axis=0)

        gen_z = np.random.normal(loc=digit_mean, scale=digit_std, size=(16, 40))
        gen_z_t = torch.from_numpy(gen_z).float().to(device)

        with torch.no_grad():
            generated_images = model.decode(gen_z_t).detach().cpu()

        images = generated_images.view(16, 28, 28)
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        for i, ax in enumerate(axes.flat):
            ax.imshow(images[i], cmap='gray')
            ax.axis('off')

        plt.suptitle(f'Generated images from Auto Encoder latent space - cluster {digit}')
        plt.tight_layout()
        plt.show()

def interpolation(model, ds, device):
    dl = DataLoader(ds, batch_size=2, shuffle=True)
    images, labels = next(iter(dl))
    model.eval()

    n_transitions = 16
    with torch.no_grad():
        z_vectors = model.encode(images.view(-1, 28 * 28).to(device))

    linear_steps = torch.linspace(0, 1, n_transitions).unsqueeze(1).to(device)
    gradual_z_vectors = z_vectors[0, :] + linear_steps * (z_vectors[1, :] - z_vectors[0, :])

    with torch.no_grad():
        generated_images = model.decode(gradual_z_vectors).detach().cpu().view(n_transitions, 28, 28)

    fig, axes = plt.subplots(1, n_transitions, figsize=(8, 1))
    for i, ax in enumerate(axes.flat):
        ax.imshow(generated_images[i], cmap='gray')
        ax.axis('off')

    plt.suptitle(f'AE: Gradual transition between two images')
    plt.tight_layout()
    plt.show()


def run():
    # Mnist dataset and device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = datasets.MNIST('./data', train=True, download=True, transform=transforms.ToTensor())

    # Auto Encoder Training
    auto_encoder_model = train_autoencoder(dataset, device)

    # Can it reconstruct images well?
    visualize_autoencoder_reconstruction(auto_encoder_model, dataset, device)
    #
    # # Can it generate completely new images by sampling from the latent space?
    generate_new_images_from_autoencoder(auto_encoder_model, device)
    #
    # # Why can't it?
    visualize_auto_encoder_latent_space(auto_encoder_model, dataset, device)
    #
    # # Generate from clusters
    generate_new_images_from_autoencoder_clusters(auto_encoder_model, dataset, device)

    while True:
        interpolation(auto_encoder_model, dataset, device)

if __name__ == '__main__':
    run()
