import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
import numpy as np
import matplotlib.pyplot as plt
from ..models.cct import CompactConvTransformer3x1
from ..utils import compute_loss, StepLRWithWarmup, get_computing_device

def load_cifar10(data_path):
    # CIFAR-10 mean and std
    means = np.array((0.4914, 0.4822, 0.4465))
    stds = np.array((0.2470, 0.2435, 0.2616))
    
    # Data augmentation transforms
    transform_augment = transforms.Compose([
        transforms.RandomResizedCrop((32,32), scale=(0.9, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation([-5, 5]),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.2),
        transforms.Normalize(means, stds),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(means, stds),
    ])
    
    # Load datasets
    train_dataset = torchvision.datasets.CIFAR10(
        data_path, train=True, transform=transform_augment, download=True
    )
    val_dataset = torchvision.datasets.CIFAR10(
        data_path, train=False, transform=transform_test, download=True
    )
    
    return train_dataset, val_dataset

def train_model(model, train_loader, val_loader, device, num_epochs=120):
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=1e-4)
    scheduler = StepLRWithWarmup(optimizer, 40, gamma=0.3, warmup_epochs=10)
    
    train_losses = []
    val_accuracies = []
    
    for epoch in tqdm(range(num_epochs)):
        start_time = time.time()
        model.train()
        epoch_losses = []
        
        # Training loop
        for X_batch, y_batch in tqdm(train_loader, leave=False):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = compute_loss(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        
        # Update learning rate
        scheduler.step()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                _, predicted = torch.max(logits.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        
        # Record metrics
        train_loss = np.mean(epoch_losses)
        val_accuracy = correct / total
        train_losses.append(train_loss)
        val_accuracies.append(val_accuracy)
        
        # Print progress
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_accuracy:.4f} | "
              f"Time: {time.time()-start_time:.2f}s")
    
    return train_losses, val_accuracies

def main():
    # Configuration
    data_path = "./cifar_data"
    device = get_computing_device()
    print(f"Using device: {device}")
    
    # Load data
    train_dataset, val_dataset = load_cifar10(data_path)
    train_loader = DataLoader(train_dataset, batch_size=50, shuffle=True, num_workers=16)
    val_loader = DataLoader(val_dataset, batch_size=50, shuffle=False, num_workers=16)
    
    # Initialize model
    model = CompactConvTransformer3x1(
        input_height=32, input_width=32, n_tokens=16, n_input_channels=3,
        embedding_dim=128, num_layers=4, num_heads=4, num_classes=10, mlp_ratio=2
    ).to(device)
    
    # Train model
    train_losses, val_accuracies = train_model(
        model, train_loader, val_loader, device, num_epochs=120
    )
    
    # Save model
    torch.save(model.state_dict(), "cct_cifar10_model.pth")
    print("Training complete. Model saved.")
    
    # Plot results
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.grid()
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title("Validation Accuracy")
    plt.grid()
    plt.savefig("training_results.png")
    plt.show()

if __name__ == "__main__":
    main()