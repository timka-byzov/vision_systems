import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from ..data.dataset import RoadDataset, get_paths, get_augmentations, central_crop
from ..models.unet import Unet
from ..models.resnet_unet import ResNetUNet18, ResNetUNet50
from ..losses import DICELoss, calc_iou

def train_step(model, loader, opt, loss_fn, predictions_thr, device, crop_size=370):
    losses, ious = [], []
    model.train()
    for batch in loader:
        opt.zero_grad()
        images, masks = batch['image'].to(device), batch['mask'].to(device)
        predictions = model(images)
        predictions, masks = central_crop(predictions, crop_size), central_crop(masks, crop_size)
        loss = loss_fn(predictions, masks)
        loss.backward()
        iou = calc_iou(
            (predictions.detach().cpu().numpy() > predictions_thr).astype(np.float32),
            masks.detach().cpu().numpy()
        )
        losses.append(loss.item())
        ious.append(iou)
        opt.step()
    return np.mean(losses), np.mean(ious)

def validate_model(model, loader, loss_fn, predictions_thr, device, crop_size=370):
    losses, ious = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            images, masks = batch['image'].to(device), batch['mask'].to(device)
            predictions = model(images)
            predictions, masks = central_crop(predictions, crop_size), central_crop(masks, crop_size)
            loss = loss_fn(predictions, masks)
            iou = calc_iou(
                (predictions.detach().cpu().numpy() > predictions_thr).astype(np.float32),
                masks.detach().cpu().numpy()
            )
            losses.append(loss.item())
            ious.append(iou)
    return np.mean(losses), np.mean(ious)

def train_loop(num_epochs, model, train_loader, test_loader, opt, loss_fn, prediction_thr, device, stop_iou, scheduler=None, crop_size=370):
    metrics = {'train_loss': [], 'dev_iou': []}

    for epoch in tqdm(range(num_epochs)):
        train_loss, train_iou = train_step(model, train_loader, opt, loss_fn, prediction_thr, device, crop_size)
        test_loss, test_iou = validate_model(model, test_loader, loss_fn, prediction_thr, device, crop_size)
        
        metrics["train_loss"].append((epoch, train_loss))
        metrics["dev_iou"].append((epoch, test_iou))
        
        clear_output(True)
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.title("Training Loss")
        plt.plot(*zip(*metrics["train_loss"]))
        plt.grid()
        
        plt.subplot(1, 2, 2)
        plt.title("Validation IoU")
        plt.plot(*zip(*metrics["dev_iou"]))
        plt.axhline(stop_iou, ls=":", label="threshold", c="grey")
        plt.grid()
        plt.show()
        
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val IoU: {test_iou:.4f}")
        
        if scheduler is not None:
            scheduler.step(test_loss)
            
        if test_iou >= stop_iou:
            print(f"\nEarly stopping at epoch {epoch+1} as validation IoU reached {test_iou:.4f}")
            break
            
    return metrics

def main():
    # Configuration
    data_path = "./ysda/dcvg/homework02/data"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 16
    num_epochs = 150
    prediction_thr = 0.5
    crop_size = 370
    
    # Get data paths
    X_train = get_paths(f"{data_path}/train/images")
    y_train = get_paths(f"{data_path}/train/gt")
    X_test = get_paths(f"{data_path}/test/images")
    y_test = get_paths(f"{data_path}/test/gt")
    
    # Get augmentations
    train_augs, test_augs = get_augmentations()
    
    # Create datasets and loaders
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = RoadDataset(X_train, y_train, transform, train_augs)
    test_dataset = RoadDataset(X_test, y_test, transform, test_augs)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    # Initialize model
    # model = Unet(in_channels=3, n_classes=1).to(device)  # For basic U-Net
    model = ResNetUNet50(num_classes=1).to(device)  # For ResNet-based U-Net
    
    # Set up training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.8, min_lr=1e-5, threshold=1e-2
    )
    loss_fn = DICELoss()
    
    # Train model
    metrics = train_loop(
        num_epochs, model, train_loader, test_loader, optimizer, loss_fn, 
        prediction_thr, device, 0.87, scheduler, crop_size
    )
    
    # Save model
    torch.save(model.state_dict(), "road_segmentation_model.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    main()