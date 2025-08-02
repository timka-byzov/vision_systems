import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict
from IPython import display
from torch.utils.data import DataLoader
from ...data.dataset import KITTIStereoRAM, get_transforms
from ...models.disparity_net import DisparityNet, DisparityNetConfig
from ...losses import MultiScaleDisparityLoss

# Configuration
PAD_HEIGHT = 128 * 3
PAD_WIDTH = 1280
RESIZES_HEIGHT = PAD_HEIGHT
RESIZES_WIDTH = PAD_WIDTH
BATCH_SIZE = 8
NUM_EPOCHS = 70
DATA_PATH = "./kitti_stereo_2012_training_data"

def train_network():
    transforms_train, transforms_test = get_transforms(
        PAD_HEIGHT, PAD_WIDTH, RESIZES_HEIGHT, RESIZES_WIDTH
    )
    
    train_dataset = KITTIStereoRAM(
        root=DATA_PATH, train=True, transforms=transforms_train
    )
    val_dataset = KITTIStereoRAM(
        root=DATA_PATH, train=False, transforms=transforms_test
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=12
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=4
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = DisparityNet(DisparityNetConfig()).to(device)
    criterion = MultiScaleDisparityLoss(
        scales=(8, 4, 2, 1),
        consistency_alpha=1.0,
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    
    metrics = defaultdict(list)
    
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        train_loss = []
        val_loss = []
        
        model.train()
        for left_image, right_image in tqdm(train_loader):
            optimizer.zero_grad()
            
            left_image = left_image.to(device)
            right_image = right_image.to(device)
            
            disparity_maps = model(left_image)
            loss = criterion(left_image, right_image, disparity_maps)
            loss.backward()
            optimizer.step()
            
            train_loss.append(loss.item())
        
        model.eval()
        with torch.no_grad():
            for left_image, right_image in tqdm(val_loader):
                left_image = left_image.to(device)
                right_image = right_image.to(device)
                
                disparity_maps = model(left_image)
                loss = criterion(left_image, right_image, disparity_maps)
                val_loss.append(loss.item())
        
        metrics['train_loss'].append(np.mean(train_loss))
        metrics['val_loss'].append(np.mean(val_loss))
        
        display.clear_output()
        plt.figure(figsize=(20, 7))
        ax1 = plt.subplot(2, 2, 1)
        ax1.imshow(disparity_maps[-1][0, 0].cpu().detach().numpy(), "plasma")
        
        ax2 = plt.subplot(2, 2, 3)
        ax2.imshow(left_image.cpu()[0].permute(1, 2, 0))
        
        ax3 = plt.subplot(1, 2, 2)
        ax3.plot(metrics['train_loss'], label='train')
        ax3.plot(metrics['val_loss'], label='val')
        ax3.set_xlabel('Epochs', fontsize=20)
        ax3.set_ylabel('Loss', fontsize=20)
        ax3.grid()
        ax3.legend()
        
        plt.show()
        print(
            f"Epoch {epoch + 1} of {NUM_EPOCHS} "
            f"took {time.time() - start_time:.3f}s\n"
            f"Train Loss: {metrics['train_loss'][-1]:.4f}, "
            f"Val Loss: {metrics['val_loss'][-1]:.4f}"
        )
    
    torch.save(model.state_dict(), "monodepth_model.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train_network()