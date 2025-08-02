import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_paths(path):
    _, _, filenames = next(os.walk(path))
    images_paths = []
    for filename in sorted(filenames):            
        images_paths.append(os.path.join(path, filename))
    return np.stack(images_paths)

def central_crop(images, size):
    current_size = images.size(2)
    border_len = (current_size - size) // 2
    return images[:, :, border_len:current_size-border_len, border_len:current_size-border_len]

class RoadDataset(Dataset):
    def __init__(self, images, masks, transform, aug=None):
        self.images = sorted(images)
        self.masks = sorted(masks)
        self.transform = transform
        self.aug = aug
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):        
        im_name = self.images[idx]
        mask_name = self.masks[idx]
        
        image = cv2.imread(im_name)[:,:,::-1] / 255.0  # Convert BGR to RGB
        mask = cv2.imread(mask_name, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.float32)
        image = image.astype(np.float32)
        
        if self.aug:
            sample = self.aug(image=image, mask=mask)
        else:
            sample = {'image': image, 'mask': mask}
        
        sample['image'] = self.transform(sample['image']).float()
        sample['mask'] = self.transform(sample['mask']).float()
        return sample

def get_augmentations():
    train_augs = A.Compose([
        A.HorizontalFlip(),
        A.GaussNoise(var_limit=(1e-4, 1e-4)),
        A.Perspective(pad_mode=1, p=0.3),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=10, p=0.5),
        A.ColorJitter(brightness=(0.7, 1.3), contrast=(0.7, 1.3), 
                      hue=(-0.03, 0.03), saturation=(0.95, 1.5)),
        A.RGBShift(r_shift_limit=10/255, g_shift_limit=10/255, b_shift_limit=10/255, p=0.5),
        A.PadIfNeeded(min_height=512, min_width=512, border_mode=cv2.BORDER_CONSTANT, value=0)
    ])
    
    test_augs = A.Compose([
        A.PadIfNeeded(min_height=512, min_width=512, border_mode=cv2.BORDER_CONSTANT, value=0)
    ])
    
    return train_augs, test_augs