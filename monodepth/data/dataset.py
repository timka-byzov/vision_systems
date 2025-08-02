import os
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from pathlib import Path
from tqdm import tqdm
import random
import torchvision.transforms as transforms

def pad_to_size(images, min_height, min_width):
    if images.shape[1] < min_height:
        images = torchvision.transforms.functional.pad(
            images, (0, 0, 0, min_height - images.shape[1])
        )
    if images.shape[2] < min_width:
        images = torchvision.transforms.functional.pad(
            images, (0, min_width - images.shape[2], 0, 0)
        )
    return images

def normalize(image):
    return image / 255.

class KITTIStereoRAM(Dataset):
    def __init__(self, root, train=True, transforms=None):
        super().__init__()
        self.root = Path(root)
        if train:
            self.path_to_dataset = self.root / 'train'
        else:
            self.path_to_dataset = self.root / 'val'
            
        self.transforms = transforms
        self.left_images = []
        self.right_images = []
        
        for left_image_path in tqdm((self.path_to_dataset / 'colored_0').rglob('*.png')):
            right_image_path = left_image_path.as_posix().replace('colored_0', 'colored_1')
            left_image = read_image(left_image_path.as_posix())
            right_image = read_image(right_image_path)
            self.left_images.append(left_image)
            self.right_images.append(right_image)

    def __len__(self):
        return len(self.left_images)

    def __getitem__(self, index):
        left_img = self.left_images[index]
        right_img = self.right_images[index]
        
        if self.transforms is not None:
            left_img, right_img = self.transforms(left_img, right_img)
        return left_img, right_img

def get_transforms(PAD_HEIGHT, PAD_WIDTH, RESIZES_HEIGHT, RESIZES_WIDTH):
    color_jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.2)
    
    def transforms_train(left_image, right_image):
        left_image = color_jitter(left_image)
        right_image = color_jitter(right_image)
        if random.random() < 0.5:
            left_image = torchvision.transforms.functional.hflip(left_image)
            right_image = torchvision.transforms.functional.hflip(right_image)
            
        left_image = pad_to_size(left_image, PAD_HEIGHT, PAD_WIDTH)
        right_image = pad_to_size(right_image, PAD_HEIGHT, PAD_WIDTH)
        
        left_image = torchvision.transforms.functional.resize(
            left_image, (RESIZES_HEIGHT, RESIZES_WIDTH)
        )
        right_image = torchvision.transforms.functional.resize(
            right_image, (RESIZES_HEIGHT, RESIZES_WIDTH)
        )
        return normalize(left_image), normalize(right_image)
    
    def transforms_test(left_image, right_image):
        left_image = pad_to_size(left_image, PAD_HEIGHT, PAD_WIDTH)
        right_image = pad_to_size(right_image, PAD_HEIGHT, PAD_WIDTH)
        
        left_image = torchvision.transforms.functional.resize(
            left_image, (RESIZES_HEIGHT, RESIZES_WIDTH)
        )
        right_image = torchvision.transforms.functional.resize(
            right_image, (RESIZES_HEIGHT, RESIZES_WIDTH)
        )
        return normalize(left_image), normalize(right_image)
    
    return transforms_train, transforms_test