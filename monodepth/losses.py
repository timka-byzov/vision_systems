import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_disparity(image, disparity_map):
    batch_size, _, height, width = image.size()
    
    # Create base grid
    x_base = torch.linspace(0, 1, width).repeat(batch_size, height, 1).type_as(image)
    y_base = torch.linspace(0, 1, height).repeat(batch_size, width, 1).transpose(1, 2).type_as(image)
    
    # Apply disparity shift in X direction
    x_shifts = disparity_map[:, 0, :, :]
    flow_field = torch.stack((x_base + x_shifts, y_base), dim=3) * 2.0 - 1.0
    
    # Apply grid sample
    return F.grid_sample(image, flow_field, align_corners=True)

class DisparityConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        
    def forward(self, left_disparity_map, right_disparity_map):
        warped_right_disp = apply_disparity(right_disparity_map, left_disparity_map)
        left_loss = self.l1_loss(left_disparity_map, warped_right_disp)
        
        warped_left_disp = apply_disparity(left_disparity_map, right_disparity_map)
        right_loss = self.l1_loss(right_disparity_map, warped_left_disp)
        
        return (left_loss + right_loss) / 2

class DisparitySmoothnessLoss(nn.Module):
    @staticmethod
    def x_grad(image):
        img = F.pad(image, (0, 1, 0, 0), mode='replicate')
        grad_x = image[:, :, :, :-1] - image[:, :, :, 1:]
        return grad_x

    @staticmethod
    def y_grad(image):
        img = F.pad(image, (0, 0, 0, 1), mode='replicate')
        grad_y = image[:, :, :-1, :] - image[:, :, 1:, :]
        return grad_y

    def forward(self, disparity_map, image):
        disp_grad_x = self.x_grad(disparity_map)
        disp_grad_y = self.y_grad(disparity_map)
        
        img_grad_x = self.x_grad(image)
        img_grad_y = self.y_grad(image)
        
        weight_x = torch.exp(-torch.norm(img_grad_x, p=2, dim=1, keepdim=True))
        weight_y = torch.exp(-torch.norm(img_grad_y, p=2, dim=1, keepdim=True))
        
        smoothness_x = torch.abs(disp_grad_x) * weight_x
        smoothness_y = torch.abs(disp_grad_y) * weight_y
        
        return smoothness_x.mean() + smoothness_y.mean()

class DSSIMLoss(nn.Module):
    def __init__(self, window_size=3, max_val=1.0):
        super().__init__()
        self.window_size = window_size
        self.max_val = max_val
        self.padding = (window_size - 1) // 2
        
        # Create a simple averaging kernel instead of Gaussian for simplicity
        self.window = torch.ones(1, 1, window_size, window_size) / (window_size * window_size)
        
        self.C1 = (0.01 * self.max_val) ** 2
        self.C2 = (0.03 * self.max_val) ** 2

    def forward(self, image1, image2):
        b, c, h, w = image1.shape
        
        # Repeat window for all channels
        window = self.window.repeat(c, 1, 1, 1).to(image1.device)
        
        # Compute local means
        mu1 = F.conv2d(image1, window, padding=self.padding, groups=c)
        mu2 = F.conv2d(image2, window, padding=self.padding, groups=c)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        # Compute variances
        sigma1_sq = F.conv2d(image1 * image1, window, padding=self.padding, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(image2 * image2, window, padding=self.padding, groups=c) - mu2_sq
        sigma12 = F.conv2d(image1 * image2, window, padding=self.padding, groups=c) - mu1_mu2
        
        # Compute SSIM
        ssim_map = ((2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)) / \
                   ((mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2))
        
        loss = torch.clamp(1. - ssim_map, min=0, max=1) / 2.
        return loss.mean()

class AppearanceMatchingLoss(nn.Module):
    def __init__(self, alpha=0.85):
        super().__init__()
        self.alpha = alpha
        self.l1_loss = nn.L1Loss()
        self.dssim_loss = DSSIMLoss(3)
        
    def forward(self, left_disparity_map, right_disparity_map, left_image, right_image):
        left_reconstructed = apply_disparity(right_image, left_disparity_map)
        right_reconstructed = apply_disparity(left_image, right_disparity_map)
        
        left_l1 = self.l1_loss(left_image, left_reconstructed)
        left_dssim = self.dssim_loss(left_image, left_reconstructed)
        
        right_l1 = self.l1_loss(right_image, right_reconstructed)
        right_dssim = self.dssim_loss(right_image, right_reconstructed)
        
        l1_loss = (left_l1 + right_l1) / 2
        ssim_loss = (left_dssim + right_dssim) / 2
        
        return self.alpha * ssim_loss + (1 - self.alpha) * l1_loss

class MultiScaleDisparityLoss(nn.Module):
    def __init__(
        self,
        appearance_alpha: float = 1.0,
        consistency_alpha: float = 1.0,
        scales: tuple = (1,)
    ):
        super().__init__()
        self.appearance_alpha = appearance_alpha
        self.consistency_alpha = consistency_alpha
        self.scales = scales
        self.smoothness_alphas = [0.1 / scale for scale in self.scales]
        
        self.consistency_loss = DisparityConsistencyLoss()
        self.smoothness_loss = DisparitySmoothnessLoss()
        self.appearance_loss = AppearanceMatchingLoss(0.85)
        
    def forward(self, left_image, right_image, disparity_maps):
        loss = 0
        for i, (scale, disparity_map) in enumerate(zip(self.scales, disparity_maps)):
            left_disp, right_disp = disparity_map.split(1, 1)
            
            # Resize images to match disparity scale
            resized_left = F.interpolate(left_image, scale_factor=1/scale, mode='bilinear', align_corners=True)
            resized_right = F.interpolate(right_image, scale_factor=1/scale, mode='bilinear', align_corners=True)
            
            # Compute losses
            consistency_loss = self.consistency_loss(left_disp, right_disp)
            smoothness_loss = (self.smoothness_loss(left_disp, resized_left) + 
                              self.smoothness_loss(right_disp, resized_right))
            appearance_loss = self.appearance_loss(left_disp, right_disp, resized_left, resized_right)
            
            # Combine losses
            scale_loss = (self.appearance_alpha * appearance_loss +
                          self.consistency_alpha * consistency_loss +
                          self.smoothness_alphas[i] * smoothness_loss)
            
            loss += scale_loss
            
        return loss