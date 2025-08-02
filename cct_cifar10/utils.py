import torch
import torch.nn.functional as F
import numpy as np
import warnings

def compute_loss(logits, y_batch):
    return F.cross_entropy(logits, y_batch).mean().cpu()

def get_computing_device():
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    return device

class StepLRWithWarmup(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, step_size, gamma=0.1, warmup_epochs=3, 
                 warmup_lr_init=1e-5, min_lr=1e-5, last_epoch=-1, verbose=False):
        self.step_size = step_size
        self.gamma = gamma
        self.warmup_epochs = warmup_epochs
        self.warmup_lr_init = warmup_lr_init
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)
            
        if self.last_epoch == 0:
            return [self.warmup_lr_init for _ in self.optimizer.param_groups]
        
        # Warmup phase
        if self.last_epoch < self.warmup_epochs:
            warmup_progress = self.last_epoch / self.warmup_epochs
            return [
                self.warmup_lr_init + warmup_progress * (base_lr - self.warmup_lr_init)
                for base_lr in self.base_lrs
            ]
        
        # Post-warmup with step decay
        decay_factor = self.gamma ** ((self.last_epoch - self.warmup_epochs) // self.step_size)
        return [
            max(base_lr * decay_factor, self.min_lr)
            for base_lr in self.base_lrs
        ]