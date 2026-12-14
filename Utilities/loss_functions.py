import torch.nn as nn
from torchmetrics.classification import Accuracy
from torch.nn import BCELoss, functional
import torch
import numpy as np
import matplotlib.pyplot as plt
from Utilities import velocity_usage as vu
#######################################################
#************ LOSS FUNCTION UTILITIES ****************#
#######################################################

# Apply threshold
class Binarize(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        return (torch.sigmoid(x) > self.threshold).float()
    
# Defines the specific pixels that the loss function might look into
# Mode: 
# - flatten if a mask operates and a flatten tensor is propagated (default)
# - overwrite if output is overwrited by the target in the mask locations, then the structure is kept
class Mask_LossFunction(nn.Module):
    def __init__(self, lossFunction, mask_law=None, mode="flatten"):
        super(Mask_LossFunction, self).__init__()
        
        self.lossFunction = lossFunction
        
        self.mode = mode
        
        if mask_law is None: 
            self.mask_law = self._default_mask_law
        else:
            self.mask_law = mask_law
            
    # Do not consider cells with 0 value  
    # The loss function used must be a mean across the tensor lenght, 
    # so that the quantity of solid cells do not affect the loss
    def _default_mask_law(self,output, target, threshold=0): 
        # Mask consider only target != 0, i.e, non-solid cells
        #mask = (target > threshold) | (target < -threshold)
        mask = torch.abs(target) > threshold
        return mask
    
    def forward(self, output, target):
        
        if output.size() != target.size():
            raise ValueError(f"CustomLoss forward: Tensors have different sizes ({output.size()} vs {target.size()})")
        
        if self.mode == 'flatten':
            loss    = 0.0
            C       = output.shape[1]
            for c in range(C):
                mask_c   = self.mask_law(output[:, c], target[:, c])
                loss    += self.lossFunction(output[:, c][mask_c], target[:, c][mask_c])
            return loss / C
                
        elif self.mode == 'overwrite':
            mask = self.mask_law(output, target)
            temp_output = output.clone()
            temp_output[~mask] = target[~mask]
            output = temp_output            
            return self.lossFunction(output, target)
        
        else: raise Exception(f"Mask_LossFunction mode {self.mode} not implemented. Must be one of flatten or overwrite")

        
    
    
    
    
#######################################################
#************ LOSS FUNCTIONS  ************************#
#######################################################

# MY COMPOSED FUNCTIONS
    
class MeanBiasError(nn.Module):
    def __init__(self):
        super(MeanBiasError, self).__init__()

    def forward(self, output, target):
        if output.shape != target.shape:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        # Calculate magnitude for multi-channel fields
        if output.shape[1] > 1:
            output = torch.sqrt((output[:, :3]**2).sum(dim=1))
            target = torch.sqrt((target[:, :3]**2).sum(dim=1))
        else:
            output = output.squeeze(1)
            target = target.squeeze(1)

        mean_o = output.mean()
        mean_t = target.mean()

        return 100 * (mean_o - mean_t).abs() / mean_t.abs()


class MeanBiasError_inVoid(nn.Module):
    def __init__(self):
        super(MeanBiasError_inVoid, self).__init__()

    def forward(self, output, target, input):
        if output.shape != target.shape:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")
        
        if output.shape[1] > 1:
            output_mag = torch.sqrt((output[:, :3]**2).sum(dim=1))
            target_mag = torch.sqrt((target[:, :3]**2).sum(dim=1))
        else:
            output_mag = output.squeeze(1).abs()
            target_mag = target.squeeze(1).abs()
            
        mask = input[:, 0] > 0
        
        mean_o = output_mag[mask].mean()
        mean_t = target_mag[mask].mean()

        mean_error = 100 * (mean_o - mean_t).abs() / mean_t.abs()

        return mean_error
        
class PearsonCorr(nn.Module):
    def __init__(self, N_samples=None, eps=1e-16, reverse=False):
        super(PearsonCorr, self).__init__()
        self.eps=eps
        self.N_samples=N_samples 
        self.reverse = reverse
        
    def forward(self, output, target):
        if output.shape != target.shape:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        if output.shape[1] > 1:
            output = torch.sqrt((output[:, :3]**2).sum(dim=1))
            target = torch.sqrt((target[:, :3]**2).sum(dim=1))
        else:
            output = output.squeeze(1)
            target = target.squeeze(1)
            
        # 1. Flatten the tensors to treat all cells as a single distribution
        o = output.flatten()
        t = target.flatten()
        
        if self.N_samples is not None:         
            indx = torch.randperm(o.size(0))[:self.N_samples]
            o = o[indx]
            t = t[indx]
        
        # 2. Centering (Subtract the mean)
        o_mu = o - o.mean()
        t_mu = t - t.mean()
        
        numerator   = torch.sum(t_mu * o_mu)
        denominator = torch.sqrt(torch.sum(t_mu**2)) * torch.sqrt(torch.sum(o_mu**2))
        corr = (numerator / (denominator + self.eps))
        
        return corr if not self.reverse else 1-corr
    
    
class PearsonCorr_inVoid(nn.Module):
    def __init__(self, eps=1e-16, reverse=False):
        super(PearsonCorr_inVoid, self).__init__()
        self.eps=eps
        self.reverse = reverse
        
    def forward(self, output, target, input):
        if output.shape != target.shape:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        
        if output.shape[1] > 1:
            output = torch.sqrt((output[:, :3]**2).sum(dim=1))
            target = torch.sqrt((target[:, :3]**2).sum(dim=1))
        else:
            output = output.squeeze(1)
            target = target.squeeze(1)
            
        mask = input[:, 0] > 0
        
        
        # 1. Flatten the tensors to treat all cells as a single distribution
        o = output[mask].flatten()
        t = target[mask].flatten()
        
        # 2. Centering (Subtract the mean)
        o_mu = o - o.mean()
        t_mu = t - t.mean()
        
        numerator   = torch.sum(t_mu * o_mu)
        denominator = torch.sqrt(torch.sum(t_mu**2)) * torch.sqrt(torch.sum(o_mu**2))
        corr = (numerator / (denominator + self.eps))
        
        return corr if not self.reverse else 1-corr
    
class KGE(nn.Module):
    def __init__(self):
        super(KGE, self).__init__()
        
        self.corr = PearsonCorr(2000)
      
    def forward(self, output, target):
        mean_pred = torch.mean(output)
        mean_true = torch.mean(target)
        bias      = 1.0 - (mean_pred / mean_true)
        inv_corr  = 1.0 - self.corr(output, target)
        
        return torch.sqrt(bias**2 + inv_corr**2)
    
    
class Divergent(nn.Module):
    def __init__(self):
        super(Divergent, self).__init__()
        
    def forward(self, output, target):
        if output.shape[0] != target.shape[0] or output.shape[2:] != target.shape[2:]:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")
            
        if output.shape[1] < 3 or target.shape[1] < 3:
            raise ValueError(f"Shape mismatch: output {output.shape} or target {target.shape} need to have at least 3 channels (z,y,x)")
        
        out_div =  (output[:, 0, 2:  , 1:-1, 1:-1] - output[:, 0,  :-2, 1:-1, 1:-1]) / 2.0
        out_div += (output[:, 1, 1:-1, 2:  , 1:-1] - output[:, 1, 1:-1,  :-2, 1:-1]) / 2.0
        out_div += (output[:, 2, 1:-1, 1:-1, 2:  ] - output[:, 2, 1:-1, 1:-1,  :-2]) / 2.0
        

        return out_div.abs().mean()
    

class Divergent_inVoid(nn.Module):
    def __init__(self):
        super(Divergent_inVoid, self).__init__()

    def forward(self, output, target, input):
        if output.shape[0] != target.shape[0] or output.shape[2:] != target.shape[2:]:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        if output.shape[1] < 3 or target.shape[1] < 3:
            raise ValueError(f"Shape mismatch: output {output.shape} or target {target.shape} need to have at least 3 channels (z,y,x)")

        fluid_mask = input[:, 0:1] > 0

        # Divergence
        res = vu.d_dz(output[:, 0:1], fluid_mask)
        res += vu.d_dy(output[:, 1:2], fluid_mask)
        res += vu.d_dx(output[:, 2:3], fluid_mask)

        mask = fluid_mask[:, 0, 1:-1, 1:-1, 1:-1]
        return res[mask].abs().mean()

class MassConservation_inVoid(nn.Module):
    def __init__(self):
        super(MassConservation_inVoid, self).__init__()

    def forward(self, output, target, input):
        if output.shape[0] != target.shape[0] or output.shape[2:] != target.shape[2:]:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        if output.shape[1] < 3 or target.shape[1] < 3:
            raise ValueError(f"Shape mismatch: output {output.shape} or target {target.shape} need to have at least 3 channels (z,y,x)")

        if input.shape[1] < 2:
            raise ValueError("Input must contain at least two channels (geometry, rho).")

        fluid_mask = input[:, 0:1] > 0
        
        # Mass conservation
        res = vu.d_dz(3*output[:, 3:4] * output[:, 0:1], fluid_mask)
        res += vu.d_dy(3*output[:, 3:4] * output[:, 1:2], fluid_mask)
        res += vu.d_dx(3*output[:, 3:4] * output[:, 2:3], fluid_mask)

        mask = fluid_mask[:, 0, 1:-1, 1:-1, 1:-1]
        return res[mask].square().mean()

class Stokes_inVoid(nn.Module):
    def __init__(self, mu=1/3):
        super(Stokes_inVoid, self).__init__()

        self.mu = mu

    def forward(self, output, target, input):

        if output.shape[0] != target.shape[0] or output.shape[2:] != target.shape[2:]:
            raise ValueError(f"Shape mismatch: {output.shape} vs {target.shape}")

        if output.shape[1] < 4:
            raise ValueError("Output must have four channels (z,y,x,p).")

        fluid_mask = input[:, 0:1] > 0

        
        # Residual z
        res = ( - vu.d_dz(output[:, 3:4], fluid_mask) + self.mu *  (
                                                            vu.d2_dz2(output[:, 0:1], fluid_mask) +
                                                            vu.d2_dy2(output[:, 0:1], fluid_mask) +
                                                            vu.d2_dx2(output[:, 0:1], fluid_mask)
                                                        )
              ).square()

        
        # Residual y
        res += ( - vu.d_dy(output[:, 3:4], fluid_mask) + self.mu * (
                                                            vu.d2_dz2(output[:, 1:2], fluid_mask) +
                                                            vu.d2_dy2(output[:, 1:2], fluid_mask) +
                                                            vu.d2_dx2(output[:, 1:2], fluid_mask)
                                                        )
               ).square()


        # Residual x
        res += ( -  vu.d_dx(output[:, 3:4], fluid_mask) + self.mu * (
                                                            vu.d2_dz2(output[:, 2:3], fluid_mask) +
                                                            vu.d2_dy2(output[:, 2:3], fluid_mask) +
                                                            vu.d2_dx2(output[:, 2:3], fluid_mask)
                                                        )
               ).square()

        return res[fluid_mask[:, 0, 1:-1, 1:-1, 1:-1]].mean()

    
class MSE_Velocity(nn.Module):
    def __init__(self):
        super(MSE_Velocity, self).__init__()
        self.mse    = nn.MSELoss()
        
    def forward(self, output, target):

        loss =  self.mse(output[:,0], target[:,0]) # Ux
        loss += self.mse(output[:,1], target[:,1]) # Uy
        loss += self.mse(output[:,2], target[:,2]) # Uz

        return loss
        

class MSE_Divergent(nn.Module):
    def __init__(self, div_weight: np.uint = 10):
        super(MSE_Divergent, self).__init__()
        self.div    = Divergent_inVoid()
        self.mse    = MSE_Velocity()
        self.alpha  = div_weight
        
    def forward(self, output, target, input):
        loss = self.mse(output, target)
        loss += self.alpha * self.div(output, target, input)
        return loss

class MSE_Stokes_Divergent(nn.Module):
    def __init__(self, div_weight: np.uint = 10, stk_weight: np.uint = 1000):
        super(MSE_Stokes_Divergent, self).__init__()
        self.div    = Divergent_inVoid()
        self.stokes = Stokes_inVoid(fun_denorm=vu.tensor_denorm, mu=1/3)
        self.mse    = MSE_Velocity()
        self.alpha  = div_weight
        self.beta   = stk_weight
        
    def forward(self, output, target, input):
        loss  = self.mse(output, target)
        loss += self.alpha * self.div(output, target, input)
        loss += self.beta  * self.stokes(output, target, input)
        return loss
