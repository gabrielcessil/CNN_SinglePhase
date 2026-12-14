import torch
import numpy              as np
import matplotlib.pyplot  as plt
#import tensorflow         as tf
from scipy.stats          import gaussian_kde
from matplotlib.ticker    import LogLocator, LogFormatterSciNotation
from torch.utils.data     import DataLoader
from matplotlib.ticker    import ScalarFormatter
import torch.nn.functional as F

from Architectures.Unet   import Extended_DannyKo, Modified_DannyKo
from Architectures.MSnet  import Extended_JavierSantos
from Architectures.Models import SubModels_Composition
from Architectures.PINN_Model import MY_PIMODEL,MY_PIMODEL_2

from Utilities            import dataset_reader as dr
from Utilities            import nn_trainner as nnt

  
#######################################################
#************ UTILS:                       ***********#
#######################################################

def print_n_params(model, pytorch=True):
    if pytorch:
        trainable       = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable   = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    else:
        trainable       = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
        non_trainable   = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)

    print("Trainable params:     ", trainable)
    print("Non-trainable params: ", non_trainable)
    print("Total params:         ", trainable + non_trainable)

def get_masked_slices(inp, tar, slice_idx, axis='front'):
    """Extracts and masks 2D slices from 3D volumes based on orientation."""
    if axis == 'front':
        # XY Plane (slice along Z)
        i_slc = inp[slice_idx, :, :].cpu().numpy()
        t_slc = tar[slice_idx, :, :].cpu().numpy()
    elif axis == 'side':
        # YZ Plane (slice along Y)
        i_slc = inp[:, :, slice_idx].cpu().numpy()
        t_slc = tar[:, :, slice_idx].cpu().numpy()
    
    mask = (i_slc == 0)
    return np.ma.array(t_slc, mask=mask)

def apply_scientific_colorbar(cbar, orientation='horizontal'):
    """Force scientific notation on colorbar ticks."""

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))

    # Set formatter through the Colorbar object itself
    cbar.formatter = formatter

    # Update ticks after assigning the formatter
    cbar.update_ticks()

    # Ensure scientific notation offset is visible
    if orientation == 'horizontal':
        cbar.ax.xaxis.get_offset_text().set_visible(True)
    else:
        cbar.ax.yaxis.get_offset_text().set_visible(True)
  
#######################################################
#************ COMPARISONS:                 ***********#
####################################################### 

import os
def Plot_Front_Comparison(models, datapath, component, sample_idx=0, slice_idx=60, save_mode=False, save_tag=""):
    """Saves Target and Models to 'Plot_Front_Comparison/' folder."""
    
    dataset    = dr.LazyDatasetTorch(h5_path=datapath, 
                                    list_ids=None, 
                                    x_dtype=torch.float32,
                                    y_dtype=torch.float32)
    
    inp, tar    = dataset[sample_idx]
    inp, tar    = inp.unsqueeze(0).to(dtype=torch.float32), tar.unsqueeze(0).to(dtype=torch.float32)
    
    # Prepare target to plot
    tar_z           = tar.squeeze(0)    # Remove batch dim,
    if component>3:
        tar_z        = (tar_z[0]**2 +tar_z[1]**2 +tar_z[2]**2).sqrt()
    else:
        tar_z         = tar_z[component]  # Get component channel: z=0, y=1, x=2, p=3
    tar_z_masked    = get_masked_slices(inp.squeeze(0).squeeze(0), tar_z, slice_idx, axis='front') # Put zeros on solid
    
    # Prepare color range
    vmin, vmax      = np.percentile(tar_z_masked.compressed(), [1, 99])
    
    folder = "./Plots/Plot_Front_Comparison"
    if save_mode and not os.path.exists(folder): os.makedirs(folder)

    if save_mode:
        # Save Target
        plt.figure(figsize=(6, 6))
        plt.imshow(tar_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
        plt.axis('off')
        plt.colorbar(orientation='horizontal', fraction=0.046, pad=0.04)
        plt.savefig(f"{folder}/{save_tag}_{sample_idx}_Target.png", dpi=300, bbox_inches='tight')
        plt.close()
    else:
        num_plots = len(models) + 1
        # Increased height from 5 to 6 to fit horizontal colorbars nicely
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 6), constrained_layout=True)
        im0 = axes[0].imshow(tar_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[0].set_title("Target (Front View)")
        axes[0].axis('off')
        plt.colorbar(im0, ax=axes[0], orientation='horizontal', fraction=0.046, pad=0.04)

    for i, (name, model) in enumerate(models.items(), 1):

        model_device = next(model.parameters()).device
        inp = inp.to(device=model_device, dtype=torch.float32)
        
        with torch.no_grad():
            out = model.predict(inp) if hasattr(model, 'predict') else model(inp)
            
        out_z       = out.squeeze(0)          # Remove batch dim
        if component>3:
            out_z        = (out_z[0]**2 +out_z[1]**2 +out_z[2]**2).sqrt()
        else:
            out_z         = out_z[component]  # Get component channel: z=0, y=1, x=2, p=3
            
        o_z_masked  = get_masked_slices(inp.squeeze(0).squeeze(0), out_z, slice_idx, axis='front') # Put zeros on solid
        vmin, vmax      = np.percentile(o_z_masked.compressed(), [1, 99])
        if save_mode:
            plt.figure(figsize=(6, 6))
            plt.imshow(o_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
            plt.axis('off')
            plt.colorbar(orientation='horizontal', fraction=0.046, pad=0.04)
            plt.savefig(f"{folder}/{save_tag}_{sample_idx}_{name.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            vmin, vmax      = np.percentile(o_z_masked.compressed(), [1, 99])
            im = axes[i].imshow(o_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
            axes[i].set_title(f"{name} (Front)")
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], orientation='horizontal', fraction=0.046, pad=0.04)
            
    if not save_mode: plt.show()


def Plot_Side_Comparison(models, datapath, component, sample_idx=0, slice_idx=60, save_mode=False, save_tag=""):
    """Saves Target and Models to 'Plot_Side_Comparison/' folder."""
    
    dataset    = dr.LazyDatasetTorch(h5_path=datapath, 
                                    list_ids=None, 
                                    x_dtype=torch.float32,
                                    y_dtype=torch.float32)
    
    inp, tar    = dataset[sample_idx] # Shape (C,Z,Y,X)
    inp, tar    = inp.unsqueeze(0).to(dtype=torch.float32), tar.unsqueeze(0).to(dtype=torch.float32) # Add channel for prediction
    
    # Prepare target to plot
    tar_z         = tar.squeeze(0)    # Remove batch dim,
    if component>3:
        tar_z        = (tar_z[0]**2 +tar_z[1]**2 +tar_z[2]**2).sqrt()
    else:
        tar_z         = tar_z[component]  # Get component channel: z=0, y=1, x=2, p=3
        
    tar_z_masked    = get_masked_slices(inp.squeeze(0).squeeze(0), tar_z, slice_idx, axis='side') # Put zeros on solid
    
    # Prepare color range
    vmin, vmax      = tar_z_masked.mean()-tar_z_masked.std()*3, tar_z_masked.mean()+tar_z_masked.std()*3
    vmin, vmax      = max(vmin, tar_z_masked.min()), min(vmax, tar_z_masked.max())
    vmin, vmax      = round(vmin,3), round(vmax,3)
    folder = "./Plots/Plot_Side_Comparison"
    if save_mode and not os.path.exists(folder): os.makedirs(folder)

    if save_mode:
        # Save Target
        plt.figure(figsize=(6, 6))
        im_t = plt.imshow(tar_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
        plt.axis('off')
        cbar_t = plt.colorbar(im_t, orientation='horizontal', fraction=0.046, pad=0.04)
        cbar_t.set_ticks(np.linspace(vmin, vmax, 5))
        apply_scientific_colorbar(cbar_t)
        plt.savefig(f"{folder}/{save_tag}_{sample_idx}_Target.png", dpi=300, bbox_inches='tight')
        plt.close()
    else:
        num_plots = len(models) + 1
        # Increased height from 5 to 6
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 6), constrained_layout=True)
        im0 = axes[0].imshow(tar_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[0].axis('off')
        axes[0].set_title("Target (Side)")
        cbar0 = plt.colorbar(im0, ax=axes[0], orientation='horizontal', fraction=0.046, pad=0.04)
        cbar0.set_ticks(np.linspace(vmin, vmax, 5))
        apply_scientific_colorbar(cbar0)

    for i, (name, model) in enumerate(models.items(), 1):

        model_device = next(model.parameters()).device
        inp = inp.to(device=model_device, dtype=torch.float32)
    
        with torch.no_grad():
            out = model.predict(inp) if hasattr(model, 'predict') else model(inp)
        
        out_z       = out.squeeze(0)

        if component>3:
            out_z        = (out_z[0]**2 +out_z[1]**2 +out_z[2]**2).sqrt()
        else:
            out_z         = out_z[component]  # Get component channel: z=0, y=1, x=2, p=3
        
        o_z_masked  = get_masked_slices(inp.squeeze(0).squeeze(0), out_z, slice_idx, axis='side') # Put zeros on solid
        vmin, vmax  = o_z_masked.mean()-o_z_masked.std()*3, o_z_masked.mean()+o_z_masked.std()*3
        vmin, vmax  = max(vmin, o_z_masked.min()), min(vmax, o_z_masked.max())
        vmin, vmax  = round(vmin,3), round(vmax,3)
        
        if save_mode:
            plt.figure(figsize=(6, 6))
            im_m = plt.imshow(o_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
            plt.axis('off')
            cbar_m = plt.colorbar(im_m, orientation='horizontal', fraction=0.046, pad=0.04)
            cbar_m.set_ticks(np.linspace(vmin, vmax, 5))
            apply_scientific_colorbar(cbar_m)
            plt.savefig(f"{folder}/{save_tag}_{sample_idx}_{name.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            im = axes[i].imshow(o_z_masked, cmap='plasma', vmin=vmin, vmax=vmax)
            axes[i].set_title(f"{name} (Side)")
            axes[i].axis('off')
            cbar = plt.colorbar(im, ax=axes[i], orientation='horizontal', fraction=0.046, pad=0.04)
            cbar.set_ticks(np.linspace(vmin, vmax, 5))
            apply_scientific_colorbar(cbar)
            
    if not save_mode: plt.show()

def _shared_symmetric_limits(masked_arrays, percentile=99.0):
    vals = [arr.compressed() for arr in masked_arrays if arr.compressed().size > 0]
    if not vals:
        return -1e-6, 1e-6
    pooled = np.concatenate(vals)
    limit = float(np.percentile(np.abs(pooled), percentile))
    if limit == 0.0:
        limit = 1e-6
    return -limit, limit


def _shared_mean_std_limits(masked_arrays, std_mult=3.0, decimals=3):
    vals = [arr.compressed() for arr in masked_arrays if arr.compressed().size > 0]
    if not vals:
        return 0.0, 1e-6
    pooled = np.concatenate(vals)
    mean = float(pooled.mean())
    std = float(pooled.std())
    vmin = max(mean - std_mult * std, float(pooled.min()))
    vmax = min(mean + std_mult * std, float(pooled.max()))
    vmin, vmax = round(vmin, decimals), round(vmax, decimals)
    if vmin == vmax:
        eps = max(abs(vmin) * 1e-3, 1e-6)
        vmax = vmin + eps
    return vmin, vmax


def Plot_Side_Error(models, datapath, component, sample_idx=0, slice_idx=60, save_mode=False, save_tag=""):
    dataset = dr.LazyDatasetTorch(
        h5_path=datapath,
        list_ids=None,
        x_dtype=torch.float32,
        y_dtype=torch.float32,
    )

    inp, tar = dataset[sample_idx]
    inp, tar = inp.unsqueeze(0).to(dtype=torch.float32), tar.unsqueeze(0).to(dtype=torch.float32)

    tar_z = tar.squeeze(0)
    if component > 3:
        tar_z = (tar_z[0] ** 2 + tar_z[1] ** 2 + tar_z[2] ** 2).sqrt()
    else:
        tar_z = tar_z[component]

    folder = "./Plots/Plot_Side_Error"
    if save_mode and not os.path.exists(folder):
        os.makedirs(folder)

    model_slices = []
    for name, model in models.items():
        model_device = next(model.parameters()).device
        inp_dev = inp.to(device=model_device, dtype=torch.float32)

        with torch.no_grad():
            out = model.predict(inp_dev) if hasattr(model, "predict") else model(inp_dev)

        out_z = out.squeeze(0).cpu()
        if component > 3:
            out_z = (out_z[0] ** 2 + out_z[1] ** 2 + out_z[2] ** 2).sqrt()
        else:
            out_z = out_z[component]

        denom = out_z.abs().mean()
        e = (out_z - tar_z) / (denom if denom > 0 else 1.0)
        e_masked = get_masked_slices(inp.squeeze(0).squeeze(0).cpu(), e, slice_idx, axis="side")
        model_slices.append((name, e_masked))

    # Single shared scale across all models
    vmin, vmax = _shared_symmetric_limits([m for _, m in model_slices], percentile=99.0)

    if save_mode:
        for name, e_masked in model_slices:
            plt.figure(figsize=(6, 6))
            plt.imshow(e_masked, cmap="coolwarm", vmin=vmin, vmax=vmax)
            plt.axis("off")
            plt.colorbar(orientation="horizontal", fraction=0.046, pad=0.04)
            plt.savefig(
                f"{folder}/{save_tag}_{sample_idx}_{name.replace(' ', '_')}_error.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()
    else:
        num_plots = len(model_slices)
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 6), constrained_layout=True)
        if num_plots == 1:
            axes = [axes]
        for ax, (name, e_masked) in zip(axes, model_slices):
            im = ax.imshow(e_masked, cmap="coolwarm", vmin=vmin, vmax=vmax)
            ax.set_title(f"{name} (Error)")
            ax.axis("off")
            plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.04)
        plt.show()


def Plot_Side_Divergence(models, datapath, sample_idx=0, slice_idx=60, save_mode=False, save_tag=""):
    """Saves Target and Models divergence to 'Plot_Side_Divergence/' folder."""
    dataset = dr.LazyDatasetTorch(
        h5_path=datapath,
        list_ids=None,
        x_dtype=torch.float32,
        y_dtype=torch.float32,
    )

    inp, tar = dataset[sample_idx]
    inp, tar = inp.unsqueeze(0).to(dtype=torch.float32), tar.unsqueeze(0).to(dtype=torch.float32)

    tar_z = tar.squeeze(0)
    tar_div = (
        (tar_z[0, 2:, 1:-1, 1:-1] - tar_z[0, :-2, 1:-1, 1:-1]) / 2.0
        + (tar_z[1, 1:-1, 2:, 1:-1] - tar_z[1, 1:-1, :-2, 1:-1]) / 2.0
        + (tar_z[2, 1:-1, 1:-1, 2:] - tar_z[2, 1:-1, 1:-1, :-2]) / 2.0
    )
    tar_div = F.pad(tar_div, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
    tar_z_masked = get_masked_slices(inp.squeeze(0).squeeze(0), tar_div, slice_idx, axis="side")

    t_vmin, t_vmax = _shared_mean_std_limits([tar_z_masked], std_mult=3.0, decimals=3)

    folder = "./Plots/Plot_Side_Divergence"
    if save_mode and not os.path.exists(folder):
        os.makedirs(folder)

    model_slices = []
    for name, model in models.items():
        model_device = next(model.parameters()).device
        inp_dev = inp.to(device=model_device, dtype=torch.float32)

        with torch.no_grad():
            out = model.predict(inp_dev) if hasattr(model, "predict") else model(inp_dev)

        out_z = out.squeeze(0).cpu()
        out_div = (
            (out_z[0, 2:, 1:-1, 1:-1] - out_z[0, :-2, 1:-1, 1:-1]) / 2.0
            + (out_z[1, 1:-1, 2:, 1:-1] - out_z[1, 1:-1, :-2, 1:-1]) / 2.0
            + (out_z[2, 1:-1, 1:-1, 2:] - out_z[2, 1:-1, 1:-1, :-2]) / 2.0
        )
        out_div = F.pad(out_div, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
        o_z_masked = get_masked_slices(inp.squeeze(0).squeeze(0).cpu(), out_div, slice_idx, axis="side")
        model_slices.append((name, o_z_masked))

    # Single shared scale across all models
    m_vmin, m_vmax = _shared_mean_std_limits([m for _, m in model_slices], std_mult=3.0, decimals=3)

    if save_mode:
        plt.figure(figsize=(6, 6))
        im_t = plt.imshow(tar_z_masked, cmap="coolwarm", vmin=t_vmin, vmax=t_vmax)
        plt.axis("off")
        cbar_t = plt.colorbar(im_t, orientation="horizontal", fraction=0.046, pad=0.04)
        cbar_t.set_ticks(np.linspace(t_vmin, t_vmax, 5))
        apply_scientific_colorbar(cbar_t)
        plt.savefig(f"{folder}/{save_tag}_{sample_idx}_Target.png", dpi=300, bbox_inches="tight")
        plt.close()

        for name, o_z_masked in model_slices:
            plt.figure(figsize=(6, 6))
            im_m = plt.imshow(o_z_masked, cmap="coolwarm", vmin=m_vmin, vmax=m_vmax)
            plt.axis("off")
            cbar_m = plt.colorbar(im_m, orientation="horizontal", fraction=0.046, pad=0.04)
            cbar_m.set_ticks(np.linspace(m_vmin, m_vmax, 5))
            apply_scientific_colorbar(cbar_m)
            plt.savefig(f"{folder}/{save_tag}_{sample_idx}_{name.replace(' ', '_')}.png", dpi=300, bbox_inches="tight")
            plt.close()
    else:
        num_plots = len(model_slices) + 1
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 6), constrained_layout=True)
        im0 = axes[0].imshow(tar_z_masked, cmap="coolwarm", vmin=t_vmin, vmax=t_vmax)
        axes[0].axis("off")
        axes[0].set_title("Target (Div)")
        cbar0 = plt.colorbar(im0, ax=axes[0], orientation="horizontal", fraction=0.046, pad=0.04)
        cbar0.set_ticks(np.linspace(t_vmin, t_vmax, 5))
        apply_scientific_colorbar(cbar0)

        for ax, (name, o_z_masked) in zip(axes[1:], model_slices):
            im = ax.imshow(o_z_masked, cmap="coolwarm", vmin=m_vmin, vmax=m_vmax)
            ax.set_title(f"{name} (Div)")
            ax.axis("off")
            cbar = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.04)
            cbar.set_ticks(np.linspace(m_vmin, m_vmax, 5))
            apply_scientific_colorbar(cbar)
        plt.show()


def Plot_Side_Stokes(models, datapath, mu=0.333333, sample_idx=0, slice_idx=60, save_mode=False, save_tag=""):
    """Saves Target and Models stokes residual to 'Plot_Side_Stokes/' folder."""
    dataset = dr.LazyDatasetTorch(
        h5_path=datapath,
        list_ids=None,
        x_dtype=torch.float32,
        y_dtype=torch.float32,
    )

    inp, tar = dataset[sample_idx]
    inp, tar = inp.unsqueeze(0).to(dtype=torch.float32), tar.unsqueeze(0).to(dtype=torch.float32)

    def _stokes_res(field):
        res_z = (field[3, 2:, 1:-1, 1:-1] - field[3, :-2, 1:-1, 1:-1]) / 2.0 - mu * (
            field[0, 2:, 1:-1, 1:-1] - 2.0 * field[0, 1:-1, 1:-1, 1:-1] + field[0, :-2, 1:-1, 1:-1]
            + field[0, 1:-1, 2:, 1:-1] - 2.0 * field[0, 1:-1, 1:-1, 1:-1] + field[0, 1:-1, :-2, 1:-1]
            + field[0, 1:-1, 1:-1, 2:] - 2.0 * field[0, 1:-1, 1:-1, 1:-1] + field[0, 1:-1, 1:-1, :-2]
        )
        res_y = (field[3, 1:-1, 2:, 1:-1] - field[3, 1:-1, :-2, 1:-1]) / 2.0 - mu * (
            field[1, 2:, 1:-1, 1:-1] - 2.0 * field[1, 1:-1, 1:-1, 1:-1] + field[1, :-2, 1:-1, 1:-1]
            + field[1, 1:-1, 2:, 1:-1] - 2.0 * field[1, 1:-1, 1:-1, 1:-1] + field[1, 1:-1, :-2, 1:-1]
            + field[1, 1:-1, 1:-1, 2:] - 2.0 * field[1, 1:-1, 1:-1, 1:-1] + field[1, 1:-1, 1:-1, :-2]
        )
        res_x = (field[3, 1:-1, 1:-1, 2:] - field[3, 1:-1, 1:-1, :-2]) / 2.0 - mu * (
            field[2, 2:, 1:-1, 1:-1] - 2.0 * field[2, 1:-1, 1:-1, 1:-1] + field[2, :-2, 1:-1, 1:-1]
            + field[2, 1:-1, 2:, 1:-1] - 2.0 * field[2, 1:-1, 1:-1, 1:-1] + field[2, 1:-1, :-2, 1:-1]
            + field[2, 1:-1, 1:-1, 2:] - 2.0 * field[2, 1:-1, 1:-1, 1:-1] + field[2, 1:-1, 1:-1, :-2]
        )
        stokes = (res_z.abs() + res_y.abs() + res_x.abs()) / 3.0
        return F.pad(stokes, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)

    tar_z = tar.squeeze(0)
    tar_stokes = _stokes_res(tar_z)
    tar_z_masked = get_masked_slices(inp.squeeze(0).squeeze(0), tar_stokes, slice_idx, axis="side")

    t_vmin, t_vmax = _shared_mean_std_limits([tar_z_masked], std_mult=3.0, decimals=3)

    folder = "./Plots/Plot_Side_Stokes"
    if save_mode and not os.path.exists(folder):
        os.makedirs(folder)

    model_slices = []
    for name, model in models.items():
        model_device = next(model.parameters()).device
        inp_dev = inp.to(device=model_device, dtype=torch.float32)

        with torch.no_grad():
            out = model.predict(inp_dev) if hasattr(model, "predict") else model(inp_dev)

        out_z = out.squeeze(0).cpu()
        out_stokes = _stokes_res(out_z)
        o_z_masked = get_masked_slices(inp.squeeze(0).squeeze(0).cpu(), out_stokes, slice_idx, axis="side")
        model_slices.append((name, o_z_masked))

    # Single shared scale across all models
    m_vmin, m_vmax = _shared_mean_std_limits([m for _, m in model_slices], std_mult=3.0, decimals=3)

    if save_mode:
        plt.figure(figsize=(6, 6))
        im_t = plt.imshow(tar_z_masked, cmap="plasma", vmin=t_vmin, vmax=t_vmax)
        plt.axis("off")
        cbar_t = plt.colorbar(im_t, orientation="horizontal", fraction=0.046, pad=0.04)
        cbar_t.set_ticks(np.linspace(t_vmin, t_vmax, 5))
        apply_scientific_colorbar(cbar_t)
        plt.savefig(f"{folder}/{save_tag}_{sample_idx}_Target.png", dpi=300, bbox_inches="tight")
        plt.close()

        for name, o_z_masked in model_slices:
            plt.figure(figsize=(6, 6))
            im_m = plt.imshow(o_z_masked, cmap="plasma", vmin=m_vmin, vmax=m_vmax)
            plt.axis("off")
            cbar_m = plt.colorbar(im_m, orientation="horizontal", fraction=0.046, pad=0.04)
            cbar_m.set_ticks(np.linspace(m_vmin, m_vmax, 5))
            apply_scientific_colorbar(cbar_m)
            plt.savefig(f"{folder}/{save_tag}_{sample_idx}_{name.replace(' ', '_')}.png", dpi=300, bbox_inches="tight")
            plt.close()
    else:
        num_plots = len(model_slices) + 1
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 6), constrained_layout=True)
        im0 = axes[0].imshow(tar_z_masked, cmap="plasma", vmin=t_vmin, vmax=t_vmax)
        axes[0].axis("off")
        axes[0].set_title("Target (Stokes)")
        cbar0 = plt.colorbar(im0, ax=axes[0], orientation="horizontal", fraction=0.046, pad=0.04)
        cbar0.set_ticks(np.linspace(t_vmin, t_vmax, 5))
        apply_scientific_colorbar(cbar0)

        for ax, (name, o_z_masked) in zip(axes[1:], model_slices):
            im = ax.imshow(o_z_masked, cmap="plasma", vmin=m_vmin, vmax=m_vmax)
            axes_title = f"{name} (Stokes)"
            ax.set_title(axes_title)
            ax.axis("off")
            cbar = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.04)
            cbar.set_ticks(np.linspace(m_vmin, m_vmax, 5))
            apply_scientific_colorbar(cbar)
        plt.show()
#######################################################
#************ MAIN:                        ***********#
#######################################################

z_direction_only    = True
device              = 2 #'cpu'
batch_size          = 4
save_mode           = True
sample_idexes       = [0,1,2,3,4]#22, 5, 10, 30]
datasets = {
    # ID
    "Spherical Grains":     "../NN_Datasets/Valid_SphGrain_SAug_DNorm.h5", #68
}
shape               = (120,120,120)


#datasets = {
#    "Ketton 256³":          "../NN_Datasets_LBPM_SpeedUp/Test_ImpCol_Ketton_256_256_256_SAug_DNorm.h5",
#    }
#shape               = (256,256,256)

component           = 5 # Compared component
 

# DEFINE MODELS
models_dict          = {}
print("Initializing Neural Network Models...")

# Just submodels
"""
danny_model = Extended_DannyKo() 
model_full_z_name = "./Trained_Models/NN_Trainning_26_August_2026_03-45PM_Job27376/model_LowerValidationLoss.pth"
model_full_x_name = "./Trained_Models/NN_Trainning_26_August_2026_06-21PM_Job27380/model_LowerValidationLoss.pth"
model_full_p_name = "./Trained_Models/NN_Trainning_26_August_2026_03-47PM_Job27377/model_LowerValidationLoss.pth"

model = SubModels_Composition( 
   main_model=danny_model,  
   z_name=model_full_z_name, 
   x_name=model_full_x_name,  
   p_name=model_full_p_name,  
   device=device,  
   is_eval=True 
) 

model = model.to(device)
models_dict["Ko et al (Composition)"] = model
"""

# Model with residual 
"""
model = Modified_DannyKo() 

model_full_z_name = "./Trained_Models/NN_Trainning_26_August_2026_03-45PM_Job27376/model_LowerValidationLoss.pth"
model_full_x_name = "./Trained_Models/NN_Trainning_26_August_2026_06-21PM_Job27380/model_LowerValidationLoss.pth"
model_full_p_name = "./Trained_Models/NN_Trainning_26_August_2026_03-47PM_Job27377/model_LowerValidationLoss.pth"
model_ref_name = "../NN_Results/NN_Trainning_2_December_2026_11-11AM_Joblocal/model_LowerValidationLoss.pth"

# Loading pre-trained sub-models
model.z_model.load_state_dict(torch.load(model_full_z_name, map_location=torch.device(device), weights_only=True))
model.x_model.load_state_dict(torch.load(model_full_x_name, map_location=torch.device(device), weights_only=True))
model.p_model.load_state_dict(torch.load(model_full_p_name, map_location=torch.device(device), weights_only=True))
model.load_state_dict(torch.load(model_ref_name, map_location=torch.device(device), weights_only=True))

model.eval()
model.z_model.eval()
model.x_model.eval()
model.y_model.eval()
model.p_model.eval()

model = model.to(device)
models_dict["Ko et al (Residual)"] = model
"""


# My PINN model
#"""
model = MY_PIMODEL() 

model_full_z_name = "./Trained_Models/NN_Trainning_26_August_2026_03-45PM_Job27376/model_LowerValidationLoss.pth"
model_full_x_name = "./Trained_Models/NN_Trainning_26_August_2026_06-21PM_Job27380/model_LowerValidationLoss.pth"
model_full_p_name = "./Trained_Models/NN_Trainning_26_August_2026_03-47PM_Job27377/model_LowerValidationLoss.pth"
model_ref_name = "../NN_Results/NN_Trainning_3_December_2026_10-42AM_Joblocal/model_LowerValidationLoss.pth"

# Loading pre-trained sub-models
model.z_model.load_state_dict(torch.load(model_full_z_name, map_location=torch.device(device), weights_only=True))
model.x_model.load_state_dict(torch.load(model_full_x_name, map_location=torch.device(device), weights_only=True))
model.p_model.load_state_dict(torch.load(model_full_p_name, map_location=torch.device(device), weights_only=True))
model.load_state_dict(torch.load(model_ref_name, map_location=torch.device(device), weights_only=True))

model.eval()
model.z_model.eval()
model.x_model.eval()
model.y_model.eval()
model.p_model.eval()

model = model.to(device)
models_dict["My Model"] = model
#"""

# My PINN model2
model = MY_PIMODEL_2() 

model_full_z_name = "./Trained_Models/NN_Trainning_26_August_2026_03-45PM_Job27376/model_LowerValidationLoss.pth"
model_full_x_name = "./Trained_Models/NN_Trainning_26_August_2026_06-21PM_Job27380/model_LowerValidationLoss.pth"
model_full_p_name = "./Trained_Models/NN_Trainning_26_August_2026_03-47PM_Job27377/model_LowerValidationLoss.pth"
model_ref_name = "../NN_Results/NN_Trainning_3_December_2026_10-40PM_Joblocal_2/model_LowerValidationLoss.pth"

# Loading pre-trained sub-models
model.z_model.load_state_dict(torch.load(model_full_z_name, map_location=torch.device(device), weights_only=True))
model.x_model.load_state_dict(torch.load(model_full_x_name, map_location=torch.device(device), weights_only=True))
model.p_model.load_state_dict(torch.load(model_full_p_name, map_location=torch.device(device), weights_only=True))
model.load_state_dict(torch.load(model_ref_name, map_location=torch.device(device), weights_only=True))

model.eval()
model.z_model.eval()
model.x_model.eval()
model.y_model.eval()
model.p_model.eval()

model = model.to(device)
models_dict["My Model2"] = model

#"""
# Danny Ko original model (with pressure included as input)
model = Extended_DannyKo() 

model_full_z_name = "./Trained_Models/NN_Trainning_26_August_2026_03-45PM_Job27376/model_LowerValidationLoss.pth"
model_full_x_name = "./Trained_Models/NN_Trainning_26_August_2026_06-21PM_Job27380/model_LowerValidationLoss.pth"
model_full_p_name = "./Trained_Models/NN_Trainning_26_August_2026_03-47PM_Job27377/model_LowerValidationLoss.pth"
model_ref_name = "../NN_Results/NN_Trainning_2_December_2026_11-08AM_1/model_LowerValidationLoss.pth"

# Loading pre-trained sub-models
model.z_model.load_state_dict(torch.load(model_full_z_name, map_location=torch.device(device), weights_only=True))
model.x_model.load_state_dict(torch.load(model_full_x_name, map_location=torch.device(device), weights_only=True))
model.p_model.load_state_dict(torch.load(model_full_p_name, map_location=torch.device(device), weights_only=True))
model.load_state_dict(torch.load(model_ref_name, map_location=torch.device(device), weights_only=True))


model = model.to(device)
models_dict["Ko et al (Original)"] = model
#"""

# --- Execution Block ---

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "font.size": 30,          # Default font size
    "axes.titlesize": 18,     # Plot titles
    "axes.labelsize": 20,     # Axis labels
    "xtick.labelsize": 20,    # X-axis tick labels
    "ytick.labelsize": 22,    # Y-axis tick labels
    "legend.fontsize": 14,    # Legend
    "figure.titlesize": 20,   # Figure title

    "axes.linewidth": 1.0,
})

for dataname, datapath in datasets.items():
    for sample_idx in sample_idexes:
        #Plot_Front_Comparison(models_dict, datapath, component, sample_idx= sample_idx, slice_idx=shape[0]//2, save_mode=save_mode, save_tag = save_tag)
        Plot_Side_Comparison (models_dict, datapath, component, sample_idx= sample_idx, slice_idx=shape[2]//2, save_mode=save_mode, save_tag=dataname)
        #Plot_Side_Error(models_dict, datapath, component, sample_idx= sample_idx, slice_idx=shape[2]//2, save_mode=save_mode, save_tag=dataname)
        Plot_Side_Divergence(models_dict, datapath, sample_idx=sample_idx, slice_idx=shape[2]//2, save_mode=save_mode, save_tag=dataname)
        Plot_Side_Stokes(models_dict, datapath, mu=0.333333, sample_idx=sample_idx, slice_idx=shape[2]//2, save_mode=save_mode, save_tag=dataname)
        