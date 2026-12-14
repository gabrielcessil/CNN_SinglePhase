import torch.nn as nn
import json
import torch
import os
import sys
import numpy as np
import argparse
from   torch.utils.data import DataLoader

from Utilities import loss_functions as lf
from Utilities import nn_trainner as nnt
from Utilities import model_handler as mh
from Utilities import dataset_reader as dr
from Utilities import velocity_usage as vu

from Architectures.Models import SubModels_Composition
from Architectures.Unet   import Extended_DannyKo
#######################################################
#******************** MODEL **************************#
#######################################################
device = 4#"cpu"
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



#######################################################
#************ TRACKED LOSS FUNCTIONS:      ***********#
#######################################################

loss_functions  = {
    # Perfomance analysis Loss Functions:   "Thresholded" = True, to evaluate in final prediction mode
    "Divergent":                      {"obj":  lf.Divergent_inVoid(),                          "Thresholded": True,   "Rescaled": True}, 
    "Stokes":                         {"obj":  lf.Stokes_inVoid(fun_denorm=vu.tensor_denorm),  "Thresholded": True,   "Rescaled": True},
    "MSE":                            {"obj":  lf.MSE_Velocity(),                              "Thresholded": True,   "Rescaled": False}, 
    "Bias Error (void)":              {"obj":  lf.MeanBiasError_inVoid(),                      "Thresholded": True,   "Rescaled": True},
    "Pearson Correlation (void)":     {"obj":  lf.PearsonCorr_inVoid(),                        "Thresholded": True,   "Rescaled": True},
}



#######################################################
#************ LOADING DATA          ******************#
#######################################################
print("Loading Training Data ... ")


NN_dataset_folder  =  "../NN_Datasets/"
dataset_train_name = [
                        "Train_SphGrain_SAug_DNorm.h5",
                        "Train_SphPore_SAug_DNorm.h5"
                      ]
dataset_valid_name = [
                        "Valid_SphGrain_SAug_DNorm.h5",
                        "Valid_SphPore_SAug_DNorm.h5"
                      ]

train_fraction = 0.01
valid_fraction = 0.1
train_range = None
valid_range = None
batch_size = 12
# Prepares dataset names for MultiLazy class (that receives a list of '.h5' files)
if isinstance(dataset_train_name, list):
    dataset_train_full_name = [os.path.join(NN_dataset_folder, item) for item in dataset_train_name]
    train_ds                = dr.MultiLazyDatasetTorch(h5_paths = dataset_train_full_name,
                                                       x_dtype = torch.float32,
                                                       y_dtype = torch.float32,
                                                       fraction= train_fraction)
    if train_range is not None: raise Exception("Setting the index interval is not possible if a list of datasets is provided.")

# Prepares dataset name for single Lazy class (that receives one '.h5' file)
else:
    dataset_train_full_name = os.path.join(NN_dataset_folder, dataset_train_name)
    t_list_ids              = None if train_range is None else np.arange(train_range[0],train_range[1])
    train_ds                = dr.LazyDatasetTorch(h5_path  = dataset_train_full_name,
                                                  list_ids = t_list_ids,
                                                  x_dtype  = torch.float32,
                                                  y_dtype  = torch.float32,
                                                  fraction= train_fraction)
print(f"  - {len(train_ds)} samples considered.")


print("Loading Validation Data ... ")
# Prepares dataset names for MultiLazy class (that receives a list of '.h5' files)
if isinstance(dataset_valid_name, list):
    dataset_valid_full_name = [os.path.join(NN_dataset_folder, item) for item in dataset_valid_name]
    valid_ds                = dr.MultiLazyDatasetTorch(h5_paths = dataset_valid_full_name,
                                                       x_dtype = torch.float32,
                                                       y_dtype = torch.float32,
                                                       fraction= valid_fraction)
    if valid_range is not None: raise Exception("Setting the index interval is not possible if a list of datasets is provided.")
    
# Prepares dataset name for single Lazy class (that receives one '.h5' file)
else:
    dataset_valid_full_name = os.path.join(NN_dataset_folder, dataset_valid_name)
    v_list_ids              = None if valid_range is None else np.arange(valid_range[0],valid_range[1]), 
    valid_ds                = dr.LazyDatasetTorch(h5_path = dataset_valid_full_name, 
                                                  list_ids= v_list_ids,
                                                  x_dtype = torch.float32,
                                                  y_dtype = torch.float32,
                                                  fraction= valid_fraction)
print(f"  - {len(valid_ds)} samples considered.")


train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=True)



#######################################################
#************ EVALUATING PREDICTIONS   ***************#
#######################################################

# Get learning metrics for initial model
print(f"\nExecuting pre-train")
train_avg_loss, valid_avg_loss = nnt.validate_one_epoch_rescaled(
                                      model         = model, 
                                      train_loader  = train_loader,
                                      valid_loader  = valid_loader,
                                      loss_functions= loss_functions,
                                      device        = device,
                                      dtype         = torch.float32
                                )

nnt.print_metrics(train_avg_loss, valid_avg_loss)




#######################################################
#************ EVALUATING SIMULATION    ***************#
#######################################################

def evaluate_target_residuals(loader, device, dtype=torch.float32):

    div_metric = lf.Divergent_inVoid()
    stokes_metric = lf.Stokes_inVoid(
        fun_denorm=vu.tensor_denorm,
        mu=1/3
    )

    div_values = []
    stokes_values = []

    with torch.no_grad():

        for batch_inputs, batch_targets in loader:

            batch_inputs = batch_inputs.to(device=device, dtype=dtype)
            batch_targets = batch_targets.to(device=device, dtype=dtype)

            # Evaluate the reference solution against itself
            div = div_metric(
                batch_targets,
                batch_targets,
                batch_inputs
            )

            stokes = stokes_metric(
                batch_targets,
                batch_targets,
                batch_inputs
            )

            div_values.append(div.item())
            stokes_values.append(stokes.item())

    return {
        "Divergence (target)": np.mean(div_values),
        "Stokes (target)": np.mean(stokes_values)
    }


train_target_residuals = evaluate_target_residuals(
    train_loader, device
)

valid_target_residuals = evaluate_target_residuals(
    valid_loader, device
)

print("\nTarget residuals:")
max_len = max(len(k) for k in train_target_residuals.keys()) + 2

print(f"{'Metric':<{max_len}} {'Train':<10} | {'Valid':<10}")
print("-" * (max_len + 25))

for metric in train_target_residuals:
    train_value = train_target_residuals[metric]
    valid_value = valid_target_residuals[metric]

    print(f"{metric:<{max_len}} {train_value:<10.6f} | {valid_value:<10.6f}")