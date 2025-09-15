from monai.utils import first, set_determinism
import logging
import os
import sys
import torch
import numpy as np
import monai
from monai.config import print_config
from monai.data import DataLoader, ImageDataset
from sklearn import metrics
from monai.transforms import (
    Activations,
    EnsureChannelFirst,
    AsDiscrete,
    Compose,
    Resize,
    Orientation,
    RandFlip,
    RandRotate,
    RandZoom,
    ScaleIntensity,
)
from tqdm import tqdm
from monai.optimizers.lr_scheduler import WarmupCosineSchedule
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
pin_memory = torch.cuda.is_available()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch.nn.functional as F
set_determinism(seed=1)
import glob

def main():
    logging.basicConfig(filename=r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\classfication\log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    print_config()
   
    val_images0=glob.glob(r"E:\Task003_dongjingmailou\val\imgs\**.nii.gz")
    
    val_labels=[]
    val_images=[]
    

    for t_img in val_images0:
        lab=int(t_img.split("\\")[-1].split(".")[0].split("_")[-1])
        if lab==100:
            la=1                 
            val_labels.append(la)
            val_images.append(t_img)
        else:
            la=0
            val_images.append(t_img)
            val_labels.append(la)

    val_labels = torch.nn.functional.one_hot(torch.as_tensor(val_labels)).float()

    val_transforms = Compose([ScaleIntensity(), EnsureChannelFirst(), Resize((64, 64, 64)),Orientation(axcodes="LPS")])
    # create a validation data loader
    val_ds = ImageDataset(image_files=val_images, labels=val_labels, transform=val_transforms)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=2, pin_memory=pin_memory)
    print("test:",len(val_loader))

    # Create DenseNet121, CrossEntropyLoss and Adam optimizer
    model = monai.networks.nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=2).to(device)
    model.load_state_dict(torch.load(r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\classfication\best_metric_model_classification3d.pth"))
    metric_values = []

    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import f1_score
    model.eval()

    pred_list=[]
    pred_pr_list=[]
    label_list=[]
    
    num_correct = 0.0
    metric_count = 0
    
    for val_data in tqdm(val_loader):
        val_images, val_labels = val_data[0].to(device), val_data[1].to(device)
        with torch.no_grad():
            val_outputs = model(val_images)
            pred_pr=np.array(F.softmax(val_outputs, dim=1).cpu())
            pred=np.array(val_outputs.argmax(dim=1).cpu())
            label= np.array(val_labels.argmax(dim=1).cpu())
            for j in range(len(pred)):
                pred_list.append(pred[j])
            for j in range(len(pred_pr)):
                pred_pr_list.append(pred_pr[j][1])
                label_list.append(label[j])
            value = torch.eq(val_outputs.argmax(dim=1), val_labels.argmax(dim=1))
            metric_count += len(value)
            num_correct += value.sum().item()
        
    
    
    auc = metrics.roc_auc_score(label_list, pred_pr_list)
    metric=auc
    metric_values.append(metric)

    f1 = f1_score(label_list, pred_list)

    C2 = confusion_matrix(label_list,pred_list)

 

if __name__ == '__main__':
    main()

