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
    test_images0=glob.glob(r"E:\Task003_dongjingmailou\test\imgs\**.nii.gz")
    test_labels=[]
    test_images=[]
    for t_img in test_images0:
        lab=int(t_img.split("\\")[-1].split(".")[0].split("_")[-1])
        if lab==100:
            la=1                 
            test_labels.append(la)
            test_images.append(t_img)
        else:
            la=0
            test_images.append(t_img)
            test_labels.append(la)

    test_labels = torch.nn.functional.one_hot(torch.as_tensor(test_labels)).float()

    test_transforms = Compose([ScaleIntensity(), EnsureChannelFirst(), Resize((64, 64, 64))],Orientation(axcodes="LPS"))

    # create a validation data loader
    test_ds = ImageDataset(image_files=test_images, labels=test_labels, transform=test_transforms)
    test_loader = DataLoader(test_ds, batch_size=1, num_workers=2, pin_memory=pin_memory)
    print("test:",len(test_loader))

    # Create DenseNet121, CrossEntropyLoss and Adam optimizer
    model = monai.networks.nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=2).to(device)

    model.load_state_dict(torch.load(r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\classfication\best_metric_model_classification3d.pth"))
    model.eval()

    metric_values = []
    
    pred_list=[]
    pred_pr_list=[]
    label_list=[]
    
    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import f1_score
    for test_data in tqdm(test_loader):
        test_images, test_labels = test_data[0].to(device), test_data[1].to(device)
        with torch.no_grad():
            test_outputs = model(test_images)
            pred_pr=np.array(F.softmax(test_outputs, dim=1).cpu())
            pred=np.array(test_outputs.argmax(dim=1).cpu())
            label= np.array(test_labels.argmax(dim=1).cpu())
            for j in range(len(pred)):
                pred_list.append(pred[j])
            for j in range(len(pred_pr)):
                pred_pr_list.append(pred_pr[j][1])
                label_list.append(label[j])
            value = torch.eq(test_outputs.argmax(dim=1), test_labels.argmax(dim=1))
            metric_count += len(value)
            num_correct += value.sum().item()
        
    
    
    auc = metrics.roc_auc_score(label_list, pred_pr_list)
    metric=auc
    metric_values.append(metric)

    f1 = f1_score(label_list, pred_list)

if __name__ == '__main__':
    main()

