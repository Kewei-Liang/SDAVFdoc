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
    train_images0=glob.glob(r"E:\Task003_dongjingmailou\train\imgs\**.nii.gz")
    val_images0=glob.glob(r"E:\Task003_dongjingmailou\val\imgs\**.nii.gz")
    train_labels=[]
    train_images=[]
    val_labels=[]
    val_images=[]
    for t_img in train_images0:
        lab=int(t_img.split("\\")[-1].split(".")[0].split("_")[-1])
        if lab==100:
            la=1                 
            train_labels.append(la)
            train_images.append(t_img)
        else:
            la=0
            train_images.append(t_img)
            train_labels.append(la)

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

    train_labels = torch.nn.functional.one_hot(torch.as_tensor(train_labels)).float()
    val_labels = torch.nn.functional.one_hot(torch.as_tensor(val_labels)).float()

    # Define transforms
    train_transforms = Compose([ScaleIntensity(), EnsureChannelFirst(), Resize((64,64, 64)),Orientation(axcodes="LPS"),RandRotate(range_x=np.pi / 12, prob=0.5, keep_size=True),RandFlip(spatial_axis=[0,1,2], prob=0.5),RandZoom(min_zoom=0.9, max_zoom=1, prob=0.5),])
    val_transforms = Compose([ScaleIntensity(), EnsureChannelFirst(), Resize((64, 64, 64)),Orientation(axcodes="LPS")])

    # create a training data loader
    train_ds = ImageDataset(image_files=train_images, labels=train_labels, transform=train_transforms)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=pin_memory)
    print("train:",len(train_loader))

    # create a validation data loader
    val_ds = ImageDataset(image_files=val_images, labels=val_labels, transform=val_transforms)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=2, pin_memory=pin_memory)
    print("test:",len(val_loader))

    # Create DenseNet121, CrossEntropyLoss and Adam optimizer
    model = monai.networks.nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=2).to(device)

    loss_function = torch.nn.CrossEntropyLoss()
    # loss_function = torch.nn.BCEWithLogitsLoss()  # also works with this data
    max_epochs = 100

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)    
    lr_scheduler = WarmupCosineSchedule(
                optimizer=optimizer, warmup_steps=3, warmup_multiplier=0.1, t_total=max_epochs
            )

    val_interval = 1               
    best_metric = -1
    best_metric_epoch = -1
    epoch_loss_values = []
    metric_values = []
    
    loss_list=[]
    epoch_list=[]
    for epoch in range(max_epochs):
        logging.info('lr = {}'.format(lr_scheduler.get_lr()))     
        logging.info(f"epoch {epoch + 1}/{max_epochs}")
        model.train()
        epoch_loss = 0
        step = 0

        for batch_data in tqdm(train_loader):
            step += 1
            inputs, labels= batch_data[0].to(device), batch_data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            epoch_loss += loss.item()
            epoch_len = len(train_ds) // train_loader.batch_size
           

        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        logging.info(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
        epoch_list.append(epoch+1)
        loss_list.append(epoch_loss)
        # 设置图表的大小
        pred_list=[]
        pred_pr_list=[]
        label_list=[]

        from sklearn.metrics import confusion_matrix
        from sklearn.metrics import f1_score

        if (epoch + 1) % val_interval == 0:
            model.eval()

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
            # print("f1",f1)
            logging.info(f"Current epoch: {epoch+1} current f1-score : {f1:.4f} ")

            C2 = confusion_matrix(label_list,pred_list)
            # print(C2)
            logging.info(f"Current epoch: {epoch+1} current confusion : {C2} ")

        
            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\classfication\best_metric_model_classification3d.pth")
                logging.info("saved new best metric model")

            logging.info(f"Current epoch: {epoch+1} current AUC : {metric:.4f} ")
            logging.info(f"Best AUC: {best_metric:.4f} at epoch {best_metric_epoch}")

    print(f"Training completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    
    # writer.close()

if __name__ == '__main__':
    main()

