
from monai.networks.nets import UNet
from monai.networks.layers import Norm
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.config import print_config
import torch

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from monai.transforms import (
    AsDiscreted,
    CastToTyped,
    ClassesToIndicesd,
    Compose,
    ConcatItemsd,
    CopyItemsd,
    CropForegroundd,
    DataStatsd,
    DeleteItemsd,
    EnsureTyped,
    Identityd,
    Invertd,
    Lambdad,
    LoadImaged,
    ScaleIntensityRanged,
    Spacingd,
    AsDiscrete,
    SpatialPadd,
    ToDeviced,
)
from monai.apps.auto3dseg.transforms import EnsureSameShaped
import numpy as np
import logging
import sys
import glob

print_config()
if torch.cuda.is_available():
    print("GPU is available.")
else:
    print("GPU is not available.")

def sigmoid_func(x):
    return torch.sigmoid(x)

def main():
    logging.basicConfig(filename=r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\intervertebral_foramen"+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    root_dir=r"E:\Task004_intervertebral_foramen"
    print(root_dir)
  
    test_images=[]
    test_labels =[]
    paths=glob.glob(r"E:\Task004_intervertebral_foramen_test\img\**.gz")
    for path in paths:
        test_images.append(path)
        test_labels.append(path.replace("img","lab"))
    test_files = [{"image": image_name, "label": label_name} for image_name, label_name in zip(test_images, test_labels)]
    roi=[120, 120, 80]
    pixdim= [0.5, 0.5, 0.625]
    test_transforms = Compose(
    [
        LoadImaged(keys=["image", "label"], ensure_channel_first=True, dtype=None, allow_missing_keys=True, image_only=True),
        EnsureTyped(keys=["image", "label"], data_type="tensor", dtype=torch.float, allow_missing_keys=True),
        EnsureSameShaped(keys="label", source_key="image", allow_missing_keys=True, warn=False),
        
        CropForegroundd(keys=["image", "label"], source_key="image", allow_missing_keys=True, margin=10, allow_smaller=True),
        Spacingd(
                    keys=["image", "label"],
                    pixdim=pixdim,
                    mode=['bilinear', 'nearest'],
                    dtype=torch.float,
                    min_pixdim=np.array(pixdim) * 0.75,
                    max_pixdim=np.array(pixdim) * 1.25,
                    allow_missing_keys=True,
                ),
        ScaleIntensityRanged(keys="image", a_min=-150, a_max=250, b_min=-1, b_max=1, clip=False),
        Lambdad(keys="image", func=sigmoid_func),
        CastToTyped(keys="label", dtype=torch.uint8, allow_missing_keys=True),
            ]
    )

    test_ds = CacheDataset(data=test_files, transform=test_transforms, cache_rate=0.1, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=1, num_workers=4)

    print("test len:{}".format(len(test_loader)))

    device = torch.device("cuda:0")
    model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    norm=Norm.BATCH,
    ).to(device)
    model.load_state_dict(torch.load(r"E:\baiduwangpan\tutorials-main\tutorials-main\3d_segmentation\intervertebral_foramen\best_metric_model.pth"))
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=2)])
    post_label = Compose([AsDiscrete(to_onehot=2)])

    model.eval()
    with torch.no_grad():
        for test_data in test_loader:
            test_inputs, test_labels = (
                test_data["image"].to(device),
                test_data["label"].to(device),
            )
            roi_size = roi
            sw_batch_size = 4
            test_outputs = sliding_window_inference(test_inputs, roi_size, sw_batch_size, model)
            test_outputs = [post_pred(i) for i in decollate_batch(test_outputs)]
            test_labels = [post_label(i) for i in decollate_batch(test_labels)]
            dice_metric(y_pred=test_outputs, y=test_labels)

        metric = dice_metric.aggregate().item()
        print("Metric on original image spacing: ", metric)
        dice_metric.reset()

              


if __name__ == '__main__':
    main()


