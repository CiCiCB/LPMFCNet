import torch
import torch.nn.functional as F

import numpy as np
import pdb, os, argparse
from scipy import misc
import time

from model.LPMFCNet_models import LPMFCNet_MOB
from data import test_dataset
#改
import imageio
import cv2
import matplotlib.pyplot as plt

torch.cuda.set_device(0)
parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256, help='testing size')
opt = parser.parse_args()

#改
dataset_path = './dataset/ORSSD/test/'
# dataset_path = './dataset/EORSSD/test/'
# dataset_path = './dataset/ors-4199/test/'
# dataset_path = './dataset/RSISOD/test/'

model = LPMFCNet_MOB()
model.load_state_dict(torch.load('./models/MCCNet_VGG/MCCNet_VGG.pth.22'))

model.cuda()
model.eval()


test_datasets = ['ORSSD']
# test_datasets = ['EORSSD']
# test_datasets = ['ors-4199']
# test_datasets = ['RSISOD']

def hook_function(module, input, output):
    # 假设我们只对第一个输出感兴趣
    if isinstance(output, tuple):
        output = output[0]
    #matplotlib
    # output = torch.sum(output, dim=1, keepdim=True)
    # feature_map = torch.mean(output, dim=1,keepdim=True)
    # feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
    # feature_map_np = feature_map.squeeze().cpu().detach().numpy()
    # feature_map_colored = plt.get_cmap('jet')(feature_map_np)
    # feature_map_colored = (feature_map_colored[:, :, :3] * 255).astype(np.uint8)
    # imageio.imsave(save_path_fea+ 'feature_' + name, feature_map_colored)

    #opencv
    # output = torch.sum(output, dim=1, keepdim=True)
    output = torch.mean(output, dim=1,keepdim=True)
    output = output.squeeze().cpu().detach().numpy()
    mi_d = np.min(output)
    ma_d = np.max(output)
    depth = (output - mi_d) / (ma_d - mi_d + 1e-8)  # 归一化
    depth = (255 * depth).astype(np.uint8)  # 映射到0~255
    depth_img = cv2.applyColorMap(depth, cv2.COLORMAP_JET)  # 转换为伪彩色图
    cv2.imwrite(save_path_fea + 'feature_' + name, depth_img)

for dataset in test_datasets:
    save_path = './results/VGG/' + dataset + '/'
    save_path_fea = './results/VGG/' + dataset + '_fea' + '/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path_fea):
        os.makedirs(save_path_fea)
    #改
    image_root = dataset_path +  '/image/'
    print(dataset)
    gt_root = dataset_path +  '/gt/'
    test_loader = test_dataset(image_root, gt_root, opt.testsize)
    time_sum = 0
    for i in range(test_loader.size):
        selected_layer = model.nl_l.ca22
        hook = selected_layer.register_forward_hook(hook_function)
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()
        time_start = time.time()
        res, s2, s3, s1_sig, s2_sig, s3_sig = model(image)
        time_end = time.time()
        time_sum = time_sum+(time_end-time_start)
        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        #改
        res = (res * 255).astype(np.uint8)
        imageio.imsave(save_path+name, res)
        if i == test_loader.size-1:
            print('Running time {:.5f}'.format(time_sum/test_loader.size))
            print('Average speed: {:.4f} fps'.format(test_loader.size/time_sum))
hook.remove()