import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable

import numpy as np
import pdb, os, argparse
from datetime import datetime

from model.LPMFCNet_models import LPMFCNet_MOB
from data import get_loader
from utils import clip_gradient, adjust_lr

import pytorch_iou
# import pytorch_fm

from thop import profile
from thop import clever_format

from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('./LPMFCNet-logs')
from evaluation import metric as M
from data import test_dataset

torch.cuda.set_device(-1)
parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, default=50, help='epoch number')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--batchsize', type=int, default=8, help='training batch size')
parser.add_argument('--trainsize', type=int, default=256, help='training dataset size')
parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
parser.add_argument('--decay_epoch', type=int, default=30, help='every n epochs decay learning rate')
parser.add_argument('--testsize', type=int, default=256, help='testing size')
opt = parser.parse_args()

print('Learning Rate: {}'.format(opt.lr))
# build models
model = LPMFCNet_MOB()

model.cuda()
params = model.parameters()
optimizer = torch.optim.Adam(params, opt.lr)
# 改
image_root = './dataset/ORSSD/train/image/'
gt_root = './dataset/ORSSD/train/gt/'

# image_root = './dataset/EORSSD/train/image/'
# gt_root = './dataset/EORSSD/train/gt/'
# edge_root = './dataset/EORSSD/train/edge/'

# image_root = './dataset/ors-4199/train/image/'
# gt_root = './dataset/ors-4199/train/gt/'
# edge_root = './dataset/ors-4199/train/edge/'

# image_root = './dataset/RSISOD/train/image/'
# gt_root = './dataset/RSISOD/train/gt/'
# edge_root = './dataset/RSISOD/train/edge/'

train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize)
total_step = len(train_loader)

CE = torch.nn.BCEWithLogitsLoss()
IOU = pytorch_iou.IOU(size_average=True)
# floss = pytorch_fm.FLoss()


def train(train_loader, model, optimizer, epoch):
    model.train()
    total_loss = 0
    for i, pack in enumerate(train_loader, start=1):
        optimizer.zero_grad()
        images, gts = pack
        images = Variable(images)
        gts = Variable(gts)
        images = images.cuda()
        gts = gts.cuda()

        # 打印参数
        flops, params = profile(model, inputs=(images,))
        # print(flops, params)
        macs, params = clever_format([flops, params], "%.3f")
        print(macs, params)

        s1, s2, s3, s1_sig, s2_sig, s3_sig = model(images)
        # bce+iou+fmloss
        loss1 = CE(s1, gts) + IOU(s1_sig, gts)
        loss2 = CE(s2, gts) + IOU(s2_sig, gts)
        loss3 = CE(s3, gts) + IOU(s3_sig, gts)

        loss = loss1 + loss2 + loss3

        loss.backward()

        clip_gradient(optimizer, opt.clip)
        optimizer.step()

        if i % 20 == 0 or i == total_step:
            print(
                '{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Learning Rate: {}, Loss: {:.4f}, Loss1: {:.4f}, Loss2: {:.4f}'.
                format(datetime.now(), epoch, opt.epoch, i, total_step,
                       opt.lr * opt.decay_rate ** (epoch // opt.decay_epoch), loss.data, loss1.data,
                       loss2.data))
        total_loss += loss.item()
    # ORSSD
    writer.add_scalar('Loss/train', total_loss / 600, epoch)
    print('第{}个epoch的loss: {:.4f}'.format(epoch, total_loss / 600))

    # EORSSD
    # writer.add_scalar('Loss/train', total_loss / 1400, epoch)
    # print('第{}个epoch的loss: {:.4f}'.format(epoch, total_loss/1400))

    # ors-4199
    # writer.add_scalar('Loss/train', total_loss / 2000, epoch)
    # print('第{}个epoch的loss: {:.4f}'.format(epoch, total_loss / 2000))

    save_path = 'models/LPMFCNet_MOB/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), save_path + 'LPMFCNet_MOB.pth' + '.%d' % epoch)
    print("在第{}个epoch测试和评估模型".format(epoch))
    # 将模型切换到评估模式
    model.eval()

    # 初始化S-measure评估指标
    Sm_fun = M.Smeasure()

    # 测试数据集配置
    test_image_root = './dataset/ORSSD/test/image/'
    test_gt_root = './dataset/ORSSD/test/gt/'

    # test_image_root = './dataset/EORSSD/test/image/'
    # test_gt_root = './dataset/EORSSD/test/gt/'

    # test_image_root = './dataset/ors-4199/test/image/'
    # test_gt_root = './dataset/ors-4199/test/gt/'

    # test_image_root = './dataset/RSISOD/test/image/'
    # test_gt_root = './dataset/RSISOD/test/gt/'

    test_loader = test_dataset(test_image_root, test_gt_root, opt.testsize)

    # 遍历测试数据集
    for i in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        # gt /= (gt.max() + 1e-8)
        gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-8)
        image = image.cuda()

        # 执行推理
        with torch.no_grad():
            res, _, _, _, _, _ = model(image)

        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        # 更新S-measure指标
        Sm_fun.step(pred=res, gt=gt)

    # 计算并记录S-measure
    sm = Sm_fun.get_results()['sm']
    print('第{}个epoch的S-measure: {:.4f}'.format(epoch, sm))
    writer.add_scalar('Sm/train', sm, epoch)




print("Let's go!")

if __name__ == '__main__':
    for epoch in range(1, opt.epoch):
        adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        train(train_loader, model, optimizer, epoch)
