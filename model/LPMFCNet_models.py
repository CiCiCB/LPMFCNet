import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

from .mobilenet_V3 import mobilenetv3_large, mobilenetv3_small
from torch.nn.parameter import Parameter
import math



class convbnrelu(nn.Module):
    def __init__(self, in_channel, out_channel, k=3, s=1, p=1, g=1, d=1, bias=False, bn=True, relu=True):
        super(convbnrelu, self).__init__()
        conv = [nn.Conv2d(in_channel, out_channel, k, s, p, dilation=d, groups=g, bias=bias)]
        if bn:
            conv.append(nn.BatchNorm2d(out_channel))
        if relu:
            conv.append(nn.PReLU(out_channel))
        self.conv = nn.Sequential(*conv)

    def forward(self, x):
        return self.conv(x)


class DSConv3x3(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, dilation=1, relu=True):
        super(DSConv3x3, self).__init__()
        self.conv = nn.Sequential(
            convbnrelu(in_channel, in_channel, k=3, s=stride, p=dilation, d=dilation, g=in_channel),
            convbnrelu(in_channel, out_channel, k=1, s=1, p=0, relu=relu)
        )

    def forward(self, x):
        return self.conv(x)


class NonLocalBlock_R(nn.Module):
    """ NonLocalBlock Module"""

    def __init__(self, in_channels):
        super(NonLocalBlock_R, self).__init__()

        conv_nd = DSConv3x3
        self.in_channels = in_channels
        self.inter_channels = self.in_channels // 2

        self.preconv = convbnrelu(in_channel=112, out_channel=self.in_channels, k=1,
                                  p=0, s=1)

        self.catconv = DSConv3x3(in_channel=self.in_channels * 2, out_channel=self.in_channels)

        self.R_g = conv_nd(in_channel=self.in_channels, out_channel=self.inter_channels)
        self.R_W = conv_nd(in_channel=self.inter_channels, out_channel=self.in_channels)

        self.F_g = conv_nd(in_channel=self.in_channels, out_channel=self.inter_channels)
        self.F_W = conv_nd(in_channel=self.inter_channels, out_channel=self.in_channels)
        self.F_theta = conv_nd(in_channel=self.in_channels, out_channel=self.inter_channels)
        self.F_phi = conv_nd(in_channel=self.in_channels, out_channel=self.inter_channels)
        self.downsample2 = nn.MaxPool2d(2, stride=2)
        self.catconv2 = DSConv3x3(in_channel=self.in_channels * 2, out_channel=self.in_channels)

    def forward(self, main_fea, auxiliary_fea):
        auxiliary_fea = self.downsample2(auxiliary_fea)
        auxiliary_fea = self.preconv(auxiliary_fea)

        mainNonLocal_fea = main_fea
        auxiliaryNonLocal_fea = auxiliary_fea

        batch_size = mainNonLocal_fea.size(0)

        g_x = self.R_g(mainNonLocal_fea).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        l_x = self.F_g(auxiliaryNonLocal_fea).view(batch_size, self.inter_channels, -1)
        l_x = l_x.permute(0, 2, 1)

        catNonLocal_fea = self.catconv(torch.cat([mainNonLocal_fea, auxiliaryNonLocal_fea], dim=1))

        theta_x = self.F_theta(catNonLocal_fea).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)
        phi_x = self.F_phi(catNonLocal_fea).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)

        # add self_f and mutual f
        f_div_C = F.softmax(f, dim=-1)

        y = torch.matmul(f_div_C, g_x)
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *mainNonLocal_fea.size()[2:])
        W_y = self.R_W(y)
        z = W_y + main_fea

        m = torch.matmul(f_div_C, l_x)
        m = m.permute(0, 2, 1).contiguous()
        m = m.view(batch_size, self.inter_channels, *auxiliaryNonLocal_fea.size()[2:])
        W_m = self.F_W(m)
        p = W_m + auxiliary_fea

        out = self.catconv2(torch.cat([z, p], 1))
        return out


class eca_layer(nn.Module):
    """Constructs a ECA module.
    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """

    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)


class ShuffleBlock(nn.Module):
    def __init__(self, groups):
        super(ShuffleBlock, self).__init__()
        self.groups = groups

    def forward(self, x):
        '''Channel shuffle: [N,C,H,W] -> [N,g,C/g,H,W] -> [N,C/g,g,H,w] -> [N,C,H,W]'''
        N, C, H, W = x.size()
        g = self.groups
        #
        return x.view(N, g, int(C / g), H, W).permute(0, 2, 1, 3, 4).contiguous().view(N, C, H, W)


class BRUModule(nn.Module):
    def __init__(self, nIn=16, dkSize=3):  #
        super().__init__()
        #

        self.conv1x1_init_r = convbnrelu(24, nIn // 2, 1, 1, p=0)
        self.conv1x1_init_l = convbnrelu(nIn, nIn // 2, 1, 1, p=0)

        self.dconv3x1 = convbnrelu(nIn // 2, nIn // 2, (dkSize, 1), 1, p=(dkSize, 0), g=nIn // 2, d=(dkSize, 1))
        self.dconv1x3 = convbnrelu(nIn // 2, nIn // 2, (1, dkSize), 1, p=(0, dkSize), g=nIn // 2, d=(1, dkSize))
        self.dconv1x3_l = convbnrelu(nIn // 2, nIn // 2, (1, dkSize), 1, p=(0, dkSize), g=nIn // 2, d=(1, dkSize))
        self.dconv3x1_l = convbnrelu(nIn // 2, nIn // 2, (dkSize, 1), 1, p=(dkSize, 0), g=nIn // 2, d=(dkSize, 1))

        self.ddconv3x1 = convbnrelu(nIn // 2, nIn // 2, (dkSize, 1), 1, p=(dkSize, 0), g=nIn // 2, d=(dkSize, 1))
        self.ddconv1x3 = convbnrelu(nIn // 2, nIn // 2, (1, dkSize), 1, p=(0, dkSize), g=nIn // 2, d=(1, dkSize))
        self.ddconv1x3_r = convbnrelu(nIn // 2, nIn // 2, (1, dkSize), 1, p=(0, dkSize), g=nIn // 2, d=(1, dkSize))
        self.ddconv3x1_r = convbnrelu(nIn // 2, nIn // 2, (dkSize, 1), 1, p=(dkSize, 0), g=nIn // 2, d=(dkSize, 1))

        self.ca11 = eca_layer(nIn // 2)
        self.ca22 = eca_layer(nIn // 2)
        self.ca = eca_layer(nIn // 2)
        self.conv1x1 = convbnrelu(nIn // 2, nIn, 1, 1, p=0)
        self.shuffle_end = ShuffleBlock(groups=nIn // 2)

    def forward(self, input1, input2):
        input1_size = input1.size()[2:]
        # 改

        input2 = F.interpolate(input2, size=input1_size, mode="bilinear", align_corners=True)
        output2 = self.conv1x1_init_r(input2)
        output1 = self.conv1x1_init_l(input1)

        br1 = self.dconv3x1(output1)
        br1 = self.dconv1x3(br1)
        b1 = self.ca11(br1)
        br1 = self.dconv1x3_l(b1)
        br1 = self.dconv3x1_l(br1)

        br2 = self.ddconv3x1(output2)
        br2 = self.ddconv1x3(br2)
        b2 = self.ca22(br2)
        br2 = self.ddconv1x3_r(b2)
        br2 = self.ddconv3x1_r(br2)

        output = br1 + br2 + b1 + b2

        output = self.conv1x1(output)
        output = self.ca(output)
        out = self.shuffle_end(output + input1)
        return out


class RFM(nn.Module):
    def __init__(self, all_channel=40):
        super(RFM, self).__init__()
        self.conv1 = DSConv3x3(in_channel=16, out_channel=all_channel)

        self.conv2 = DSConv3x3(in_channel=160, out_channel=all_channel)

        self.conv3 = DSConv3x3(in_channel=all_channel, out_channel=all_channel)

        self.conv4 = DSConv3x3(in_channel=all_channel, out_channel=all_channel)

        self.downsample2 = nn.MaxPool2d(4, stride=4)

    def forward(self, x_low, x_mid, x_h):
        x_mid_size = x_mid.size()[2:]

        x_low_aligned = self.conv1(self.downsample2(x_low))
        x_mid_aligned = self.conv3(x_mid)
        x_h = F.interpolate(x_h, size=x_mid_size, mode="bilinear", align_corners=True)
        x_h_aligned = self.conv2(x_h)
        fuse_low = x_low_aligned * x_mid_aligned
        fuse_high = x_h_aligned * x_mid_aligned
        rgb_out = self.conv4(fuse_high + fuse_low + x_mid_aligned)
        return rgb_out


class SalHead(nn.Module):
    def __init__(self, in_channel):
        super(SalHead, self).__init__()
        self.conv = nn.Sequential(
            nn.Dropout2d(p=0.1),
            nn.Conv2d(in_channel, 1, 1, stride=1, padding=0),
        )

    def forward(self, x):
        return self.conv(x)


class D_conv(nn.Module):
    def __init__(self, all_channel):
        super(D_conv, self).__init__()
        self.conv1 = DSConv3x3(all_channel, all_channel, stride=1, dilation=1)
        self.conv2 = DSConv3x3(all_channel, all_channel, stride=1, dilation=2)
        self.conv3 = DSConv3x3(all_channel, all_channel, stride=1, dilation=3)
        self.hidden_bnact = nn.Sequential(nn.BatchNorm2d(all_channel), nn.ReLU(inplace=True))
        self.conv4 = DSConv3x3(all_channel, all_channel)
        self.channel_att = nn.Sequential(nn.Linear(all_channel, all_channel),
                                         nn.ReLU(),
                                         nn.Linear(all_channel, all_channel),
                                         nn.Sigmoid()
                                         )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x_add = self.hidden_bnact(x1 + x2 + x3)
        x_add_res = x + self.conv4(x_add)
        final = self.channel_att(x.mean(dim=2).mean(dim=2)).unsqueeze(dim=2).unsqueeze(dim=2) * x_add_res
        return final


class prediction_decoder(nn.Module):
    def __init__(self, channel5=160, channel34=40, channel12=16):
        super(prediction_decoder, self).__init__()
        # 9*9
        self.decoder5 = nn.Sequential(
            convbnrelu(channel5, channel5, k=1, s=1, p=0, relu=True),
            D_conv(channel5),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),  # 32*32
            DSConv3x3(channel5, channel34, stride=1)
        )
        self.s5 = SalHead(channel34)  # 32*32

        # 36*36
        self.decoder34 = nn.Sequential(
            convbnrelu(channel34 * 2, channel34, k=1, s=1, p=0, relu=True),
            D_conv(channel34),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),  # 128*128
            DSConv3x3(channel34, channel12, stride=1)
        )
        self.s34 = SalHead(channel12)  # 128,128

        # 144*144
        self.decoder12 = nn.Sequential(
            convbnrelu(channel12 * 2, channel12, k=1, s=1, p=0, relu=True),
            D_conv(channel12),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 256*256
            DSConv3x3(channel12, channel12, stride=1)
        )
        self.s12 = SalHead(channel12)

    def forward(self, x5, x34, x12):
        x5_decoder = self.decoder5(x5)
        s5 = self.s5(x5_decoder)

        x34_decoder = self.decoder34(torch.cat([x5_decoder, x34], 1))
        s34 = self.s34(x34_decoder)

        x12_decoder = self.decoder12(torch.cat([x34_decoder, x12], 1))
        s12 = self.s12(x12_decoder)

        return s12, s34, s5


class LPMFCNet_MOB(nn.Module):
    def __init__(self, channel=32):
        super(LPMFCNet_MOB, self).__init__()
        # Backbone model
        self.baseline_net = mobilenetv3_large()
        self.nl_r = NonLocalBlock_R(in_channels=160)
        self.nl_l = BRUModule()
        self.rf = RFM()
        self.decoder = prediction_decoder()
        self.sigmoid = nn.Sigmoid()
        self.upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # 初始化
        self.init_weights()
        # 加载预训练权重
        self.load_pretrained()

    def forward(self, x_rgb):
        Fr1, Fr2, Fr3, Fr4, Fr5 = self.baseline_net(x_rgb)
        Fr_last = self.nl_r(Fr5, Fr4)  # (8,160,16,16)
        Fr_pre = self.nl_l(Fr1, Fr2)
        Fr3_real = self.rf(Fr_pre, Fr3, Fr_last)
        s1, s2, s3 = self.decoder(Fr_last, Fr3_real, Fr_pre)
        s2_up = self.upsample2(s2)
        s3_up = self.upsample8(s3)

        return s1, s2_up, s3_up, self.sigmoid(s1), self.sigmoid(s2_up), self.sigmoid(s3_up)

    def load_pretrained(self):
        # 获取当前模型的参数
        baseline_dict = self.baseline_net.state_dict()
        # 获取预训练的参数
        pretrained_large_dict = torch.load('./model/mobilenetv3-large.pth')
        # 加载部分能用的参数
        pretrained_large_dict = {k: v for k, v in pretrained_large_dict.items() if k in baseline_dict}
        # print(pretrained_large_dict.keys())
        # 更新现有的model_dict
        baseline_dict.update(pretrained_large_dict)
        # 加载真正需要的state_dict
        self.baseline_net.load_state_dict(baseline_dict)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001)
                for name, _ in m.named_parameters():
                    if name in ['bias']:
                        nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
                for name, _ in m.named_parameters():
                    if name in ['bias']:
                        nn.init.constant_(m.bias, 0)