# -*- coding: utf-8 -*-
import torch.nn as nn
import torch.nn.functional as F

from networks.networks_other import init_weights
from networks.utils import UnetConv3, UnetUp3_CT


class cps_unet_3D(nn.Module):
    """3D U-Net specialist used by CPS-SemiSAM+.

    The main head predicts segmentation logits. The auxiliary head predicts a
    boundary logit map used by prompt-stability supervision.
    """

    def __init__(
        self,
        feature_scale=4,
        n_classes=21,
        is_deconv=True,
        in_channels=3,
        is_batchnorm=True,
    ):
        super(cps_unet_3D, self).__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_channels
        self.is_batchnorm = is_batchnorm
        self.feature_scale = feature_scale

        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / self.feature_scale) for x in filters]

        self.conv1 = UnetConv3(
            self.in_channels,
            filters[0],
            self.is_batchnorm,
            kernel_size=(3, 3, 3),
            padding_size=(1, 1, 1),
        )
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = UnetConv3(
            filters[0],
            filters[1],
            self.is_batchnorm,
            kernel_size=(3, 3, 3),
            padding_size=(1, 1, 1),
        )
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = UnetConv3(
            filters[1],
            filters[2],
            self.is_batchnorm,
            kernel_size=(3, 3, 3),
            padding_size=(1, 1, 1),
        )
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = UnetConv3(
            filters[2],
            filters[3],
            self.is_batchnorm,
            kernel_size=(3, 3, 3),
            padding_size=(1, 1, 1),
        )
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.center = UnetConv3(
            filters[3],
            filters[4],
            self.is_batchnorm,
            kernel_size=(3, 3, 3),
            padding_size=(1, 1, 1),
        )

        self.up_concat4 = UnetUp3_CT(filters[4], filters[3], is_batchnorm)
        self.up_concat3 = UnetUp3_CT(filters[3], filters[2], is_batchnorm)
        self.up_concat2 = UnetUp3_CT(filters[2], filters[1], is_batchnorm)
        self.up_concat1 = UnetUp3_CT(filters[1], filters[0], is_batchnorm)

        self.final = nn.Conv3d(filters[0], n_classes, 1)
        self.boundary = nn.Conv3d(filters[0], 1, 1)

        self.dropout1 = nn.Dropout(p=0.3)
        self.dropout2 = nn.Dropout(p=0.3)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type="kaiming")
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type="kaiming")

    def forward(self, inputs, return_boundary=False):
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)

        center = self.center(maxpool4)
        center = self.dropout1(center)

        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        up1 = self.dropout2(up1)

        seg_logits = self.final(up1)
        if return_boundary:
            boundary_logits = self.boundary(up1)
            return seg_logits, boundary_logits
        return seg_logits

    @staticmethod
    def apply_argmax_softmax(pred):
        return F.softmax(pred, dim=1)
