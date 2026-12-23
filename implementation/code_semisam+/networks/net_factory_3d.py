"""Construct the CPS specialist while retaining its original factory interface."""

from networks.cps_unet_3D import cps_unet_3D


def net_factory_3d(net_type="cps_unet_3D", in_chns=1, class_num=2, use_cuda=True):
    if net_type != "cps_unet_3D":
        raise ValueError(f"This submission contains only the CPS specialist: {net_type}")
    net = cps_unet_3D(n_classes=class_num, in_channels=in_chns)
    if use_cuda:
        net = net.cuda()
    return net
