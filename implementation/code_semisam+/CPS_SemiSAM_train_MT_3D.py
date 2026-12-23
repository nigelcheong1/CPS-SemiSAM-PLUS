import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from dataloaders.brats2019 import (BraTS2019, RandomCrop, RandomRotFlip,
                                   ToTensor, TwoStreamBatchSampler)
from networks.net_factory_3d import net_factory_3d
from semisam_plus import cps_semisam_branch, load_sam_model_3d
from utils import losses, ramps
from utils.cps_utils import (analyze_prompt_stability,
                             compute_boundary_target,
                             compute_cps_loss_weight,
                             compute_entropy_uncertainty,
                             counterfactual_suppression_loss,
                             fragile_boundary_loss,
                             generate_cps_prompt_variants,
                             stable_pseudo_label_loss,
                             supervised_boundary_loss)
from val_3D import test_all_case
from experiment_controls import resolve_stop_iterations, select_training_indices


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/BraTS19', help='training data path')
parser.add_argument('--exp', type=str,
                    default='BraTS/CPS_SemiSAM_MT', help='experiment_name')
parser.add_argument('--generalist', type=str,
                    default='SAM-Med3D-turbo',
                    choices=['SAM-Med3D', 'SAM-Med3D-turbo', 'SegAnyPET'],
                    help='frozen generalist model checkpoint to use')
parser.add_argument('--ckpt_dir', type=str,
                    default='../ckpt',
                    help='directory containing SAM-Med3D checkpoint files')
parser.add_argument('--model', type=str,
                    default='cps_unet_3D', help='model_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum iteration number to train')
parser.add_argument('--stop_iterations', type=int, default=None,
                    help='early stop budget without changing the max_iterations schedule horizon')
parser.add_argument('--labeled_cases_file', type=str, default=None,
                    help='explicit training-case IDs for labelled supervision')
parser.add_argument('--cps_uniform_reliability_base', action='store_true',
                    help='use a uniform positive-prompt reliability base, retaining counterfactual attenuation')
parser.add_argument('--batch_size', type=int, default=2,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether to use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list, default=[128, 128, 128],
                    help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')

parser.add_argument('--labeled_bs', type=int, default=1,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=2,
                    help='number of labeled training cases')

parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='Mean Teacher consistency weight')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency rampup length')

parser.add_argument('--cps_boundary_weight', type=float, default=0.1,
                    help='labeled boundary supervision weight')
parser.add_argument('--cps_loss_weight', type=float, default=0.1,
                    help='independent global weight for CPS prompt-stability loss')
parser.add_argument('--cps_warmup_iterations', type=int, default=0,
                    help='linearly warm up CPS loss over this many iterations')
parser.add_argument('--cps_stable_weight', type=float, default=0.1,
                    help='stable SAM pseudo-label supervision weight')
parser.add_argument('--cps_fragile_weight', type=float, default=0.05,
                    help='fragile boundary supervision weight')
parser.add_argument('--cps_counterfactual_weight', type=float, default=0.05,
                    help='counterfactual suppression weight')
parser.add_argument('--cps_confidence_min', type=float, default=0.55,
                    help='minimum specialist foreground confidence for reliable prompts')
parser.add_argument('--cps_uncertainty_threshold', type=float, default=0.35,
                    help='maximum normalized entropy for reliable prompts')
parser.add_argument('--cps_agreement_threshold', type=float, default=0.75,
                    help='prompt vote threshold for stable foreground/background')
parser.add_argument('--cps_disagreement_threshold', type=float, default=0.25,
                    help='lower prompt vote threshold for fragile regions')
parser.add_argument('--cps_max_valid_prompts', type=int, default=5,
                    help='maximum non-counterfactual CPS prompts sent to SAM')
parser.add_argument('--cps_counterfactual', action='store_true', default=True,
                    help='enable counterfactual prompt stress testing')
parser.add_argument('--no_cps_counterfactual', dest='cps_counterfactual',
                    action='store_false',
                    help='disable counterfactual prompt stress testing')

args = parser.parse_args()


def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def train(args, snapshot_path):
    base_lr = args.base_lr
    train_data_path = args.root_path
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    stop_iterations = resolve_stop_iterations(max_iterations, args.stop_iterations)
    num_classes = 2

    def create_model(ema=False):
        net = net_factory_3d(
            net_type=args.model,
            in_chns=1,
            class_num=num_classes,
        )
        model = net.cuda()
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)
    cps_sam_model = load_sam_model_3d(
        generalist=args.generalist,
        device='cuda',
        ckpt_dir=args.ckpt_dir,
    )

    db_train = BraTS2019(
        base_dir=train_data_path,
        split='train',
        num=None,
        transform=transforms.Compose([
            RandomRotFlip(),
            RandomCrop(args.patch_size),
            ToTensor(),
        ]),
    )

    if args.labeled_num >= len(db_train):
        raise ValueError(
            "labeled_num must be smaller than the number of training samples "
            "when semi-supervised training is used."
        )
    labeled_idxs, unlabeled_idxs = select_training_indices(
        db_train.image_list, args.labeled_num, args.labeled_cases_file)
    logging.info('labelled_cases: %s', [db_train.image_list[i] for i in labeled_idxs])
    print(
        "using {} labeled samples and {} unlabeled samples (L/U={}/{})".format(
            len(labeled_idxs),
            len(unlabeled_idxs),
            len(labeled_idxs),
            len(unlabeled_idxs),
        )
    )
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs,
        unlabeled_idxs,
        batch_size,
        batch_size - args.labeled_bs,
    )

    trainloader = DataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    model.train()
    ema_model.train()

    optimizer = optim.SGD(
        model.parameters(),
        lr=base_lr,
        momentum=0.9,
        weight_decay=0.0001,
    )
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = stop_iterations // len(trainloader) + 1
    best_performance = -1.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch = sampled_batch['image'].cuda()
            label_batch = sampled_batch['label'].cuda()
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            noise = torch.clamp(
                torch.randn_like(unlabeled_volume_batch) * 0.1,
                -0.2,
                0.2,
            )
            ema_inputs = unlabeled_volume_batch + noise

            outputs, boundary_logits = model(volume_batch, return_boundary=True)
            outputs_soft = torch.softmax(outputs, dim=1)
            foreground_prob = outputs_soft[:, 1:2]
            boundary_prob = torch.sigmoid(boundary_logits)
            uncertainty = compute_entropy_uncertainty(outputs_soft)

            with torch.no_grad():
                ema_output = ema_model(ema_inputs)
                ema_output_soft = torch.softmax(ema_output, dim=1)

            loss_ce = ce_loss(
                outputs[:args.labeled_bs],
                label_batch[:args.labeled_bs][:],
            )
            loss_dice = dice_loss(
                outputs_soft[:args.labeled_bs],
                label_batch[:args.labeled_bs].unsqueeze(1),
            )
            supervised_loss = 0.5 * (loss_dice + loss_ce)

            boundary_target = compute_boundary_target(
                label_batch[:args.labeled_bs].unsqueeze(1)
            )
            boundary_aux_loss = supervised_boundary_loss(
                boundary_logits[:args.labeled_bs],
                boundary_target,
            )
            supervised_loss = (
                supervised_loss
                + args.cps_boundary_weight * boundary_aux_loss
            )

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            consistency_loss = torch.mean(
                (outputs_soft[args.labeled_bs:] - ema_output_soft) ** 2
            )

            with torch.no_grad():
                prompt_variants = generate_cps_prompt_variants(
                    foreground_prob.detach(),
                    uncertainty.detach(),
                    boundary_prob.detach(),
                    confidence_threshold=args.cps_confidence_min,
                    uncertainty_threshold=args.cps_uncertainty_threshold,
                )
                sam_outputs = cps_semisam_branch(
                    volume_batch,
                    prompt_variants,
                    generalist=args.generalist,
                    sam_model_tune=cps_sam_model,
                    ckpt_dir=args.ckpt_dir,
                    max_valid_prompts=args.cps_max_valid_prompts,
                    include_counterfactual=args.cps_counterfactual,
                )
                stability = analyze_prompt_stability(
                    sam_outputs,
                    foreground_prob.detach(),
                    uncertainty.detach(),
                    boundary_prob.detach(),
                    agreement_threshold=args.cps_agreement_threshold,
                    disagreement_threshold=args.cps_disagreement_threshold,
                    uniform_reliability_base=args.cps_uniform_reliability_base,
                )

            unlabeled = slice(args.labeled_bs, None)
            stable_loss = stable_pseudo_label_loss(
                foreground_prob[unlabeled],
                stability["rectified_pseudo_label"][unlabeled],
                stability["reliability_weight"][unlabeled],
            )
            fragile_loss = fragile_boundary_loss(
                boundary_logits[unlabeled],
                stability["fragile_boundary"][unlabeled],
            )
            counterfactual_loss = counterfactual_suppression_loss(
                foreground_prob[unlabeled],
                stability["counterfactual_failure"][unlabeled],
            )

            cps_consistency = (
                args.cps_stable_weight * stable_loss
                + args.cps_fragile_weight * fragile_loss
                + args.cps_counterfactual_weight * counterfactual_loss
            )
            cps_weight = compute_cps_loss_weight(
                args.cps_loss_weight,
                iter_num,
                args.cps_warmup_iterations,
            )
            cps_loss = cps_weight * cps_consistency

            loss = supervised_loss + consistency_weight * consistency_loss + cps_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)
            writer.add_scalar('info/boundary_loss', boundary_aux_loss, iter_num)
            writer.add_scalar('info/mt_consistency_loss', consistency_loss, iter_num)
            writer.add_scalar('info/mt_consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('cps/stable_loss', stable_loss, iter_num)
            writer.add_scalar('cps/fragile_boundary_loss', fragile_loss, iter_num)
            writer.add_scalar('cps/counterfactual_loss', counterfactual_loss, iter_num)
            writer.add_scalar('cps/loss_weight', cps_weight, iter_num)
            writer.add_scalar('cps/cps_loss', cps_loss, iter_num)
            writer.add_scalar('cps/stability_mean',
                              stability["stability"].mean(), iter_num)
            writer.add_scalar('cps/reliability_mean',
                              stability["reliability_weight"].mean(), iter_num)
            writer.add_scalar('cps/fragile_boundary_mean',
                              stability["fragile_boundary"].mean(), iter_num)
            writer.add_scalar('cps/counterfactual_failure_mean',
                              stability["counterfactual_failure"].mean(), iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f, cps: %f' %
                (iter_num, loss.item(), loss_ce.item(), loss_dice.item(), cps_loss.item())
            )
            writer.add_scalar('loss/loss', loss, iter_num)

            if iter_num % 20 == 0:
                image = volume_batch[0, 0:1, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=True)
                writer.add_image('train/Image', grid_image, iter_num)

                image = outputs_soft[0, 1:2, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Predicted_label', grid_image, iter_num)

                image = stability["rectified_pseudo_label"][0, :, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/CPS_rectified_pseudo_label',
                                 grid_image, iter_num)

                image = label_batch[0, :, :, 20:61:10].unsqueeze(
                    0).permute(3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Groundtruth_label', grid_image, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                avg_metric = test_all_case(
                    model,
                    args.root_path,
                    test_list="val.txt",
                    num_classes=num_classes,
                    patch_size=args.patch_size,
                    stride_xy=64,
                    stride_z=64,
                )
                if avg_metric[:, 0].mean() > best_performance:
                    best_performance = avg_metric[:, 0].mean()
                    save_mode_path = os.path.join(
                        snapshot_path,
                        'iter_{}_dice_{}.pth'.format(
                            iter_num,
                            round(best_performance, 4),
                        ),
                    )
                    save_best = os.path.join(
                        snapshot_path,
                        '{}_best_model.pth'.format(args.model),
                    )
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best)

                writer.add_scalar('info/val_dice_score',
                                  avg_metric[0, 0], iter_num)
                writer.add_scalar('info/val_hd95',
                                  avg_metric[0, 1], iter_num)
                logging.info(
                    'iteration %d : dice_score : %f hd95 : %f' %
                    (iter_num, avg_metric[0, 0].mean(), avg_metric[0, 1].mean())
                )
                model.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(
                    snapshot_path,
                    'iter_' + str(iter_num) + '.pth',
                )
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num >= stop_iterations:
                break
        if iter_num >= stop_iterations:
            iterator.close()
            break
    writer.close()
    return "Training Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "../model/{}_{}/{}".format(
        args.exp,
        args.labeled_num,
        args.model,
    )
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree(
        '.',
        snapshot_path + '/code',
        shutil.ignore_patterns(['.git', '__pycache__', '.pytest_cache']),
    )

    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
