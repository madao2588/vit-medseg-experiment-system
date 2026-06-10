import argparse
import json
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from utils import DiceLoss
from torchvision import transforms


def _effective_loss_name(args):
    return "focal_dice" if getattr(args, "model_variant", "") == "transunet_attention_skip_focal" else "ce_dice"


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target.long(), reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def _progress_log_path(snapshot_path):
    return os.path.join(snapshot_path, "progress.jsonl")


def _reset_progress_log(snapshot_path):
    os.makedirs(snapshot_path, exist_ok=True)
    with open(_progress_log_path(snapshot_path), "w", encoding="utf-8"):
        pass


def _write_progress_event(snapshot_path, event):
    payload = dict(event)
    payload.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(_progress_log_path(snapshot_path), "a", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def trainer_synapse(args, model, snapshot_path):
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    device = torch.device(getattr(args, "device", "cuda"))
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    train_slice_limit = int(getattr(args, "train_slice_limit", 0) or 0)
    if train_slice_limit > 0:
        selected_count = min(train_slice_limit, len(db_train))
        db_train = Subset(db_train, list(range(selected_count)))
        logging.info("Using %d training slices after train_slice_limit=%d", selected_count, train_slice_limit)
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=getattr(args, "num_workers", 0),
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    model_variant = getattr(args, "model_variant", "transunet_r50")
    effective_loss = _effective_loss_name(args)
    logging.info("model_variant: %s", model_variant)
    logging.info("effective_loss: %s", effective_loss)
    ce_loss = FocalCrossEntropyLoss() if effective_loss == "focal_dice" else CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    requested_steps = int(getattr(args, "max_train_steps", 0) or 0)
    checkpoint_interval = int(getattr(args, "checkpoint_interval", 0) or 0)
    progress_interval = max(1, int(getattr(args, "progress_interval", 1) or 1))
    max_iterations = requested_steps if requested_steps > 0 else args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    _reset_progress_log(snapshot_path)
    start_time = time.time()
    _write_progress_event(
        snapshot_path,
        {
            "event": "start",
            "epoch": 0,
            "max_epochs": max_epoch,
            "iteration": 0,
            "max_iterations": max_iterations,
            "steps_per_epoch": len(trainloader),
            "device": str(device),
            "model": model_variant,
            "model_variant": model_variant,
            "effective_loss": effective_loss,
        },
    )
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70, file=sys.stdout, disable=not sys.stdout.isatty())
    stop_training = False
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.to(device), label_batch.to(device)
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f'
                % (iter_num, loss.item(), loss_ce.item(), loss_dice.item())
            )
            if iter_num == 1 or iter_num % progress_interval == 0 or (requested_steps > 0 and iter_num >= requested_steps):
                _write_progress_event(
                    snapshot_path,
                    {
                        "event": "iteration",
                        "epoch": epoch_num + 1,
                        "max_epochs": max_epoch,
                        "iteration": iter_num,
                        "max_iterations": max_iterations,
                        "loss": float(loss.item()),
                        "loss_ce": float(loss_ce.item()),
                        "loss_dice": float(loss_dice.item()),
                        "effective_loss": effective_loss,
                        "lr": float(lr_),
                        "elapsed_seconds": round(time.time() - start_time, 3),
                    },
                )

            if iter_num % 20 == 0:
                sample_index = min(1, image_batch.shape[0] - 1)
                image = image_batch[sample_index, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min())
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', outputs[sample_index, ...] * 50, iter_num)
                labs = label_batch[sample_index, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

            if requested_steps > 0 and iter_num >= requested_steps:
                save_mode_path = os.path.join(snapshot_path, 'step_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))
                _write_progress_event(
                    snapshot_path,
                    {
                        "event": "checkpoint",
                        "epoch": epoch_num + 1,
                        "iteration": iter_num,
                        "max_iterations": max_iterations,
                        "path": save_mode_path,
                    },
                )
                stop_training = True
                break

        if stop_training:
            iterator.close()
            break

        save_interval = 50  # int(max_epoch/6)
        periodic_checkpoint = checkpoint_interval > 0 and (epoch_num + 1) % checkpoint_interval == 0
        original_checkpoint = epoch_num > int(max_epoch / 2) and (epoch_num + 1) % save_interval == 0
        if epoch_num < max_epoch - 1 and (periodic_checkpoint or original_checkpoint):
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            _write_progress_event(
                snapshot_path,
                {
                    "event": "checkpoint",
                    "epoch": epoch_num + 1,
                    "iteration": iter_num,
                    "max_iterations": max_iterations,
                    "path": save_mode_path,
                },
            )

        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            _write_progress_event(
                snapshot_path,
                {
                    "event": "checkpoint",
                    "epoch": epoch_num + 1,
                    "iteration": iter_num,
                    "max_iterations": max_iterations,
                    "path": save_mode_path,
                },
            )
            iterator.close()
            break

    writer.close()
    _write_progress_event(
        snapshot_path,
        {
            "event": "finished",
            "iteration": iter_num,
            "max_iterations": max_iterations,
            "elapsed_seconds": round(time.time() - start_time, 3),
        },
    )
    return "Training Finished!"
