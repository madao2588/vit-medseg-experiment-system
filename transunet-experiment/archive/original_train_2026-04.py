import argparse
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from trainer import trainer_synapse
from datasets.dataset_mydataset import dataset_config  # 自定义数据集

# ================== argparse 配置 ==================
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, help='root dir for data')
parser.add_argument('--dataset', type=str, default='MyDataset', help='experiment_name')
parser.add_argument('--list_dir', type=str, help='list dir')
parser.add_argument('--num_classes', type=int, help='output channel of network')
parser.add_argument('--max_iterations', type=int, default=10000, help='maximum iteration')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch')
parser.add_argument('--batch_size', type=int, default=2, help='batch size')
parser.add_argument('--n_gpu', type=int, default=1, help='total GPU')
parser.add_argument('--deterministic', type=int, default=1, help='deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--img_size', type=int, default=224, help='image size')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--n_skip', type=int, default=3, help='number of skip-connects')
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16', help='ViT model')
parser.add_argument('--vit_patches_size', type=int, default=16, help='vit_patches_size')

args = parser.parse_args()

# ================== main ==================
if __name__ == "__main__":
    # 设置随机种子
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

    # ================== 使用自定义 dataset_config ==================
    dataset_name = args.dataset
    if dataset_name not in dataset_config:
        raise ValueError(f"{dataset_name} 不在 dataset_config 中，当前 keys: {list(dataset_config.keys())}")

    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    args.list_dir = dataset_config[dataset_name]['list_dir']

    print("dataset_config keys:", dataset_config.keys())
    print("args.dataset:", args.dataset)
    print("args.num_classes:", args.num_classes)
    print("args.root_path:", args.root_path)
    print("args.list_dir:", args.list_dir)

    # ================== 网络初始化 ==================
    args.is_pretrain = True
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size != 16 else snapshot_path
    snapshot_path = snapshot_path+'_'+str(args.max_iterations)[0:2]+'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed != 1234 else snapshot_path
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    # ================== ViT 配置 ==================
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size),
                                   int(args.img_size / args.vit_patches_size))

    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()

    # ================== 加载官方 R50-ViT-B_16 权重 ==================
    weights_path = config_vit.pretrained_path  # 确保是 TransUNet 官方提供的 npz
    weights = np.load(weights_path)

    # 自动适配灰度图
    if weights["embedding/kernel"].shape[2] != 3:
        weights["embedding/kernel"] = np.repeat(weights["embedding/kernel"], 3, axis=2)

    net.load_from(weights=weights)
    print(f"Loaded ViT pre-trained weights from {weights_path} successfully.")

    # ================== 启动训练 ==================
    trainer = {'MyDataset': trainer_synapse}  # 对应你的训练函数
    trainer[dataset_name](args, net, snapshot_path)