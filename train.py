# -*- coding: utf-8 -*-
"""Entry point for training / evaluating KR-Net.

Single GPU (or CPU):

    python train.py --conf_file conf/KRNet/MG/MG_SD_KRNet.conf --mode train

Distributed, torchrun (recommended):

    torchrun --nproc_per_node=4 train.py --conf_file conf/KRNet/MG/MG_SD_KRNet.conf --mode train

Distributed, mp.spawn (same interface as ``train_DDP_multistage.py``):

    python train.py --conf_file conf/KRNet/MG/MG_SD_KRNet.conf --mode train \
                    --distributed --gpu 0,1,2,3

Evaluation:

    python train.py --conf_file conf/KRNet/MG/MG_SD_KRNet.conf --mode eval \
                    --ckpt workdir/checkpoints/MG_SD_KRNet/last.pth
"""

import argparse
import os
import os.path as osp
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

DIR = osp.realpath(osp.dirname(__file__))
sys.path.insert(0, DIR)
sys.path.insert(0, osp.join(DIR, 'src'))

from src.main.trainer import Trainer               # noqa: E402
from src.utils.config import parse_conf            # noqa: E402
from src.utils.initial import get_device, set_random_seed  # noqa: E402


def get_args():
    parser = argparse.ArgumentParser(description='KR-Net training / evaluation')
    parser.add_argument('--conf_file', type=str, required=True)
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval'])
    parser.add_argument('--gpu', type=str, default=None,
                        help='CUDA_VISIBLE_DEVICES, e.g. 0 or 0,1,2,3')
    parser.add_argument('--distributed', action='store_true',
                        help='use mp.spawn over all visible GPUs')
    parser.add_argument('--nproc_per_node', type=int, default=None,
                        help='processes to spawn with --distributed (default: #GPUs)')
    parser.add_argument('--master_port', type=str, default='29500')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint for --mode eval')
    parser.add_argument('--epochs', type=int, default=None, help='override conf')
    parser.add_argument('--batch_size', type=int, default=None, help='override conf')
    parser.add_argument('--device', type=str, default=None, help='cpu or cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def build_conf(args):
    conf = parse_conf(args.conf_file)
    conf['mode'] = args.mode
    if args.epochs is not None:
        conf['num_epochs'] = args.epochs
    if args.batch_size is not None:
        conf['batchsize_train'] = args.batch_size
    return conf


def latest_checkpoint(model_save_dir):
    if not osp.isdir(model_save_dir):
        raise FileNotFoundError(f'no checkpoint directory: {model_save_dir}')
    last = osp.join(model_save_dir, 'last.pth')
    if osp.isfile(last):
        return last
    candidates = sorted(f for f in os.listdir(model_save_dir) if f.endswith('.pth'))
    if not candidates:
        raise FileNotFoundError(f'no .pth file in {model_save_dir}')
    return osp.join(model_save_dir, candidates[-1])


def worker(rank, world_size, args):
    """One process: (optional) DDP setup, then train or evaluate."""
    conf = build_conf(args)
    if world_size > 1:
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        os.environ.setdefault('MASTER_PORT', str(args.master_port))
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
            conf['device'] = f'cuda:{rank}'
        else:
            conf['device'] = 'cpu'
    else:
        conf['device'] = get_device(args.device)
    conf['rank'] = rank
    conf['world_size'] = world_size

    set_random_seed(args.seed)
    trainer = Trainer(conf)

    if args.mode == 'train':
        trainer.train()
    else:
        trainer.reload(args.ckpt or latest_checkpoint(conf['model_save_dir']))
        trainer.evaluate()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def main():
    args = get_args()
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    # torchrun sets LOCAL_RANK / WORLD_SIZE
    if 'LOCAL_RANK' in os.environ:
        worker(int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE']), args)
        return

    gpus = torch.cuda.device_count()
    nproc = args.nproc_per_node or max(gpus, 1)
    if args.distributed and nproc > 1:
        mp.spawn(worker, args=(nproc, args), nprocs=nproc)
    else:
        worker(0, 1, args)


if __name__ == '__main__':
    main()
