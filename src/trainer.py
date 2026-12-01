"""Trainer for KR-Net: DDP training + Knowledge-Relay evaluation.

This follows ``src/main/trainerDDP_multistage.py`` of the research repository:

* distributed training with ``DistributedSampler`` + ``SyncBatchNorm`` + ``DDP``;
* two learning-rate groups (ImageNet backbone vs. newly added parameters) with
  ``new_lr_step`` / ``pretrained_lr_step`` decay, exactly like the research code;
* only rank 0 evaluates, keeps ``best_eer``/``best_epoch`` and writes checkpoints
  (``last.pth``, ``{epoch}.pth`` when ``save_all``, ``{task}_best.pth``);
* evaluation reports both the 1:1 EER and the **Knowledge Relay** EER
  (``topK_beh``: physiological Top-K pruning, then behavioural selection).

The single difference is that the learning-rate scheduler steps once per epoch
instead of once per iteration, which is what ``StepLR`` is meant to do.
"""

import importlib
import os
import os.path as osp
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dataset.base_dataset import EvalDataset, TrainDataset
from src.utils.evaluation import evaluate_pairs, kr_evaluate
from src.utils.initial import count_parameters, set_random_seed


def make_model(conf):
    """Build ``conf['model_name']`` from ``src/model/<model_path>.py``."""
    module = importlib.import_module(f'.model.{conf["model_path"]}', 'src')
    return getattr(module, conf['model_name'])(conf)


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_distributed() else 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def split_param_groups(model):
    """ImageNet backbones vs. newly added modules (the research code's split)."""
    backbone, new = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        in_backbone = '.backbone.' in name and not name.endswith(('fc.weight', 'fc.bias'))
        (backbone if in_backbone else new).append(param)
    return backbone, new


class Trainer(object):
    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.distributed = self.world_size > 1
        self.device = torch.device(conf['device'])
        self.mode = conf['mode']

        self.epochs = int(conf.get('num_epochs', conf.get('epochs', 100)))
        self.eval_interval = int(conf.get('eval_internal', 5))
        self.batch_size = int(conf.get('batchsize_train', 10))
        self.eval_batch_size = int(conf.get('batchsize_test', self.batch_size))
        self.train_workers = int(conf.get('train_dataloader_workers', 0))
        self.eval_workers = int(conf.get('eval_dataloader_workers', 0))
        self.save_dir = conf['model_save_dir']
        self.save_all = bool(conf.get('save_all', False))
        self.save_model = bool(conf.get('save_model', True))
        self.top_k = int(conf.get('topK_beh', 10))
        self.id_position = int(conf.get('kr_id_position', 2))

        self.global_step = 0
        self.global_epoch = 0
        self.start_epoch = 0
        self.best_eer = {}
        self.best_epoch = {}

        pin_memory = torch.cuda.is_available()
        self.train_loader, self.train_sampler = None, None
        if self.mode == 'train':
            train_dataset = TrainDataset(conf)
            if self.distributed:
                self.train_sampler = DistributedSampler(train_dataset, shuffle=True)
            self.train_loader = DataLoader(
                train_dataset, batch_size=self.batch_size,
                shuffle=self.train_sampler is None, sampler=self.train_sampler,
                num_workers=self.train_workers, pin_memory=pin_memory, drop_last=True)

        # evaluation is single-process, on rank 0 only (as in the research code)
        self.eval_loaders = {}
        if self.rank == 0:
            for eval_label_file in as_list(conf.get('eval_label_files')):
                eval_dataset = EvalDataset(conf, eval_label_file)
                self.eval_loaders[eval_label_file] = DataLoader(
                    eval_dataset, batch_size=self.eval_batch_size, shuffle=False,
                    num_workers=self.eval_workers, pin_memory=pin_memory,
                    drop_last=False)
                task = eval_label_file.split('/')[-1].split('.')[0]
                self.best_eer[task] = 1.0
                self.best_epoch[task] = 0

        # ---- model ----
        model = make_model(conf).to(self.device)
        if self.rank == 0:
            print(f'model: {count_parameters(model) / 1e6:.2f}M parameters '
                  f'({conf["model_name"]})')

        # ---- optimizer with (optionally) two learning-rate groups ----
        if self.mode == 'train':
            learning_rate = conf.get('learning_rate', 1e-4)
            learning_rate = [float(lr) for lr in as_list(learning_rate)]
            backbone, new = split_param_groups(model)
            if len(learning_rate) > 1:
                groups = [{'params': backbone, 'lr': learning_rate[0]},
                          {'params': new, 'lr': learning_rate[1]}]
            else:
                groups = [{'params': backbone + new, 'lr': learning_rate[0]}]
            optimizer = str(conf.get('optimizer', 'adam')).lower()
            if optimizer == 'adam':
                self.optimizer = torch.optim.Adam(groups)
            elif optimizer == 'sgd':
                self.optimizer = torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-7)
            else:
                raise ValueError(f'unsupported optimizer: {optimizer}')
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, int(conf.get('lr_step', 40)),
                gamma=float(conf.get('lr_gamma', 0.45)))

        # ---- DDP ----
        self.model = model
        if self.distributed:
            if self.device.type == 'cuda':
                self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.device.index] if self.device.type == 'cuda' else None,
                broadcast_buffers=True, find_unused_parameters=False)

    # ------------------------------------------------------------------ #
    def unwrapped(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    def reload(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint \
            else checkpoint
        self.unwrapped().load_state_dict(state)
        if isinstance(checkpoint, dict):
            self.start_epoch = checkpoint.get('epoch', 0) + 1
            self.best_eer = checkpoint.get('best_eer', self.best_eer)
            self.best_epoch = checkpoint.get('best_epoch', self.best_epoch)
            if self.mode == 'train' and 'optimizer' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
        if self.rank == 0:
            print(f'loaded {checkpoint_path}')

    def save(self, tag):
        os.makedirs(self.save_dir, exist_ok=True)
        path = osp.join(self.save_dir, f'{tag}.pth')
        checkpoint = {
            'model': self.unwrapped().state_dict(),
            'epoch': self.global_epoch,
            'best_eer': self.best_eer,
            'best_epoch': self.best_epoch,
        }
        if self.mode == 'train':
            checkpoint['optimizer'] = self.optimizer.state_dict()
        torch.save(checkpoint, path)
        return path

    # ------------------------------------------------------------------ #
    def _adjust_lr(self, epoch):
        """Decay the new-parameter group at ``new_lr_step`` (research-code rule)."""
        groups = self.optimizer.param_groups
        gamma = float(self.conf.get('lr_gamma', 0.45))
        new_lr_step = int(self.conf.get('new_lr_step', 10 ** 9))
        pretrained_lr_step = int(self.conf.get('pretrained_lr_step', 10 ** 9))

        if len(groups) > 1:
            if (epoch + 1) == new_lr_step:
                groups[1]['lr'] *= 0.1
            if pretrained_lr_step < 10 ** 9 and (epoch + 1) % pretrained_lr_step == 0:
                for group in groups:
                    group['lr'] *= gamma
        elif (epoch + 1) == new_lr_step:
            groups[0]['lr'] *= gamma

    def train(self):
        for epoch in range(self.start_epoch, self.epochs):
            self.global_epoch = epoch
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)     # reshuffle every epoch
            set_random_seed(epoch)
            self._adjust_lr(epoch)

            if epoch == 0 and self.rank == 0:
                self.evaluate(epoch)                    # evaluate before training

            self.model.train()
            running_loss, steps = 0.0, 0
            start = time.time()
            for data in self.train_loader:
                data = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                        for k, v in data.items()}
                labels = data.get('label')
                self.optimizer.zero_grad(set_to_none=True)
                fis = self.model(data, labels)
                loss = fis['loss'].mean()
                loss.backward()
                self.optimizer.step()
                running_loss += float(loss.detach())
                steps += 1
                self.global_step += 1

            stats = torch.tensor([running_loss, float(steps)], device=self.device)
            if self.distributed:
                dist.all_reduce(stats)
            if self.rank == 0:
                lrs = ', '.join(f'{g["lr"]:.2e}' for g in self.optimizer.param_groups)
                print(f'epoch {epoch + 1}/{self.epochs}  '
                      f'loss={float(stats[0] / stats[1].clamp(min=1)):.4f}  '
                      f'lr=[{lrs}]  ({time.time() - start:.1f}s)')

            self.scheduler.step()

            if (epoch + 1) % self.eval_interval == 0 or (epoch + 1) == self.epochs:
                if self.rank == 0:
                    self.evaluate(epoch)
                    if self.save_model:
                        tag = f'{epoch}' if self.save_all else 'last'
                        print(f'saved {self.save(tag)}')
                if self.distributed:
                    dist.barrier()                      # keep the ranks in step

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def extract(self, dataloader):
        """Return ``(phy_features, beh_features, video_names)`` for one loader.

        Evaluation runs on rank 0 only, so it must go through the *unwrapped*
        module: a forward through the DDP wrapper would enter collective
        communication and deadlock against the ranks that are still training.
        """
        model = self.unwrapped()
        model.eval()
        phy, beh, names = [], [], []
        for data in dataloader:
            data = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                    for k, v in data.items()}
            fis = model(data)
            phy.append(fis['phy_feature'].cpu().numpy())
            beh.append(fis['beh_feature'].cpu().numpy())
            names.extend([str(name) for name in data['vid_name']])
        return np.concatenate(phy), np.concatenate(beh), names

    def evaluate(self, epoch=0):
        """1:1 EER (physiological) and KR EER (Sec. 3.5) for every test csv."""
        if self.rank != 0 or not self.eval_loaders:
            return {}
        self.unwrapped().eval()
        results = {}
        for eval_file_name, dataloader in self.eval_loaders.items():
            task = eval_file_name.split('/')[-1].split('.')[0]
            phy, beh, names = self.extract(dataloader)
            csv_path = osp.join(self.conf['eval_label_file_root'], eval_file_name)

            key_to_phy = dict(zip(names, phy))
            key_to_beh = dict(zip(names, beh))
            eer_11, thr_11, counts = evaluate_pairs(csv_path, key_to_phy)
            eer_kr, thr_kr, kr_counts = kr_evaluate(
                csv_path, key_to_phy, key_to_beh,
                top_k=self.top_k, id_position=self.id_position)

            results[task] = {'eer': eer_11, 'eer_kr': eer_kr}
            print(f'  [{task}] EER={eer_11 * 100:.2f}% (1:1, thr={thr_11:.4f}, '
                  f'{counts[0]}+{counts[1]} pairs)  |  '
                  f'EER_KR={eer_kr * 100:.2f}% (K={self.top_k}, thr={thr_kr:.4f}, '
                  f'{kr_counts["genuine"]}+{kr_counts["impostor"]})')

            if eer_kr < self.best_eer.get(task, 1.0):
                self.best_eer[task] = eer_kr
                self.best_epoch[task] = epoch
                if self.save_model:
                    os.makedirs(self.save_dir, exist_ok=True)
                    path = osp.join(self.save_dir, f'{task}_best.pth')
                    torch.save({'model': self.unwrapped().state_dict(),
                                'best_eer': self.best_eer[task],
                                'best_epoch': epoch}, path)
                    print(f'  saved {path}')

        self.model.train()
        return results
