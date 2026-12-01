"""Datasets for SCUT-DHGA style frame folders.

Expected layout (identical to the SSAF / SCUT-DHGA convention)::

    <frames_root>/<video_name>/0001.jpg, 0002.jpg, ...
    <train_label_file>:  video_name, identity, True|False
    <eval_label_file> :  video_name_1, video_name_2, 1|0

Conf keys used here: ``task_name``, ``modality``, ``frames_root``,
``train_label_file``, ``eval_label_file_root``, ``eval_label_files``,
``frames_per_video``, ``image_size``.

The datasets return frames as a ``(T, 3, H, W)`` float tensor in ``[0, 1]``.
ImageNet normalisation happens inside the model, so the same tensors can be
visualised directly.
"""

import csv
import os
import random
import re

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data.dataset import Dataset

IMAGE_EXTENSIONS = ('.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff')


def _natural_key(name):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', name)]


def list_frames(video_dir):
    """Sorted frame file names, ignoring anything that is not an image."""
    names = [n for n in os.listdir(video_dir)
             if os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS]
    names.sort(key=_natural_key)
    if not names:
        raise RuntimeError(f'no image frames in {video_dir}')
    return names


def get_slice_list(task_type, num_frames, sample_len, is_train):
    """Frame indices for one video.

    FG protocol: one contiguous window (random when training, centred when
    evaluating).  MG / UMG: TSN sampling, one frame per segment.
    """
    sample_len = min(sample_len, num_frames)
    if task_type == 'FG':
        if is_train:
            start = random.randint(0, max(0, num_frames - sample_len))
        else:
            start = max(0, (num_frames - sample_len) // 2)
        return list(range(start, start + sample_len))

    segment = num_frames // sample_len
    if is_train:
        return [i * segment + random.randrange(segment) for i in range(sample_len)]
    tick = num_frames / float(sample_len)
    return [int(tick / 2.0 + tick * i) for i in range(sample_len)]


def load_clip(video_dir, file_names, indices, size, is_train,
              rotate=None, flip=False, color=False, gray=False):
    """Read one clip; the geometric transform is shared by all frames."""
    frames = []
    for index in indices:
        with Image.open(os.path.join(video_dir, file_names[index])) as image:
            frames.append(image.convert('L' if gray else 'RGB'))

    if is_train and rotate is not None:
        frames = [TF.rotate(frame, rotate) for frame in frames]
    frames = [TF.resize(frame, [size, size]) for frame in frames]
    if is_train and flip:
        frames = [TF.hflip(frame) for frame in frames]
    if is_train and color:  # one factor set for the whole clip
        brightness = random.uniform(0.7, 1.3)
        contrast = random.uniform(0.7, 1.3)
        saturation = random.uniform(0.7, 1.3)
        frames = [TF.adjust_saturation(
            TF.adjust_contrast(TF.adjust_brightness(frame, brightness), contrast),
            saturation) for frame in frames]

    return torch.stack([TF.pil_to_tensor(frame).float() / 255.0 for frame in frames])


class _FrameDataset(Dataset):
    def __init__(self, conf, split):
        self.conf = conf
        self.split = split
        self.image_size = int(conf.get('image_size', 224))
        self.frames_per_video = int(conf.get('frames_per_video', 20))
        self.task_type = str(conf.get('task_name', 'FG'))[:2]

        modality = conf['modality']
        self.modalities = [modality] if isinstance(modality, str) else list(modality)
        frames_root = conf['frames_root']
        self.roots = [frames_root] if isinstance(frames_root, str) else list(frames_root)
        if len(self.roots) != len(self.modalities):
            raise ValueError('frames_root must give one directory per modality, '
                             f'got {len(self.roots)} and {len(self.modalities)}')

    def _build(self, video_names, labels=None):
        self.video_names = list(video_names)
        self.paths = {m: [os.path.join(root, name) for name in self.video_names]
                      for m, root in zip(self.modalities, self.roots)}
        # scan every frame directory once and reuse the file names afterwards
        self.files = {m: [list_frames(p) for p in paths] for m, paths in self.paths.items()}
        self.labels = labels
        lengths = [len(f) for f in self.files[self.modalities[0]]]
        print(f'[{self.split}] {len(self.video_names)} videos, frames '
              f'min/median/max = {min(lengths)}/{sorted(lengths)[len(lengths) // 2]}/'
              f'{max(lengths)}, modalities = {self.modalities}')

    def _clip(self, idx, is_train, rotate=None, flip=False):
        sample = {}
        for modality in self.modalities:
            indices = get_slice_list(self.task_type,
                                     len(self.files[modality][idx]),
                                     self.frames_per_video, is_train)
            sample[modality] = load_clip(
                self.paths[modality][idx], self.files[modality][idx], indices,
                self.image_size, is_train=is_train, rotate=rotate, flip=flip,
                color=(modality == 'RGB'), gray=(modality == 'mask'))
        return sample


class TrainDataset(_FrameDataset):
    def __init__(self, conf):
        super().__init__(conf, 'train')
        rows = []
        with open(conf['train_label_file']) as handle:
            for i, row in enumerate(csv.reader(handle)):
                if i == 0 or len(row) < 3:
                    continue
                if row[2] == 'False':        # only the samples marked True are used
                    continue
                rows.append((row[0], int(row[1])))

        name_to_class = {}
        labels = []
        for _, identity in rows:
            if identity not in name_to_class:
                name_to_class[identity] = len(name_to_class)
            labels.append(name_to_class[identity])

        self._build([name for name, _ in rows], labels)
        conf['classes_num'] = len(name_to_class)

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        sample = self._clip(idx, is_train=True,
                            rotate=random.uniform(-15.0, 15.0),
                            flip=random.random() < 0.5)
        batch = {'RGB': sample['RGB'], 'label': torch.tensor(self.labels[idx])}
        if 'mask' in sample:
            batch['mask'] = sample['mask']       # (T, 1, H, W)
        return batch


class EvalDataset(_FrameDataset):
    def __init__(self, conf, eval_label_file):
        super().__init__(conf, 'eval')
        self.eval_label_file = eval_label_file
        path = os.path.join(conf['eval_label_file_root'], eval_label_file)
        names = set()
        with open(path) as handle:
            for i, row in enumerate(csv.reader(handle)):
                if i > 0 and len(row) >= 2:
                    names.update(row[:2])
        self._build(sorted(names))

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        sample = self._clip(idx, is_train=False)
        batch = {'RGB': sample['RGB'], 'vid_name': self.video_names[idx]}
        if 'mask' in sample:
            batch['mask'] = sample['mask']
        return batch
