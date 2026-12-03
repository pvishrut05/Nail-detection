"""Train a small U-Net to segment the nail inside a crop.

    python train_unet.py                            trains on crops/
    python train_unet.py 120                        120 epochs instead
    python train_unet.py --data crops_pre \
                         --out nail_unet_pre.pt     pretrain on a public set
    python train_unet.py --init nail_unet_pre.pt    fine-tune on yours
    python train_unet.py 30 --data crops_pre \
                         --extra crops --out nail_unet_mix.pt
                                                    train on both at once

The classical methods reach a ceiling on this boundary: nail and skin differ
by a weak gradient at the cuticle, and a color model has nothing else to go
on. A network sees shape and texture too, which is what tells a nail from the
finger it sits on.

The crop does most of the work here as well. The network never searches an
image: every input is one upright nail at a known scale, so a small model
trained on a few hundred crops is enough, where full-frame segmentation would
need thousands of images.

Runs on Apple Silicon through the MPS backend. If the loss turns to NaN, pass
--cpu; MPS and float16 occasionally disagree.
"""

import glob
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import nail_landmarks as nl

CROP_DIR = "crops"
WEIGHTS = "nail_unet.pt"
FINE_LR = 4e-4
OWN_SHARE = 0.3
EPOCHS = 80
BATCH = 16
LR = 2e-3
BASE = 16


def option(flag, fallback=None):
    """Read --flag value from the command line."""
    if flag in sys.argv:
        spot = sys.argv.index(flag) + 1
        if spot < len(sys.argv):
            return sys.argv[spot]
    return fallback


def pick_device():
    if "--cpu" in sys.argv:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Crops(Dataset):
    """Nail crops and their masks, with augmentation on the training split.

    Augmentation matters more than usual here: a few hundred crops from eight
    clips is a small set, and without it the model memorises four hands.
    """

    def __init__(self, split, augment, root=CROP_DIR, extra=None, share=OWN_SHARE):
        self.images = sorted(glob.glob(os.path.join(root, split, "img", "*.png")))
        self.augment = augment

        # Fine-tuning a few hundred crops after thousands tends to undo the
        # pretraining: the small set is seen over and over and the model
        # forgets. Training on both at once, with the small set repeated
        # until it is `share` of the mix, keeps what the big set taught.
        if extra is not None:
            mine = sorted(glob.glob(os.path.join(extra, split, "img", "*.png")))
            if len(mine) > 0 and len(self.images) > 0:
                want = share * len(self.images) / max(1.0 - share, 1e-6)
                repeat = max(1, round(want / len(mine)))
                self.images = self.images + mine * repeat
                print(f"{split}: {len(mine)} own crops repeated {repeat}x "
                      f"alongside {len(self.images) - len(mine) * repeat} public")
            elif len(mine) > 0:
                self.images = mine

        if len(self.images) == 0:
            raise SystemExit(f"no crops in {root}/{split}. Run make_crops.py first.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        crop = cv2.imread(path)
        mask = cv2.imread(path.replace("/img/", "/msk/"), cv2.IMREAD_GRAYSCALE)

        if self.augment:
            crop, mask = self.jitter(crop, mask)

        x = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.float32(mask > 127))[None]
        return x, y

    def jitter(self, crop, mask):
        h, w = crop.shape[:2]

        if np.random.rand() < 0.5:
            crop, mask = cv2.flip(crop, 1), cv2.flip(mask, 1)

        # How much of the crop the nail fills is not a constant. It depends on
        # how MediaPipe sizes the palm and on how long this person's nails are
        # relative to it: measured across our own labelled groups the nail
        # fills about 25% of the crop in the videos and 43% in the stills. A
        # scale jitter narrower than that spread teaches the model one framing
        # and leaves it over-painting on the other.
        angle = np.random.uniform(-18, 18)
        scale = np.random.uniform(0.78, 1.30)
        shift = np.random.uniform(-0.08, 0.08, 2) * [w, h]
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        turn[:, 2] += shift
        crop = cv2.warpAffine(crop, turn, (w, h), borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, turn, (w, h), borderMode=cv2.BORDER_CONSTANT)

        # A hand held across the room gives a 40 px nail blown up to 128, while
        # training crops come from nails three or four times that. Throwing
        # resolution away at random teaches the model to cope with the
        # distance, which is otherwise the single biggest failure in use.
        if np.random.rand() < 0.5:
            shrink = np.random.uniform(0.25, 0.8)
            small = cv2.resize(crop, (max(8, round(w * shrink)), max(8, round(h * shrink))),
                               interpolation=cv2.INTER_AREA)
            crop = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        if np.random.rand() < 0.3:
            blur = np.random.choice([3, 5])
            crop = cv2.GaussianBlur(crop, (blur, blur), 0)

        # lighting and white balance vary more between clips than within one
        crop = np.clip(crop.astype(np.float32) * np.random.uniform(0.75, 1.25)
                       + np.random.uniform(-18, 18), 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + np.random.randint(-6, 7)) % 180
        crop = cv2.cvtColor(np.uint8(np.clip(hsv, 0, 255)), cv2.COLOR_HSV2BGR)

        return crop, mask


def block(inside, outside):
    return nn.Sequential(
        nn.Conv2d(inside, outside, 3, padding=1), nn.BatchNorm2d(outside), nn.ReLU(inplace=True),
        nn.Conv2d(outside, outside, 3, padding=1), nn.BatchNorm2d(outside), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Three down, three up. Small on purpose: the input is one nail."""

    def __init__(self, base=BASE):
        super().__init__()
        self.d1 = block(3, base)
        self.d2 = block(base, base * 2)
        self.d3 = block(base * 2, base * 4)
        self.mid = block(base * 4, base * 8)
        self.u3 = block(base * 8 + base * 4, base * 4)
        self.u2 = block(base * 4 + base * 2, base * 2)
        self.u1 = block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        m = self.mid(self.pool(c3))

        u = F.interpolate(m, size=c3.shape[2:], mode="bilinear", align_corners=False)
        u = self.u3(torch.cat([u, c3], 1))
        u = F.interpolate(u, size=c2.shape[2:], mode="bilinear", align_corners=False)
        u = self.u2(torch.cat([u, c2], 1))
        u = F.interpolate(u, size=c1.shape[2:], mode="bilinear", align_corners=False)
        u = self.u1(torch.cat([u, c1], 1))
        return self.out(u)


def dice_loss(logits, truth, eps=1.0):
    guess = torch.sigmoid(logits)
    hit = 2.0 * (guess * truth).sum((1, 2, 3)) + eps
    size = guess.sum((1, 2, 3)) + truth.sum((1, 2, 3)) + eps
    return (1.0 - hit / size).mean()


def iou_of(logits, truth):
    guess = (torch.sigmoid(logits) > 0.5).float()
    hit = (guess * truth).sum((1, 2, 3))
    union = ((guess + truth) > 0).float().sum((1, 2, 3))
    return (hit / union.clamp(min=1.0)).mean().item()


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else EPOCHS
    root = option("--data", CROP_DIR)
    out = option("--out", WEIGHTS)
    start_from = option("--init")
    extra = option("--extra")

    device = pick_device()
    print(f"device {device}, crops {nl.CROP_W}x{nl.CROP_H}, data {root}, out {out}")

    train = DataLoader(Crops("train", True, root, extra), batch_size=BATCH,
                       shuffle=True, drop_last=False)

    # score on our own crops when we have them: the public set's validation
    # split says nothing about the hands the demo will be pointed at
    val_root = extra if extra is not None else root
    val = DataLoader(Crops("val", False, val_root), batch_size=BATCH)
    print(f"validating on {val_root}/val")
    print(f"{len(train.dataset)} training crops, {len(val.dataset)} validation crops")

    model = UNet().to(device)

    # fine-tuning starts from the pretrained weights at a lower rate, so the
    # public set's shape knowledge survives the much smaller set that follows
    rate = LR
    if start_from is not None:
        model.load_state_dict(torch.load(start_from, map_location=device)["state"])
        rate = FINE_LR
        print(f"started from {start_from}, learning rate {rate}")

    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = 0.0

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
        sched.step()

        model.eval()
        scores = []
        with torch.no_grad():
            for x, y in val:
                scores.append(iou_of(model(x.to(device)), y.to(device)))
        score = float(np.mean(scores)) if len(scores) > 0 else 0.0

        if score > best:
            best = score
            torch.save({"state": model.state_dict(), "base": BASE,
                        "crop": [nl.CROP_W, nl.CROP_H]}, out)

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d}  loss {running / max(len(train), 1):.4f}  val IoU {score:.3f}"
                  f"{'  saved' if score == best else ''}")

    print(f"\nbest validation IoU {best:.3f}, weights in {out}")
    print("set METHOD = 'unet' in nail_recolor.py, or press t in nail_live.py")
