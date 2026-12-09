import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# --- CELL BOUNDARY ---

import os
import random

# ========= USER INPUT =========
folder_path = 'F:/new minor/dataset/minus' # 🔁 change this
images_to_keep = int(input("Enter number of images to keep: "))

# ========= IMAGE EXTENSIONS =========
image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

# ========= LOAD IMAGES =========
images = [f for f in os.listdir(folder_path) if f.lower().endswith(image_extensions)]

total_images = len(images)
print(f"\nTotal images found: {total_images}")

# ========= SAFETY CHECK =========
if images_to_keep >= total_images:
    print("⚠️ You requested more than available. No deletion performed.")
else:
    # Shuffle randomly
    random.shuffle(images)

    # Select images to keep
    keep_images = set(images[:images_to_keep])

    deleted_count = 0

    # Delete the rest
    for img in images:
        if img not in keep_images:
            os.remove(os.path.join(folder_path, img))
            deleted_count += 1

    print(f"\n✅ Done!")
    print(f"Kept: {images_to_keep}")
    print(f"Deleted: {deleted_count}")

# --- CELL BOUNDARY ---

import cv2
import numpy as np
import os

# ======================
# CONFIG
# ======================
INPUT_ROOT ="F:/more"        # <-- CHANGE THIS
OUTPUT_ROOT = "F:/yoyo finally"  # output folder
IMG_SIZE = 128
PADDING = 20   # space around symbol

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ======================
# IMAGE PROCESSING
# ======================
def process_image(img_path):
    img = cv2.imread(img_path, 0)

    if img is None:
        raise ValueError("Image not loaded")

    # 1. BINARIZE
    _, img = cv2.threshold(img, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. ENSURE WHITE BACKGROUND
    if np.mean(img) < 127:
        img = 255 - img

    # 3. NORMALIZE THICKNESS (BEST METHOD)
    kernel = np.ones((2, 2), np.uint8)

    img = cv2.erode(img, kernel, iterations=1)
    img = cv2.dilate(img, kernel, iterations=1)

    # 4. FIND SYMBOL (BOUNDING BOX)
    coords = cv2.findNonZero(255 - img)

    if coords is None:
        return np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 255

    x, y, w, h = cv2.boundingRect(coords)
    crop = img[y:y+h, x:x+w]

    # 5. RESIZE (KEEP ASPECT RATIO)
    scale = min((IMG_SIZE - PADDING) / w,
                (IMG_SIZE - PADDING) / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(crop, (new_w, new_h),
                         interpolation=cv2.INTER_AREA)

    # 6. CENTER IN 128x128
    canvas = np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 255

    x_offset = (IMG_SIZE - new_w) // 2
    y_offset = (IMG_SIZE - new_h) // 2

    canvas[y_offset:y_offset+new_h,
           x_offset:x_offset+new_w] = resized

    return canvas


# ======================
# PROCESS FULL DATASET
# ======================
for class_name in os.listdir(INPUT_ROOT):
    in_class_path = os.path.join(INPUT_ROOT, class_name)

    if not os.path.isdir(in_class_path):
        continue

    out_class_path = os.path.join(OUTPUT_ROOT, class_name)
    os.makedirs(out_class_path, exist_ok=True)

    print(f"Processing class: {class_name}")

    for img_name in os.listdir(in_class_path):
        img_path = os.path.join(in_class_path, img_name)

        try:
            processed = process_image(img_path)

            save_path = os.path.join(out_class_path, img_name)
            cv2.imwrite(save_path, processed)

        except Exception as e:
            print(f"Error in {img_path}: {e}")

print("\n✅ DONE: Dataset converted to clean 128x128 format!")

# --- CELL BOUNDARY ---

import cv2
import numpy as np
import os

def process_images_inverted(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith((".png", ".jpg", ".jpeg")):
            # 1. Load image and convert to Grayscale
            path = os.path.join(input_dir, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            
            # Ensure the digit is white on black background for processing
            if np.mean(img) > 127:
                img = cv2.bitwise_not(img)

            # 2. Find the bounding box and center the digit
            coords = cv2.findNonZero(img)
            x, y, w, h = cv2.boundingRect(coords)
            digit = img[y:y+h, x:x+w]

            canvas = np.zeros((128, 128), dtype=np.uint8)
            aspect_ratio = w / h
            if w > h:
                new_w = 80
                new_h = int(80 / aspect_ratio)
            else:
                new_h = 80
                new_w = int(80 * aspect_ratio)
            
            digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            y_offset = (128 - new_h) // 2
            x_offset = (128 - new_w) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit_resized

            # 3. THICKENING
            kernel = np.ones((5, 5), np.uint8)
            thick = cv2.dilate(canvas, kernel, iterations=2)
            thick = cv2.GaussianBlur(thick, (7, 7), 0)
            _, final_img = cv2.threshold(thick, 100, 255, cv2.THRESH_BINARY)

            # 4. Slight Rotation
            M = cv2.getRotationMatrix2D((64, 64), -15, 1)
            final_img = cv2.warpAffine(final_img, M, (128, 128))

            # --- 5. NEW STEP: INVERT COLORS ---
            # This line swaps all white pixels to black and all black pixels to white.
            # Your white '2' on black background becomes a black '2' on white background.
            final_img = cv2.bitwise_not(final_img)
            # -----------------------------------

            # Save result
            cv2.imwrite(os.path.join(output_dir, filename), final_img)
            print(f"Processed: {filename}")

# Usage
# Define your specific folder paths here
input_folder = "F:/yoyo finally/8"
output_folder = "F:/New folder (2)/8"

# Make sure the paths are correct!
# e.g., 'C:\\Users\\Name\\Desktop\\Input' on Windows
# or '/home/user/desktop/input' on macOS/Linux

process_images_inverted(input_folder, output_folder)


# --- CELL BOUNDARY ---

import cv2
import numpy as np
import os

def center_with_padding(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Set how much space you want around the object (in pixels)
    padding = 20 
    target_size = 128
    inner_size = target_size - (padding * 2) # This is 88 pixels

    for filename in os.listdir(input_dir):
        if filename.endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(input_dir, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            
            # 1. Invert so drawing is white, background is black
            is_white_bg = np.mean(img) > 127
            work_img = cv2.bitwise_not(img) if is_white_bg else img

            # 2. Find the drawing and crop it
            coords = cv2.findNonZero(work_img)
            if coords is None: continue
            x, y, w, h = cv2.boundingRect(coords)
            crop = work_img[y:y+h, x:x+w]

            # 3. Scale it down if it's too big for the "inner" area
            # This ensures the '-' or '+' doesn't touch the edges
            ratio = min(inner_size/w, inner_size/h)
            if ratio < 1: # Only shrink if it's actually larger than the safe zone
                new_w, new_h = int(w * ratio), int(h * ratio)
                crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                new_w, new_h = w, h

            # 4. Create the final 128x128 canvas
            canvas = np.zeros((target_size, target_size), dtype=np.uint8)

            # 5. Place it exactly in the middle
            start_x = (target_size - new_w) // 2
            start_y = (target_size - new_h) // 2
            canvas[start_y:start_y+new_h, start_x:start_x+new_w] = crop

            # 6. Final Invert (Black drawing on White background)
            final_img = cv2.bitwise_not(canvas)

            cv2.imwrite(os.path.join(output_dir, filename), final_img)
            print(f"Fixed and Centered: {filename}")

# Usage
input_folder ="F:/x/x (2)/x"
output_folder = "F:/x/x (2)/new x"

center_with_padding(input_folder, output_folder)




# --- CELL BOUNDARY ---

import os
import random
import shutil
from tqdm import tqdm

dataset_dir = r"F:\new minor\dataset"
output_dir = r"F:\new minor\dataset_split"

train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

image_extensions = (".png", ".jpg", ".jpeg", ".bmp")

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

classes = os.listdir(dataset_dir)

for cls in classes:

    class_path = os.path.join(dataset_dir, cls)

    if not os.path.isdir(class_path):
        continue

    images = [f for f in os.listdir(class_path) if f.lower().endswith(image_extensions)]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    for img in tqdm(train_images, desc=f"Train {cls}"):
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(output_dir, "train", cls, img)
        )

    for img in tqdm(val_images, desc=f"Val {cls}"):
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(output_dir, "val", cls, img)
        )

    for img in tqdm(test_images, desc=f"Test {cls}"):
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(output_dir, "test", cls, img)
        )

print("Dataset split completed!")

# --- CELL BOUNDARY ---

# ================================
# CELL 1 — FINAL MODEL (SYMBOLNET V2+)
# ================================

import torch
import torch.nn as nn

torch.set_float32_matmul_precision('high')


# ─────────────────────────────────────────────
# SE BLOCK (Attention)
# ─────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class SymbolNetV2(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()

        # ---------- BLOCK 1 ----------
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.15)
        )

        # ---------- BLOCK 2 ----------
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.15)
        )

        # ---------- BLOCK 3 ----------
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        # ---------- BLOCK 4 (with SE Attention) ----------
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            SEBlock(256),  # 🔥 attention boost

            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        # ---------- Dual Pooling ----------
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)

        # ---------- CLASSIFIER ----------
        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

        self._init_weights()


    # ─────────────────────────────────────────
    # FORWARD
    # ─────────────────────────────────────────
    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        avg = self.gap(x)
        max_ = self.gmp(x)

        x = torch.cat([avg, max_], dim=1)

        x = self.classifier(x)
        return x


    # ─────────────────────────────────────────
    # WEIGHT INITIALIZATION
    # ─────────────────────────────────────────
    def _init_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)


# ─────────────────────────────────────────────
# DEVICE SETUP
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ─────────────────────────────────────────────
# CREATE MODEL
# ─────────────────────────────────────────────
model = SymbolNetV2(num_classes=13).to(device)


# ─────────────────────────────────────────────
# SANITY CHECK
# ─────────────────────────────────────────────
model.eval()

dummy = torch.randn(2, 1, 128, 128).to(device)
out = model(dummy)

print("Output shape:", out.shape)

model.train()

# --- CELL BOUNDARY ---

# ================================
# CELL 2 — FINAL TRAINING + METRICS PIPELINE
# ================================

import os
import json
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# ── Performance ─────────────────────────────
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True

# ── Paths ──────────────────────────────────
TRAIN_DIR ="F:/new minor/dataset_split/train"
VAL_DIR   = "F:/new minor/dataset_split/val"
TEST_DIR  = "F:/new minor/dataset_split/test"

SAVE_DIR  ="F:/new minor/MODEL"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Device ─────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {device}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print()

# ── Thickness Augmentation ─────────────────
def thickness_aug(img):
    img = np.array(img)
    kernel = np.ones((2,2), np.uint8)

    if np.random.rand() < 0.5:
        img = cv2.dilate(img, kernel, iterations=1)
    else:
        img = cv2.erode(img, kernel, iterations=1)

    return img

# ── Transforms ─────────────────────────────
train_transforms = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),
    transforms.RandomAffine(degrees=0, translate=(0.05,0.05), scale=(0.98,1.02)),
    transforms.Lambda(thickness_aug),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

val_transforms = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

# ── Dataset ────────────────────────────────
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
val_dataset   = datasets.ImageFolder(VAL_DIR, transform=val_transforms)
test_dataset  = datasets.ImageFolder(TEST_DIR, transform=val_transforms)

NUM_WORKERS = 0 if os.name == 'nt' else 4

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)

val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True)

# ── Class Mapping ──────────────────────────
idx_to_class = {v:k for k,v in train_dataset.class_to_idx.items()}

print("Classes:", train_dataset.classes)
print("Train:", len(train_dataset), " Val:", len(val_dataset), " Test:", len(test_dataset))
print()

# ── Loss / Optimizer ───────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,
    weight_decay=5e-5
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=30,
    eta_min=1e-5
)

# ── Mixed Precision ────────────────────────
use_amp = device.type == 'cuda'
scaler = torch.amp.GradScaler(enabled=use_amp)

# ── History ───────────────────────────────
history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "lr": []
}

# ── Train ─────────────────────────────────
def train_epoch():
    model.train()
    total_loss = 0
    correct = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    return total_loss/len(train_loader), correct/len(train_dataset)

# ── Eval ──────────────────────────────────
def eval_epoch(loader):
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

    return total_loss/len(loader), correct/len(loader.dataset)

# ── Training Loop ─────────────────────────
EPOCHS = 18
best_val_acc = 0
patience = 10
no_improve = 0

print("Starting Training\n" + "="*70)

for epoch in range(EPOCHS):

    train_loss, train_acc = train_epoch()
    val_loss, val_acc = eval_epoch(val_loader)

    scheduler.step()
    lr = optimizer.param_groups[0]['lr']

    # save history
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["lr"].append(lr)

    # save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve = 0

        torch.save({
            "model_state": model.state_dict(),
            "idx_to_class": idx_to_class,
            "history": history,
            "best_val_acc": best_val_acc,
            "epoch": epoch + 1
        }, os.path.join(SAVE_DIR, "best.pth"))

        flag = " saved"
    else:
        no_improve += 1
        flag = ""

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train {train_acc*100:.2f}% | "
        f"Val {val_acc*100:.2f}% | "
        f"LR {lr:.2e}{flag}"
    )

    if no_improve >= patience:
        print("\nEarly stopping triggered")
        break

# ── TEST + SAVE PREDICTIONS ───────────────
print("\nEvaluating on test set...")

checkpoint = torch.load(os.path.join(SAVE_DIR, "best.pth"), map_location=device)
model.load_state_dict(checkpoint["model_state"])

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = outputs.argmax(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = np.mean(np.array(all_preds) == np.array(all_labels))
print(f"Test Accuracy: {test_acc*100:.2f}%")

# save everything
torch.save({
    "model_state": model.state_dict(),
    "idx_to_class": idx_to_class,
    "history": history,
    "test_preds": all_preds,
    "test_labels": all_labels
}, os.path.join(SAVE_DIR, "final_model.pth"))

with open(os.path.join(SAVE_DIR, "history.json"), "w") as f:
    json.dump(history, f, indent=4)

print("\n✅ EVERYTHING SAVED")
print("Model:", SAVE_DIR)
print("History:", "history.json")
print("Predictions saved for confusion matrix")

# --- CELL BOUNDARY ---

# ==============================
# CELL 3 — LOAD FINAL MODEL (CORRECT)
# ==============================

import torch
import torch.nn as nn
import os

# ── Path ─────────────────────────────
SAVE_DIR = "F:/new minor/MODEL"
MODEL_PATH = os.path.join(SAVE_DIR, "best.pth")

# ── Device ───────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# ─────────────────────────────────────
# SE BLOCK (same as training)
# ─────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# ─────────────────────────────────────
# MODEL (MUST MATCH TRAINING)
# ─────────────────────────────────────
class SymbolNetV2(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            SEBlock(256),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        avg = self.gap(x)
        max_ = self.gmp(x)
        x = torch.cat([avg, max_], dim=1)

        x = self.classifier(x)
        return x


# ─────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────
model = SymbolNetV2(num_classes=13).to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# ── Class mapping ─────────────────────
idx_to_class = checkpoint["idx_to_class"]

print("✅ Model loaded successfully")
print("Classes:", idx_to_class)

# --- CELL BOUNDARY ---

# ==============================
# FINAL EVALUATION (HIGH PRECISION PLOTS)
# ==============================

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

# ── Paths ─────────────────────────────
SAVE_DIR = "F:/new minor/MODEL"
MODEL_PATH = os.path.join(SAVE_DIR, "best.pth")
HISTORY_PATH = os.path.join(SAVE_DIR, "history.json")
TEST_DIR = "F:/new minor/dataset_split/test"

# ── Device ────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ── Load Model ────────────────────────
model = SymbolNetV2(num_classes=13).to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# ── Load History ──────────────────────
with open(HISTORY_PATH, "r") as f:
    history = json.load(f)

epochs = list(range(1, len(history["train_acc"]) + 1))

# =========================
# 📊 ACCURACY + LOSS PLOTS
# =========================
plt.figure(figsize=(12,5))

# -------- Accuracy (ULTRA ZOOM) --------
plt.subplot(1,2,1)

plt.plot(epochs, history["train_acc"], label="Train", linewidth=2)
plt.plot(epochs, history["val_acc"], label="Validation", linewidth=2)

# 🔥 Custom ticks (your requirement)
y_ticks = np.arange(0.996, 1.001, 0.001)
plt.yticks(y_ticks)

plt.ylim(0.996, 1.0005)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Epoch (Fine Scale)")
plt.legend()
plt.grid(True)

# -------- Loss (AUTO ZOOM) --------
plt.subplot(1,2,2)

plt.plot(epochs, history["train_loss"], label="Train", linewidth=2)
plt.plot(epochs, history["val_loss"], label="Validation", linewidth=2)

# auto zoom around loss values
min_loss = min(history["val_loss"])
max_loss = max(history["train_loss"])

plt.ylim(min_loss * 0.9, max_loss * 1.1)

# fine ticks
loss_ticks = np.linspace(min_loss, max_loss, 6)
plt.yticks(loss_ticks)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch (Fine Scale)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# =========================
# 📦 LOAD TEST DATA
# =========================
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

class_names = test_dataset.classes

# =========================
# 🔍 PREDICTIONS
# =========================
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)
        outputs = model(images)

        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# =========================
# 🔥 CONFUSION MATRIX (RAW)
# =========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12,10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (Counts)")
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

# =========================
# 🔥 NORMALIZED CONFUSION MATRIX
# =========================
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(12,10))

sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".3f",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Normalized Confusion Matrix")
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

# =========================
# 📋 CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")

print(classification_report(
    all_labels,
    all_preds,
    target_names=class_names,
    digits=4
))

# --- CELL BOUNDARY ---

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =========================
# METRICS
# =========================
accuracy = accuracy_score(all_labels, all_preds)

precision_macro = precision_score(all_labels, all_preds, average='macro')
recall_macro    = recall_score(all_labels, all_preds, average='macro')
f1_macro        = f1_score(all_labels, all_preds, average='macro')

precision_weighted = precision_score(all_labels, all_preds, average='weighted')
f1_weighted        = f1_score(all_labels, all_preds, average='weighted')

labels = [
    "Accuracy",
    "Precision\n(Macro)",
    "Recall\n(Macro)",
    "F1\n(Macro)",
    "Precision\n(Weighted)",
    "F1\n(Weighted)"
]

values = [
    accuracy,
    precision_macro,
    recall_macro,
    f1_macro,
    precision_weighted,
    f1_weighted
]

# =========================
# PLOT (OPTIMIZED)
# =========================
plt.figure(figsize=(10,6))

colors = plt.cm.Blues(np.linspace(0.6, 0.9, len(values)))

bars = plt.bar(labels, values, color=colors)

# Value labels (4 decimal)
for bar, val in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        val + 0.0003,
        f"{val:.4f}",
        ha='center',
        fontsize=11,
        fontweight='bold'
    )

# 🔥 ZOOMED SCALE (IMPORTANT)
plt.ylim(0.95, 1.005)

# Fine ticks
plt.yticks(np.arange(0.95, 1.001, 0.005))

plt.ylabel("Score")
plt.title("Validation Set Performance Metrics (High Precision)")

plt.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()

# --- CELL BOUNDARY ---

import os
import json
import matplotlib.pyplot as plt

SAVE_DIR = 'F:/new minor/MODEL'
HISTORY_PATH = os.path.join(SAVE_DIR, "history.json")

# ------------------------------
# Load history
# ------------------------------
with open(HISTORY_PATH, "r") as f:
    history = json.load(f)

train_acc  = history["train_acc"]
val_acc    = history["val_acc"]
train_loss = history["train_loss"]
val_loss   = history["val_loss"]

epochs = list(range(1, len(train_acc)+1))

# ------------------------------
# Find BEST epoch automatically
# ------------------------------
best_idx = val_acc.index(max(val_acc))
best_epoch = best_idx + 1

print(f"Best Epoch: {best_epoch}")
print(f"Best Val Acc: {val_acc[best_idx]*100:.2f}%")

# ------------------------------
# Plot
# ------------------------------
plt.figure(figsize=(12,5))

# ======================
# Accuracy Plot
# ======================
plt.subplot(1,2,1)

plt.plot(epochs, train_acc, label="Train Accuracy", linewidth=2)
plt.plot(epochs, val_acc, label="Validation Accuracy", linewidth=2)

plt.scatter(best_epoch, val_acc[best_idx], s=120, label="Best Epoch")
plt.axvline(best_epoch, linestyle="--", alpha=0.6)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Epoch")

plt.legend()
plt.grid(True)

# ======================
# Loss Plot
# ======================
plt.subplot(1,2,2)

plt.plot(epochs, train_loss, label="Train Loss", linewidth=2)
plt.plot(epochs, val_loss, label="Validation Loss", linewidth=2)

plt.scatter(best_epoch, val_loss[best_idx], s=120, label="Best Epoch")
plt.axvline(best_epoch, linestyle="--", alpha=0.6)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --- CELL BOUNDARY ---

from torchsummary import summary

# Make sure the model is on CPU or GPU before summary
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SymbolNet(num_classes=19).to(device)

# Show summary for input size (1 channel, 128x128)
summary(model, input_size=(1, 128, 128))

# --- CELL BOUNDARY ---

import cv2
import numpy as np
import os
import shutil
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# =====================================================================
#  VALID SYMBOLS: x, +, -, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
#  No equals sign, no superscripts, no fractions.
# =====================================================================

# =====================================================================
#  PREPROCESSING
# =====================================================================
def preprocess_symbol(crop_binary, cnn_size=128, padding=4,
                      thin=True, is_minus=False):
    """
    crop_binary : binary crop  (symbol=255, background=0)
    Returns     : cnn_size×cnn_size uint8, white bg, black symbol
    """
    crop = 255 - crop_binary
    _, crop = cv2.threshold(crop, 127, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(255 - crop)
    if coords is None:
        return np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255

    rx, ry, rw, rh = cv2.boundingRect(coords)
    x1 = max(rx - padding, 0);  y1 = max(ry - padding, 0)
    x2 = min(rx + rw + padding, crop.shape[1])
    y2 = min(ry + rh + padding, crop.shape[0])
    crop = crop[y1:y2, x1:x2]

    # Skip thinning for minus — its stroke is already 2-4 px thin
    if thin and not is_minus:
        sym = 255 - crop
        k   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        sym = cv2.erode(sym, k, iterations=1)
        crop = 255 - sym

    h_c, w_c = crop.shape
    if h_c == 0 or w_c == 0:
        return np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255

    target  = int(cnn_size * 0.80)
    scale   = min(target / w_c, target / h_c)
    new_w   = max(int(w_c * scale), 1)
    new_h   = max(int(h_c * scale), 1)
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    inv = 255 - resized
    M   = cv2.moments(inv)
    cx  = int(M["m10"] / M["m00"]) if M["m00"] > 0 else new_w // 2
    cy  = int(M["m01"] / M["m00"]) if M["m00"] > 0 else new_h // 2

    canvas = np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255
    x_off  = cnn_size // 2 - cx
    y_off  = cnn_size // 2 - cy

    sx1 = max(0, -x_off);  sy1 = max(0, -y_off)
    sx2 = min(new_w, cnn_size - x_off)
    sy2 = min(new_h, cnn_size - y_off)
    dx1 = max(0, x_off);   dy1 = max(0, y_off)
    dx2 = dx1 + (sx2 - sx1)
    dy2 = dy1 + (sy2 - sy1)

    if dx2 > dx1 and dy2 > dy1:
        canvas[dy1:dy2, dx1:dx2] = resized[sy1:sy2, sx1:sx2]

    return canvas


# =====================================================================
#  MINUS / DASH DETECTOR
#  A minus is very wide relative to its (tiny) height.
# =====================================================================
def is_minus_sign(w, h, area, med_h):
    if h == 0:
        return False
    return (
        w / h    > 2.5   and   # clearly wider than tall
        h        < med_h * 0.45 and   # shorter than half a normal symbol
        w        > med_h * 0.40 and   # wide enough to be intentional
        area     > 20              # not a speck
    )


# =====================================================================
#  PLUS DETECTOR
#  A plus has roughly equal width and height (aspect ~1),
#  and is taller than a minus but can be a bit shorter than a digit.
# =====================================================================
def is_plus_sign(w, h, area, med_h):
    if h == 0:
        return False
    aspect = w / h
    return (
        0.6 < aspect < 1.6   and   # roughly square
        h > med_h * 0.35     and   # not tiny
        area > 40
    )


# =====================================================================
#  IoU OVERLAP REMOVAL  — keeps the larger box
# =====================================================================
def bbox_iou(a, b):
    ix1 = max(a["x"], b["x"]);  iy1 = max(a["y"], b["y"])
    ix2 = min(a["x"]+a["w"], b["x"]+b["w"])
    iy2 = min(a["y"]+a["h"], b["y"]+b["h"])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = a["w"]*a["h"] + b["w"]*b["h"] - inter
    return inter / union if union > 0 else 0.0

def remove_overlapping(syms, iou_thresh=0.35):
    syms = sorted(syms, key=lambda s: s["w"]*s["h"], reverse=True)
    keep = []
    for s in syms:
        if not any(bbox_iou(s, k) > iou_thresh for k in keep):
            keep.append(s)
    return keep


# =====================================================================
#  MAIN
# =====================================================================
Tk().withdraw()
print("Select an image file...")
image_path = askopenfilename(
    title="Select Image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
)
if not image_path:
    print("No file selected. Exiting.")
    exit()

# ---------- Parameters ----------
save_dir   = "F:/new minor/MODEL/symbols"
cnn_size   = 128
padding    = 4
thin       = True
TARGET_DIM = 800          # longest edge scaled to this (aspect preserved)

MIN_AREA   = 30
MIN_WIDTH  = 6
MIN_HEIGHT = 2

# ---------- Reset output ----------
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(save_dir, exist_ok=True)

# ---------- Load & resize (aspect-preserving) ----------
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print(f"Cannot read {image_path}")
    exit()

h0, w0  = img.shape
sf      = TARGET_DIM / max(h0, w0)
IMG_W   = int(w0 * sf)
IMG_H   = int(h0 * sf)
img     = cv2.resize(img, (IMG_W, IMG_H))

# ---------- Binarize ----------
blur   = cv2.GaussianBlur(img, (5, 5), 0)
binary = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    21, 10
)

# Remove isolated noise pixels before connected-component analysis
nk     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, nk)

# ---------- Connected Components ----------
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
    binary, connectivity=8
)

raw = []
for i in range(1, num_labels):
    x, y, w, h, area = (int(v) for v in stats[i])
    if area < MIN_AREA or w < MIN_WIDTH or h < MIN_HEIGHT:
        continue
    raw.append({"x": x, "y": y, "w": w, "h": h, "area": area})

if not raw:
    print("No symbols found.")
    exit()

# ---------- Classify each blob ----------
med_h   = float(np.median([s["h"] for s in raw]))
symbols = []

for s in raw:
    x, y, w, h, area = s["x"], s["y"], s["w"], s["h"], s["area"]

    # --- Minus: check first (very flat, short) ---
    if is_minus_sign(w, h, area, med_h):
        symbols.append({"x": x, "y": y, "w": w, "h": h,
                        "is_minus": True, "is_plus": False})
        continue

    # --- Drop blobs too short to be any valid symbol ---
    # (No superscripts, no fractions — so we can afford a tighter cut)
    if h < med_h * 0.25:
        print(f"  Drop tiny blob  x={x} y={y} w={w} h={h}")
        continue

    # --- Plus: roughly square, moderate size ---
    if is_plus_sign(w, h, area, med_h):
        symbols.append({"x": x, "y": y, "w": w, "h": h,
                        "is_minus": False, "is_plus": True})
        continue

    # --- Everything else: digit or x ---
    symbols.append({"x": x, "y": y, "w": w, "h": h,
                    "is_minus": False, "is_plus": False})

# ---------- De-duplicate & sort left-to-right ----------
symbols = remove_overlapping(symbols, iou_thresh=0.35)
symbols = sorted(symbols, key=lambda s: s["x"])

# ---------- Extract, preprocess, save ----------
debug            = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
processed_images = []

for i, s in enumerate(symbols):
    x, y, w, h = s["x"], s["y"], s["w"], s["h"]

    # Color coding: green=minus, blue=plus, red=digit/x
    if s["is_minus"]:
        color = (0, 200, 0)
        lbl   = "−"
    elif s["is_plus"]:
        color = (255, 100, 0)
        lbl   = "+"
    else:
        color = (0, 0, 255)
        lbl   = str(i)

    cv2.rectangle(debug, (x, y), (x+w, y+h), color, 2)
    cv2.putText(debug, lbl, (x, max(y-5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    x1 = max(x - padding, 0);  y1 = max(y - padding, 0)
    x2 = min(x + w + padding, IMG_W)
    y2 = min(y + h + padding, IMG_H)
    crop = binary[y1:y2, x1:x2]

    if crop.size == 0:
        print(f"  Warning: empty crop for symbol {i}, skipped.")
        continue

    if s["is_minus"]:
        # Synthetic clean minus — avoids wavy/tilted strokes fooling the model
        canvas = np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255
        bar_h  = max(4, cnn_size // 16)          # bar thickness
        bar_w  = int(cnn_size * 0.55)            # bar width  (55% of canvas)
        cy_    = cnn_size // 2
        cx_    = cnn_size // 2
        y1_    = cy_ - bar_h // 2
        y2_    = cy_ + bar_h // 2
        x1_    = cx_ - bar_w // 2
        x2_    = cx_ + bar_w // 2
        canvas[y1_:y2_, x1_:x2_] = 0            # draw black bar
    else:
        canvas = preprocess_symbol(
            crop, cnn_size=cnn_size, padding=padding,
            thin=thin, is_minus=False
        )

    cv2.imwrite(os.path.join(save_dir, f"{i:03d}.png"), canvas)
    processed_images.append(canvas)

# ---------- Display ----------
cv2.imshow("1. Detection  (green=minus  blue=plus  red=digit/x)", debug)

if processed_images:
    strip = np.hstack(processed_images)
    cv2.imshow("2. Sequence Sent to Model", strip)
    cv2.imwrite("final_sequence_strip.png", strip)

print("\nSymbol breakdown:")
for i, s in enumerate(symbols):
    kind = "MINUS" if s["is_minus"] else ("PLUS" if s["is_plus"] else "digit/x")
    print(f"  {i:03d}: x={s['x']} y={s['y']} w={s['w']} h={s['h']}  [{kind}]")

print(f"\n{len(symbols)} symbols saved to {save_dir}")
cv2.waitKey(0)
cv2.destroyAllWindows()

# --- CELL BOUNDARY ---

# ==============================
# CELL 4 — SYMBOL PREDICTION (FINAL)
# ==============================

import os
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

# ------------------------------
# PATHS
# ------------------------------
MODEL_PATH = "F:/new minor/MODEL/best.pth"
SYMBOL_FOLDER = "F:/new minor/MODEL/symbols"

# ------------------------------
# DEVICE
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ------------------------------
# LOAD MODEL (already defined in Cell 3)
# ------------------------------
checkpoint = torch.load(MODEL_PATH, map_location=device)

model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

idx_to_class = checkpoint["idx_to_class"]

print("\nLoaded Classes:")
for i in idx_to_class:
    print(i, "->", idx_to_class[i])

# ------------------------------
# THICKNESS NORMALIZATION (match training)
# ------------------------------
def normalize_thickness(img):
    img = np.array(img)

    # Apply BOTH operations lightly (balanced)
    kernel = np.ones((2,2), np.uint8)
    img = cv2.dilate(img, kernel, iterations=1)
    img = cv2.erode(img, kernel, iterations=1)

    return Image.fromarray(img)

# ------------------------------
# TRANSFORM (MATCH TRAINING)
# ------------------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128,128)),

    transforms.Lambda(normalize_thickness),

    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

# ------------------------------
# SORT FILES
# ------------------------------
files = sorted(os.listdir(SYMBOL_FOLDER))
files = [f for f in files if f.lower().endswith(".png")]

print("\nTotal symbols:", len(files))

# ------------------------------
# PREDICTION LOOP
# ------------------------------
equation = ""

for file in files:

    path = os.path.join(SYMBOL_FOLDER, file)

    img = Image.open(path)

    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)

        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    symbol = idx_to_class[pred.item()]
    confidence = conf.item()

    equation += symbol

    print(f"{file} -> {symbol} ({confidence:.2f})")

# ------------------------------
# FINAL RESULT
# ------------------------------
print("\n==============================")
print("Predicted Equation:")
print(equation)
print("==============================")

# --- CELL BOUNDARY ---

# ==============================
# CELL 5 — FINAL DERIVATIVE ENGINE
# ==============================

import re
from collections import defaultdict

print("\nOriginal Predicted Equation:")
print(equation)


# ------------------------------
# CLEAN EQUATION
# ------------------------------
def clean_equation(expr):

    expr = expr.replace(" ", "")

    # Convert x2 → x^2, x3 → x^3
    expr = re.sub(r'x(\d)', r'x^\1', expr)

    # Fix duplicates like xx → x^2
    expr = expr.replace("xx", "x^2")

    # Fix signs
    expr = expr.replace("--", "+")
    expr = expr.replace("+-", "-")

    return expr


# ------------------------------
# SPLIT TERMS
# ------------------------------
def parse_expression(expr):
    expr = expr.replace("-", "+-")
    terms = expr.split("+")
    return [t for t in terms if t != ""]


# ------------------------------
# DERIVATIVE RULE
# ------------------------------
def derivative_term(term):

    # constant
    if 'x' not in term:
        return (0, 0)  # (coeff, power)

    # ax^n
    match = re.fullmatch(r"(-?\d*)x\^(\d+)", term)
    if match:
        a = match.group(1)
        n = int(match.group(2))

        if a in ("", "+"):
            a = 1
        elif a == "-":
            a = -1
        else:
            a = int(a)

        return (a * n, n - 1)

    # ax
    match = re.fullmatch(r"(-?\d*)x", term)
    if match:
        a = match.group(1)

        if a in ("", "+"):
            a = 1
        elif a == "-":
            a = -1
        else:
            a = int(a)

        return (a, 0)

    # x^n
    match = re.fullmatch(r"x\^(\d+)", term)
    if match:
        n = int(match.group(1))
        return (n, n - 1)

    # x
    if term == "x":
        return (1, 0)

    return (0, 0)


# ------------------------------
# COMBINE LIKE TERMS
# ------------------------------
def combine_terms(terms):

    combined = defaultdict(int)

    for coeff, power in terms:
        combined[power] += coeff

    return combined


# ------------------------------
# BUILD FINAL EXPRESSION
# ------------------------------
def build_expression(combined):

    result = []

    for power in sorted(combined.keys(), reverse=True):
        coeff = combined[power]

        if coeff == 0:
            continue

        if power == 0:
            term = f"{coeff}"
        elif power == 1:
            term = f"{coeff}x"
        else:
            term = f"{coeff}x^{power}"

        result.append(term)

    expr = "+".join(result)

    # Clean signs
    expr = expr.replace("+-", "-")

    return expr


# ------------------------------
# MAIN FUNCTION
# ------------------------------
def compute_derivative(expr):

    expr = clean_equation(expr)
    terms = parse_expression(expr)

    derived_terms = []

    for t in terms:
        derived_terms.append(derivative_term(t))

    combined = combine_terms(derived_terms)

    final_expr = build_expression(combined)

    return expr, final_expr


# ==============================
# RUN
# ==============================
cleaned_expr, derivative_result = compute_derivative(equation)

print("\n==============================")
print("Cleaned Equation :", cleaned_expr)
print("Derivative       :", derivative_result)
print("==============================")

# --- CELL BOUNDARY ---

