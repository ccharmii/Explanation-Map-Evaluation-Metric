import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchvision.models import resnet18, resnet34, resnet50, vgg16, vgg16_bn
from PIL import Image
import os

# -----------------------------
# Backbone Feature Extractor
# -----------------------------
class BackboneFeatureExtractor(nn.Module):
    """
    ResNet18/34/50의 layer3 (stride=16) 출력 또는
    VGG16(/BN)의 features 전체 (마지막 conv 블록, stride=32) 출력을 feature map으로 제공.
    - out_channels: 출력 채널 수 (resnet18/34=256, resnet50=1024, vgg16/BN=512)
    """
    def __init__(self, backbone_name='resnet18', pretrained=True):
        super().__init__()
        name = backbone_name.lower()

        if name in ['resnet18', 'resnet34', 'resnet50']:
            if name == 'resnet18':
                backbone = resnet18(pretrained=pretrained)
                self.out_channels = 256  # layer3 out ch
            elif name == 'resnet34':
                backbone = resnet34(pretrained=pretrained)
                self.out_channels = 256
            else:
                backbone = resnet50(pretrained=pretrained)
                self.out_channels = 1024

            # conv1..layer3 까지 (layer4 제외) → spatial 1/16
            self.stem = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                backbone.layer1, backbone.layer2, backbone.layer3
            )

        elif name in ['vgg16', 'vgg16_bn']:
            if name == 'vgg16':
                backbone = vgg16(pretrained=pretrained)
            else:
                backbone = vgg16_bn(pretrained=pretrained)
            # VGG features 전체 사용 (마지막 conv 블록) → spatial 1/32
            self.stem = backbone.features
            self.out_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone_name = name

    def forward(self, x):
        return self.stem(x)  # (B, C, H, W)


# -----------------------------
# Transformer / Slot / Model
# -----------------------------
class LightTransformerLayer(nn.Module):
    def __init__(self, dim=256, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout)
        )
    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class AreaBasedSlotAttention(nn.Module):
    def __init__(self, num_slots=4, dim=256, hidden_dim=128, num_iterations=3):
        super().__init__()
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.scale = dim ** -0.5

        self.slots_mu = nn.Parameter(torch.randn(1, num_slots, dim) * 0.1)
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, num_slots, dim))

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, dim))

    def forward(self, inputs):
        # inputs: (B, C, H, W) assumed after projection back to (B, dim, H, W)
        B, C, H, W = inputs.shape
        inputs = inputs.view(B, C, -1).permute(0, 2, 1)  # (B, HW, C)

        mu = self.slots_mu.expand(B, -1, -1)
        sigma = self.slots_log_sigma.exp().expand(B, -1, -1)
        slots = torch.normal(mu, sigma)  # (B, S, C)

        for _ in range(self.num_iterations):
            slots_prev = slots
            q = self.to_q(slots)               # (B, S, C)
            k = self.to_k(inputs)              # (B, HW, C)
            v = self.to_v(inputs)              # (B, HW, C)

            attn = torch.bmm(q, k.transpose(-1, -2)) * self.scale  # (B, S, HW)
            attn = F.softmax(attn, dim=-1)
            updates = torch.bmm(attn, v)       # (B, S, C)

            slots = self.gru(
                updates.view(-1, updates.shape[-1]),
                slots_prev.view(-1, slots_prev.shape[-1])
            )
            slots = slots.view(B, -1, slots.shape[-1])
            slots = slots + self.mlp(slots)

        return slots, attn.view(B, self.num_slots, H, W)


class HybridTCSlot(nn.Module):
    def __init__(self, num_classes=2, num_slots=4, dim=256, hidden_dim=128,
                 num_iterations=3, area_regularization_weight=0.1, backbone='resnet18'):
        super().__init__()
        self.num_slots = num_slots
        self.area_regularization_weight = area_regularization_weight

        # --- Backbone (ResNet/VGG 공통) ---
        self.feature_extractor = BackboneFeatureExtractor(backbone_name=backbone, pretrained=True)
        backbone_dim = self.feature_extractor.out_channels  # res18/34=256, res50=1024, vgg16=512

        # --- Token projection ---
        self.feature_projection = nn.Linear(backbone_dim, dim) if backbone_dim != dim else nn.Identity()

        # --- Global transformer over tokens ---
        self.global_transformer = LightTransformerLayer(dim=dim, num_heads=4)

        # --- Slot attention ---
        self.area_slot_attention = AreaBasedSlotAttention(
            num_slots=num_slots, dim=dim, hidden_dim=hidden_dim, num_iterations=num_iterations
        )

        # --- Slot weights (learnable) ---
        self.area_weights = nn.Parameter(torch.ones(num_slots) / num_slots)

        # --- Global pooling head (uses raw backbone feature) ---
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_fc = nn.Linear(backbone_dim, 64)

        # --- Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(dim * num_slots + 64, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def area_regularization_loss(self, attention_maps):
        # attention_maps: (B, S, H, W) with sum over HW roughly indicating area
        area_sizes = torch.sum(attention_maps, dim=[2, 3])           # (B, S)
        total_area = attention_maps.shape[2] * attention_maps.shape[3]
        area_ratios = area_sizes / total_area
        target_min, target_max = 0.05, 0.5
        penalty = F.relu(target_min - area_ratios) + F.relu(area_ratios - target_max)
        return torch.mean(penalty)

    def forward(self, x, return_attention=False, return_attention_loss=False):
        B = x.shape[0]

        # 1) Backbone feature map
        features = self.feature_extractor(x)          # (B, Cb, H, W)
        B, Cb, H, W = features.shape

        # 2) Tokens -> Transformer
        tokens = features.view(B, Cb, -1).permute(0, 2, 1)  # (B, HW, Cb)
        projected = self.feature_projection(tokens)         # (B, HW, dim)
        global_features = self.global_transformer(projected)  # (B, HW, dim)

        # 3) Reshape back to (B, dim, H, W) for slot attention
        dim = global_features.shape[-1]
        enhanced = global_features.permute(0, 2, 1).view(B, dim, H, W)

        # 4) Slot attention (area-based)
        area_slots, attention_maps = self.area_slot_attention(enhanced)  # slots: (B, S, dim)

        # 5) Slot weighting & flatten
        weights = F.softmax(self.area_weights, dim=0)              # (S,)
        weighted_slots = area_slots * weights.unsqueeze(0).unsqueeze(-1)
        slots_flat = weighted_slots.view(B, -1)                    # (B, S*dim)

        # 6) Global pooled feature (from raw backbone feature)
        pooled = self.global_pool(features).view(B, -1)            # (B, Cb)
        pooled_proj = self.global_fc(pooled)                       # (B, 64)

        # 7) Classification
        concat = torch.cat([slots_flat, pooled_proj], dim=1)
        logits = self.classifier(concat)

        attention_loss = 0
        if return_attention_loss:
            attention_loss = self.area_regularization_weight * self.area_regularization_loss(attention_maps)

        if return_attention:
            return logits, attention_loss, {
                'attention_maps': attention_maps,
                'area_weights': weights,
                'area_slots': area_slots
            }
        return logits, attention_loss


# -----------------------------
# Dataset / Transforms
# -----------------------------
class EmbryoDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        self.samples = []
        split_dir = os.path.join(data_dir, split)
        for label_name in ['failure','success']:
            label = 0 if label_name=='failure' else 1
            label_dir = os.path.join(split_dir, label_name)
            if os.path.exists(label_dir):
                for img_name in os.listdir(label_dir):
                    if img_name.lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff')):
                        self.samples.append((os.path.join(label_dir,img_name), label, img_name))
        self.samples.sort(key=lambda x:x[2])
        self.transform = transform
        print(f"Loaded {len(self.samples)} samples for {split} split")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path,label,_=self.samples[idx]
        img=Image.open(path).convert('RGB')
        if self.transform: img=self.transform(img)
        return img,label


def get_transforms(split='train', image_size=224):
    if split=='train':
        return transforms.Compose([
            transforms.Resize((image_size,image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size,image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
