import torch
import timm
from config import ARCH_REGISTRY


def load_fresh_backbone(arch_key: str, pretrained: bool = True, device: str = 'cuda'):
    cfg   = ARCH_REGISTRY[arch_key]
    model = timm.create_model(cfg['timm_model'], pretrained=pretrained, num_classes=0)
    model = model.to(device).eval()
    print(f"  Loaded {cfg['label']} | feat_dim={cfg['feat_dim']} | pretrained={pretrained}")
    return model, cfg['feat_dim']


def freeze_all(backbone: torch.nn.Module):
    for p in backbone.parameters():
        p.requires_grad = False
    print("  Backbone fully frozen.")


def unfreeze_last_stages(backbone: torch.nn.Module, arch_key: str):
    freeze_all(backbone)
    for name, p in backbone.named_parameters():
        if any(name.startswith(k) for k in ARCH_REGISTRY[arch_key]['stage2_keys']):
            p.requires_grad = True
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"  Unfrozen {n:,} params ({ARCH_REGISTRY[arch_key]['stage2_keys']}).")


def unfreeze_all(backbone: torch.nn.Module):
    for p in backbone.parameters():
        p.requires_grad = True
    n = sum(p.numel() for p in backbone.parameters())
    print(f"  Full backbone unfrozen — {n:,} params.")


def make_pt_optimizer(backbone: torch.nn.Module, lr: float):
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    if not trainable:
        return None
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)


def get_hook_module(backbone: torch.nn.Module, dotted_path: str):
    module = backbone
    for part in dotted_path.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module
