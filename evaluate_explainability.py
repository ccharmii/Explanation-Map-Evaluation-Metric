#!/usr/bin/env python3
"""
Explainability Evaluation for HybridTCSlot Models
- IAUC / DAUC: Insertion/Deletion curves
- Infidelity / Sensitivity: Perturbation-based metrics

Using ORIGINAL SCOUTER evaluation metrics with compatible wrapper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import argparse
import os
import json
import random
from PIL import Image
from tqdm import tqdm

from model import HybridTCSlot, EmbryoDataset, get_transforms
from metrics.iauc_dauc import calc_iauc_and_dauc
from metrics.infidelity_sensitivity import calc_infid_and_sens


# ============ Reproducibility Setup ============
def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Additional reproducibility settings
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ============ Model Wrapper for Evaluation ============
class ExplainableModelWrapper(nn.Module):
    """
    Wraps HybridTCSlot to match SCOUTER-style interface for evaluation metrics.
    
    - forward(x, softmax=False) -> (logits, expl_map) tuple
    - forward(x, softmax=True) -> probs (for IAUC/DAUC)
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, softmax=False):
        if softmax:
            logits, _ = self.model(x, return_attention_loss=False)
            return F.softmax(logits, dim=1)
        else:
            logits, _ = self.model(x, return_attention_loss=False)
            expl_map = self.get_explanation(x)
            return (logits, expl_map)

    def get_explanation(self, x):
        """
        Extract explanation map from attention mechanism.
        Returns: (B, 224, 224) in [0,1] range
        """
        logits, _, attn_dict = self.model(
            x, return_attention=True, return_attention_loss=False
        )
        attn_maps = attn_dict['attention_maps']  # (B, S, H, W)
        weights = attn_dict['area_weights']      # (S,)

        # Weighted combination
        weighted = torch.einsum('bshw,s->bhw', attn_maps, weights)

        # Upscale to input resolution
        target_size = x.shape[-2:]  # (224, 224)
        if weighted.shape[-2:] != target_size:
            weighted = F.interpolate(
                weighted.unsqueeze(1), size=target_size,
                mode='bilinear', align_corners=False
            ).squeeze(1)

        # Per-sample min-max normalization to [0,1]
        B = weighted.size(0)
        for b in range(B):
            vmin = weighted[b].min()
            vmax = weighted[b].max()
            if (vmax - vmin) > 1e-8:
                weighted[b] = (weighted[b] - vmin) / (vmax - vmin)
            else:
                weighted[b] = torch.zeros_like(weighted[b])

        return weighted


# ============ Explanation Map Generation ============
def generate_explanation_maps(model, dataloader, save_dir, device):
    """Generate and save explanation maps as PNG files with better visualization."""
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'heatmaps'), exist_ok=True)  # 컬러맵용
    
    model.eval()
    all_maps, all_names = [], []

    print("Generating explanation maps...")
    with torch.no_grad():
        for batch_idx, (imgs, labels) in enumerate(tqdm(dataloader)):
            imgs = imgs.to(device)
            expl_maps = model.get_explanation(imgs)  # (B, 224, 224)

            for i in range(expl_maps.size(0)):
                expl = expl_maps[i].cpu().numpy()
                
                # Min-max normalize to [0,1]
                e_min, e_max = expl.min(), expl.max()
                if (e_max - e_min) > 1e-8:
                    expl_norm = (expl - e_min) / (e_max - e_min)
                else:
                    expl_norm = np.zeros_like(expl)

                fname = f"img_{batch_idx * dataloader.batch_size + i:04d}.png"
                
                # 1) 그레이스케일 저장 (metric 계산용)
                expl_uint8 = (expl_norm * 255).astype(np.uint8)
                Image.fromarray(expl_uint8).save(os.path.join(save_dir, fname))

                # 2) 고품질 히트맵 저장 (시각화용)
                plt.figure(figsize=(10, 10), dpi=150)
                plt.imshow(expl_norm, cmap='jet', interpolation='bilinear')
                plt.colorbar(label='Attention Weight', fraction=0.046, pad=0.04)
                plt.title(f'Explanation Map: {fname}', fontsize=14, pad=10)
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(
                    os.path.join(save_dir, 'heatmaps', fname),
                    bbox_inches='tight',
                    dpi=150,
                    pad_inches=0.1
                )
                plt.close()

                all_maps.append(expl_norm)
                all_names.append(fname)

    print(f"Saved {len(all_names)} explanation maps to {save_dir}")
    print(f"  - Grayscale maps (for metrics): {save_dir}")
    print(f"  - Color heatmaps (for visualization): {os.path.join(save_dir, 'heatmaps')}")
    return all_maps, all_names


def save_overlay_visualization(model, dataloader, save_dir, device):
    """Save original images with attention overlay."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    overlay_dir = os.path.join(save_dir, 'overlays')
    os.makedirs(overlay_dir, exist_ok=True)
    
    model.eval()
    
    print("\nGenerating overlay visualizations...")
    with torch.no_grad():
        for batch_idx, (imgs, labels) in enumerate(tqdm(dataloader)):
            imgs_gpu = imgs.to(device)
            expl_maps = model.get_explanation(imgs_gpu)
            
            for i in range(imgs.size(0)):
                # Denormalize image
                img_np = imgs[i].cpu().numpy().transpose(1, 2, 0)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_np = img_np * std + mean
                img_np = np.clip(img_np, 0, 1)
                
                # Get explanation
                expl = expl_maps[i].cpu().numpy()
                e_min, e_max = expl.min(), expl.max()
                if (e_max - e_min) > 1e-8:
                    expl_norm = (expl - e_min) / (e_max - e_min)
                else:
                    expl_norm = np.zeros_like(expl)
                
                # Create overlay
                fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
                
                # Original image
                axes[0].imshow(img_np)
                axes[0].set_title('Original Image', fontsize=14, pad=10)
                axes[0].axis('off')
                
                # Attention heatmap
                im = axes[1].imshow(expl_norm, cmap='jet', interpolation='bilinear')
                axes[1].set_title('Attention Map', fontsize=14, pad=10)
                axes[1].axis('off')
                plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
                
                # Overlay
                axes[2].imshow(img_np)
                axes[2].imshow(expl_norm, cmap='jet', alpha=0.5, interpolation='bilinear')
                axes[2].set_title('Overlay (50% transparency)', fontsize=14, pad=10)
                axes[2].axis('off')
                
                fname = f"img_{batch_idx * dataloader.batch_size + i:04d}.png"
                plt.tight_layout()
                plt.savefig(
                    os.path.join(overlay_dir, fname),
                    bbox_inches='tight',
                    dpi=150,
                    pad_inches=0.1
                )
                plt.close()
    
    print(f"Saved overlay visualizations to {overlay_dir}")



# ============ Custom Dataloaders ============
def create_metric_dataloaders(test_ds, batch_size=8):
    """Create dataloaders in the format required by metric functions."""
    # Worker init function for reproducibility
    def worker_init_fn(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)
    
    img_loader = DataLoader(
        test_ds, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,  # No workers for reproducibility
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(42)
    )

    class DictDataset:
        def __init__(self, dataset):
            self.dataset = dataset
        def __len__(self):
            return len(self.dataset)
        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            return {
                "image": img,
                "label": label,
                "names": f"img_{idx:04d}.png"
            }

    dict_dataset = DictDataset(test_ds)
    
    # Worker init function for reproducibility
    def worker_init_fn(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)
    
    dict_loader = DataLoader(
        dict_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,  # No workers for reproducibility
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(42)
    )
    return img_loader, dict_loader


class ExplanationDataset:
    """Dataset that yields pre-generated explanation maps."""
    def __init__(self, exp_maps):
        self.exp_maps = exp_maps
    def __len__(self):
        return len(self.exp_maps)
    def __getitem__(self, idx):
        return torch.from_numpy(self.exp_maps[idx]).float()


# ============ Main Evaluation Function ============
def evaluate_model(model_path, args, device):
    """
    Evaluate a single model checkpoint.
    
    Args:
        model_path: path to .pth checkpoint file
        args: command line arguments
        device: torch device
    """
    # Ensure reproducibility for this evaluation
    set_seed(42)
    
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    
    print(f"\n{'='*80}")
    print(f"Evaluating: {model_name}")
    print(f"Checkpoint: {model_path}")
    print(f"{'='*80}")

    # Load model
    model = HybridTCSlot(
        num_classes=2,
        num_slots=args.num_slots,
        backbone=args.backbone
    ).to(device)
    
    model.eval()  # Set to eval mode before loading

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)

    # Wrap model
    wrapped_model = ExplainableModelWrapper(model).to(device)
    wrapped_model.eval()

    # Load test dataset
    test_tf = get_transforms("val", 224)
    test_ds = EmbryoDataset(args.data_dir, "test", test_tf)

    # Create dataloaders
    img_loader, dict_loader = create_metric_dataloaders(test_ds, args.batch_size)

    # Create result directory
    result_dir = os.path.join(args.results_dir, model_name)
    os.makedirs(result_dir, exist_ok=True)

    # Generate explanation maps
    exp_map_dir = os.path.join(result_dir, "explanation_maps")
    exp_maps, exp_names = generate_explanation_maps(wrapped_model, img_loader, exp_map_dir, device)

    # Generate overlays
    if args.save_overlays:
        save_overlay_visualization(wrapped_model, img_loader, exp_map_dir, device)

    # Create explanation dataloader for IAUC/DAUC
    exp_dataset = ExplanationDataset(exp_maps)
    
    # Worker init function for reproducibility
    def worker_init_fn(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)
    
    exp_loader = DataLoader(
        exp_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=0,  # No workers for reproducibility
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(42)
    )

    results = {}

    # ========== IAUC / DAUC ==========
    if args.eval_iauc_dauc:
        print("\nEvaluating IAUC/DAUC...")
        try:
            iauc, dauc = calc_iauc_and_dauc(
                model=wrapped_model,
                img_dataloader=dict_loader,
                exp_dataloader=exp_loader,
                img_size=224,
                device=device,
                step=args.step
            )
            results['iauc'] = float(iauc)
            results['dauc'] = float(dauc)
            print(f"  IAUC: {iauc:.4f} (higher is better)")
            print(f"  DAUC: {dauc:.4f} (lower is better)")
        except Exception as e:
            print(f"  Error in IAUC/DAUC: {e}")
            import traceback
            traceback.print_exc()
            results['iauc'] = None
            results['dauc'] = None

    # ========== Infidelity / Sensitivity ==========
    if args.eval_infid_sens:
        print("\nEvaluating Infidelity/Sensitivity...")
        try:
            infid, sens = calc_infid_and_sens(
                model=wrapped_model,
                dataloader=dict_loader,
                exp_path=exp_map_dir,
                loss_status=1,
                lsc_dict={},
                sen_r=args.sen_r,
                sen_N=args.sen_N,
                pert=args.pert,
                max_samples=args.max_samples
            )
            results['infidelity'] = float(infid)
            results['sensitivity'] = float(sens)
            print(f"  Infidelity: {infid:.4f} (lower is better)")
            print(f"  Sensitivity: {sens:.4f} (lower is better)")
        except Exception as e:
            print(f"  Error in Infidelity/Sensitivity: {e}")
            import traceback
            traceback.print_exc()
            results['infidelity'] = None
            results['sensitivity'] = None

    # Save results
    results_path = os.path.join(result_dir, 'metrics.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")

    # Cleanup
    del model, wrapped_model
    torch.cuda.empty_cache()

    return results


# ============ Main ============
def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Explainability of HybridTCSlot Models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint (.pth file)")
    
    # Data
    parser.add_argument("--data_dir", default="../data/embryo",
                       help="Path to dataset directory")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size for evaluation")
    
    # Model config
    parser.add_argument("--num_slots", type=int, default=6,
                       help="Number of attention slots")
    parser.add_argument("--backbone", type=str, default="resnet18",
                       choices=["resnet18", "resnet34", "resnet50"],
                       help="Backbone architecture")
    
    # Output
    parser.add_argument("--results_dir", default="explainability_results",
                       help="Directory to save results")
    
    # Metric selection
    parser.add_argument("--eval_iauc_dauc", action="store_true", default=True,
                       help="Evaluate IAUC/DAUC metrics")
    parser.add_argument("--eval_infid_sens", action="store_true", default=True,
                       help="Evaluate Infidelity/Sensitivity metrics")
    parser.add_argument("--save_overlays", action="store_true", default=True,
                       help="Save overlay visualizations (original + attention)")
    
    # IAUC/DAUC parameters
    parser.add_argument("--step", type=int, default=2240,
                       help="Pixels modified per iteration (224*224/steps)")
    
    # Infidelity/Sensitivity parameters
    parser.add_argument("--sen_r", type=float, default=0.2,
                       help="Sensitivity perturbation radius")
    parser.add_argument("--sen_N", type=int, default=50,
                       help="Number of sensitivity samples")
    parser.add_argument("--pert", type=str, default="Gaussian",
                       choices=["Gaussian", "Uniform"],
                       help="Perturbation type")
    parser.add_argument("--max_samples", type=int, default=50,
                       help="Max samples for infidelity/sensitivity")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Validate checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        return
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\n{'='*80}")
    print(f"EXPLAINABILITY EVALUATION")
    print(f"{'='*80}")
    print(f"Device: {device}")
    print(f"Random Seed: 42 (for reproducibility)")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data: {args.data_dir}")
    print(f"Results: {args.results_dir}")
    print(f"Model: {args.backbone} with {args.num_slots} slots")
    print(f"{'='*80}\n")
    
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Evaluate
    results = evaluate_model(args.checkpoint, args, device)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"{'Metric':<20} {'Value':<15} {'Interpretation'}")
    print(f"{'-'*80}")
    
    if results.get('iauc') is not None:
        print(f"{'IAUC':<20} {results['iauc']:<15.4f} Higher is better")
    if results.get('dauc') is not None:
        print(f"{'DAUC':<20} {results['dauc']:<15.4f} Lower is better")
    if results.get('infidelity') is not None:
        print(f"{'Infidelity':<20} {results['infidelity']:<15.4f} Lower is better")
    if results.get('sensitivity') is not None:
        print(f"{'Sensitivity':<20} {results['sensitivity']:<15.4f} Lower is better")
    
    print(f"{'='*80}\n")
    
    print("Interpretation Guide:")
    print("  IAUC: How quickly performance improves when adding important pixels")
    print("  DAUC: How quickly performance degrades when removing important pixels")
    print("  Infidelity: How faithfully the explanation represents model behavior")
    print("  Sensitivity: Explanation robustness to small input perturbations")


if __name__ == "__main__":
    main()