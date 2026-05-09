import argparse
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from ddpm.data import labels_to_multi_hot, load_condition_list, load_object_map
from ddpm.diffusion import GaussianDiffusion
from ddpm.model import ConditionalUNet


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images from a trained conditional DDPM.")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--objects-json", default="metadata/objects.json")
    parser.add_argument("--test-json", default="metadata/test.json")
    parser.add_argument("--new-test-json", default="metadata/new_test.json")
    parser.add_argument("--output-dir", default="images")
    parser.add_argument("--split", choices=["test", "new_test", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--use-raw-model", action="store_true")
    parser.add_argument("--denoise-process", action="store_true")
    parser.add_argument("--trace-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def denormalize(images):
    return ((images.clamp(-1, 1) + 1.0) * 0.5).clamp(0, 1)


def load_model(checkpoint_path, device, use_ema=True):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["model_config"]
    model = ConditionalUNet(**config).to(device)
    state_key = "ema_model" if use_ema and "ema_model" in checkpoint else "model"
    model.load_state_dict(checkpoint[state_key])
    model.eval()
    timesteps = int(checkpoint["args"]["timesteps"])
    return model, timesteps


def encode_conditions(condition_lists, object_to_idx, device):
    encoded = [labels_to_multi_hot(labels, object_to_idx) for labels in condition_lists]
    return torch.stack(encoded).to(device)


@torch.no_grad()
def sample_split(name, json_path, model, diffusion, object_to_idx, args, device):
    conditions = load_condition_list(json_path)
    split_dir = Path(args.output_dir) / name
    split_dir.mkdir(parents=True, exist_ok=True)

    all_images = []
    for start in tqdm(range(0, len(conditions), args.batch_size), desc=f"sample {name}"):
        batch_conditions = conditions[start : start + args.batch_size]
        labels = encode_conditions(batch_conditions, object_to_idx, device)
        images = diffusion.sample(
            model,
            shape=(labels.shape[0], 3, model.config["image_size"], model.config["image_size"]),
            condition=labels,
            guidance_scale=args.guidance_scale,
        )
        images = denormalize(images).cpu()
        for offset, image in enumerate(images):
            save_image(image, split_dir / f"{start + offset:03d}.png")
        all_images.append(images)

    grid_images = torch.cat(all_images, dim=0)
    grid = make_grid(grid_images, nrow=8)
    save_image(grid, Path(args.output_dir) / f"{name}_grid.png")


@torch.no_grad()
def sample_denoise_process(model, diffusion, object_to_idx, args, device):
    labels = [["red sphere", "cyan cylinder", "cyan cube"]]
    condition = encode_conditions(labels, object_to_idx, device)
    _, trace = diffusion.sample_with_trace(
        model,
        shape=(1, 3, model.config["image_size"], model.config["image_size"]),
        condition=condition,
        guidance_scale=args.guidance_scale,
        trace_steps=args.trace_steps,
    )
    trace_images = denormalize(torch.cat(trace, dim=0)).cpu()
    grid = make_grid(trace_images, nrow=args.trace_steps)
    save_image(grid, Path(args.output_dir) / "denoise_process.png")


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for sampling with this lab setup.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    object_to_idx = load_object_map(args.objects_json)
    model, checkpoint_timesteps = load_model(args.checkpoint, device, use_ema=not args.use_raw_model)
    timesteps = args.timesteps or checkpoint_timesteps
    diffusion = GaussianDiffusion(timesteps=timesteps, device=device)

    if args.split in ("test", "all"):
        sample_split("test", args.test_json, model, diffusion, object_to_idx, args, device)
    if args.split in ("new_test", "all"):
        sample_split("new_test", args.new_test_json, model, diffusion, object_to_idx, args, device)
    if args.denoise_process:
        sample_denoise_process(model, diffusion, object_to_idx, args, device)


if __name__ == "__main__":
    main()
