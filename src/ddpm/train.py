import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ddpm.data import ICLEVRDataset
from ddpm.diffusion import GaussianDiffusion
from ddpm.model import ConditionalUNet


def parse_args():
    parser = argparse.ArgumentParser(description="Train a conditional DDPM for i-CLEVR.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--train-json", default="metadata/train.json")
    parser.add_argument("--objects-json", default="metadata/objects.json")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=128)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--log-dir", default="runs/lab6-ddpm")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def save_checkpoint(path, epoch, model, ema_model, optimizer, scaler, args):
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "args": vars(args),
        "model_config": model.config,
    }
    torch.save(payload, path)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the provided evaluator is CUDA-only.")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = ICLEVRDataset(
        data_root=args.data_root,
        train_json=args.train_json,
        objects_json=args.objects_json,
        image_size=args.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    model = ConditionalUNet(
        label_dim=len(dataset.object_to_idx),
        base_channels=args.base_channels,
        image_size=args.image_size,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    writer = SummaryWriter(args.log_dir)

    start_epoch = 1
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = (start_epoch - 1) * len(loader)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for images, condition in progress:
            images = images.to(device, non_blocking=True)
            condition = condition.to(device, non_blocking=True)
            keep_mask = (torch.rand(condition.shape[0], 1, device=device) > args.condition_dropout).float()
            train_condition = condition * keep_mask
            timesteps = torch.randint(0, args.timesteps, (images.shape[0],), device=device).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = diffusion.p_losses(model, images, timesteps, train_condition)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, args.ema_decay)

            writer.add_scalar("train/loss", loss.item(), global_step)
            progress.set_postfix(loss=f"{loss.item():.4f}")
            global_step += 1
            if args.max_steps_per_epoch is not None and (global_step - (epoch - 1) * len(loader)) >= args.max_steps_per_epoch:
                break

        save_checkpoint(save_dir / "latest.pt", epoch, model, ema_model, optimizer, scaler, args)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(save_dir / f"epoch_{epoch:04d}.pt", epoch, model, ema_model, optimizer, scaler, args)

    writer.close()


if __name__ == "__main__":
    main()
