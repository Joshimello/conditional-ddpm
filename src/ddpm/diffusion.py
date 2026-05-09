import math

import torch
import torch.nn.functional as F


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def extract(values, timesteps, x_shape):
    out = values.gather(-1, timesteps)
    return out.reshape(timesteps.shape[0], *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion:
    def __init__(self, timesteps=1000, schedule="cosine", device="cuda"):
        if schedule != "cosine":
            raise ValueError("Only cosine schedule is implemented.")
        self.timesteps = timesteps
        self.device = torch.device(device)
        self.betas = cosine_beta_schedule(timesteps).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, timesteps, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * noise
        )

    def p_losses(self, model, x_start, timesteps, condition):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, timesteps=timesteps, noise=noise)
        predicted_noise = model(x_noisy, timesteps, condition)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, model, x, timesteps, condition, guidance_scale=1.0):
        betas_t = extract(self.betas, timesteps, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, timesteps, x.shape)

        if guidance_scale == 1.0:
            predicted_noise = model(x, timesteps, condition)
        else:
            unconditional = torch.zeros_like(condition)
            noise_uncond = model(x, timesteps, unconditional)
            noise_cond = model(x, timesteps, condition)
            predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        model_mean = sqrt_recip_alphas_t * (x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
        posterior_variance_t = extract(self.posterior_variance, timesteps, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (timesteps != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, model, shape, condition, guidance_scale=2.5):
        model.eval()
        image = torch.randn(shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            timesteps = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            image = self.p_sample(model, image, timesteps, condition, guidance_scale=guidance_scale)
        return image

    @torch.no_grad()
    def sample_with_trace(self, model, shape, condition, guidance_scale=2.5, trace_steps=8):
        model.eval()
        image = torch.randn(shape, device=self.device)
        keep = set(torch.linspace(self.timesteps - 1, 0, trace_steps).long().tolist())
        trace = []
        for i in reversed(range(self.timesteps)):
            timesteps = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            image = self.p_sample(model, image, timesteps, condition, guidance_scale=guidance_scale)
            if i in keep:
                trace.append(image.detach().clone())
        return image, trace
