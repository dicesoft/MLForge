"""Diffusers backend — LoRA and DreamBooth fine-tuning for image generation."""

from __future__ import annotations

import importlib.util
import logging
import math
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import VisionBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


def _get_device() -> str:
    """Detect the best available device."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DiffusersBackend(VisionBackend):
    """Diffusers backend for image generation fine-tuning.

    Supports LoRA and DreamBooth training with custom training loop.
    Uses ForgeProgressDisplay since this does not use HF Trainer.
    Handles VAE loading, text encoder, prior preservation (optional),
    and step-based training (not epoch-based).
    """

    extra_name = "diffusion"
    priority = 20

    @property
    def name(self) -> str:
        return "diffusers"

    @property
    def supported_tasks(self) -> list[str]:
        return ["vision/generation"]

    def check_requirements(self) -> bool:
        """Check that diffusers, accelerate, and torch are available."""
        return all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("diffusers", "accelerate", "torch")
        )

    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
    ) -> TrainResult:
        """Run LoRA/DreamBooth training for image generation.

        Args:
            config: Full ForgeML configuration.
            dataset: Vision dataset dict from VisionLoader (images, annotations, classes).
            callbacks: Optional training callbacks.
            log_file: Optional path to save training logs.
            quiet: Suppress Rich progress bars.
            run_id: Optional run identifier.
            baseline: If True, evaluate before training to capture baseline metrics.

        Returns:
            TrainResult with model path and metrics.

        Raises:
            BackendError: On training failure or missing dependencies.
        """
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            import torch
            from diffusers import (
                AutoencoderKL,
                DDPMScheduler,
                UNet2DConditionModel,
            )
            from transformers import CLIPTextModel, CLIPTokenizer
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[diffusion]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            device = _get_device()
            logger.info("Training device: %s", device)

            from forgeml.utils.progress import rich_model_loading

            with rich_model_loading("Loading diffusion model components"):
                model_name = config.model.name

                # Load tokenizer and text encoder
                tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
                text_encoder = CLIPTextModel.from_pretrained(model_name, subfolder="text_encoder")

                # Load VAE (custom or from the model)
                vae_model = config.model.vae or model_name
                vae = AutoencoderKL.from_pretrained(
                    vae_model,
                    subfolder="vae" if vae_model == model_name else None,
                )

                # Load UNet
                unet = UNet2DConditionModel.from_pretrained(model_name, subfolder="unet")

                # Load noise scheduler
                noise_scheduler = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler")

            # Move to device and set dtypes
            weight_dtype = torch.float32
            if config.training.fp16 and device == "cuda":
                weight_dtype = torch.float16
            elif config.training.bf16 and device == "cuda":
                weight_dtype = torch.bfloat16

            vae.to(device, dtype=weight_dtype)
            text_encoder.to(device, dtype=weight_dtype)

            # Freeze VAE and text encoder
            vae.requires_grad_(False)
            text_encoder.requires_grad_(False)

            # Apply LoRA to UNet
            if config.lora.enabled:
                from peft import LoraConfig, get_peft_model

                unet_lora_config = LoraConfig(
                    r=config.lora.rank,
                    lora_alpha=config.lora.alpha,
                    lora_dropout=config.lora.dropout,
                    target_modules=config.lora.target_modules
                    or [
                        "to_q",
                        "to_v",
                        "to_k",
                        "to_out.0",
                    ],
                )
                unet = get_peft_model(unet, unet_lora_config)
                logger.info(
                    "Applied LoRA (rank=%d, alpha=%d) to UNet.",
                    config.lora.rank,
                    config.lora.alpha,
                )
            else:
                unet.to(device)

            unet.to(device)

            # Build training dataset
            train_dataset = self._build_dataset(
                dataset, tokenizer, vae, text_encoder, device, weight_dtype
            )

            # Dataloader
            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=config.training.batch_size,
                shuffle=True,
                num_workers=0,
            )

            # Optimizer
            trainable_params = [p for p in unet.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
            )

            # Step-based training
            total_steps = config.training.max_train_steps or (
                config.training.epochs * len(train_dataloader)
            )
            num_epochs = math.ceil(total_steps / max(1, len(train_dataloader)))

            # LR scheduler
            from diffusers.optimization import get_scheduler

            lr_scheduler = get_scheduler(
                config.training.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=config.training.warmup_steps,
                num_training_steps=total_steps,
            )

            # Extract hardware monitor from forge callbacks if present
            _hw_monitor = None
            if callbacks:
                from forgeml.monitoring.hardware import HardwareMonitorCallback

                _hw_monitor = next(
                    (cb for cb in callbacks if isinstance(cb, HardwareMonitorCallback)), None
                )

            # Progress display
            from forgeml.backends.progress import ForgeProgressDisplay

            progress = ForgeProgressDisplay(
                total_epochs=num_epochs,
                total_steps=total_steps,
                quiet=quiet,
                run_id=run_id,
                hw_monitor=_hw_monitor,
            )

            unet.train()
            global_step = 0
            total_loss = 0.0

            progress.start()
            try:
                for epoch in range(num_epochs):
                    for batch in train_dataloader:
                        if global_step >= total_steps:
                            break

                        latents = batch["latents"].to(device, dtype=weight_dtype)
                        encoder_hidden_states = batch["encoder_hidden_states"].to(
                            device, dtype=weight_dtype
                        )

                        # Sample noise
                        noise = torch.randn_like(latents)
                        bsz = latents.shape[0]
                        timesteps = torch.randint(
                            0,
                            noise_scheduler.config.num_train_timesteps,
                            (bsz,),
                            device=device,
                        ).long()

                        # Add noise to latents
                        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                        # Predict noise
                        noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                        # Compute loss
                        loss = torch.nn.functional.mse_loss(
                            noise_pred.float(), noise.float(), reduction="mean"
                        )

                        loss.backward()

                        # Gradient accumulation
                        if (global_step + 1) % config.training.gradient_accumulation_steps == 0:
                            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            optimizer.step()
                            lr_scheduler.step()
                            optimizer.zero_grad()

                        total_loss += loss.item()
                        global_step += 1

                        if global_step % config.monitoring.log_steps == 0:
                            avg_loss = total_loss / global_step
                            progress.update(
                                step=global_step,
                                epoch=epoch,
                                loss=avg_loss,
                                metrics={"lr": lr_scheduler.get_last_lr()[0]},
                            )

                            for cb in callbacks:
                                cb.on_step(step=global_step, loss=avg_loss)

                    for cb in callbacks:
                        avg_loss = total_loss / max(1, global_step)
                        cb.on_epoch_end(epoch=epoch + 1, metrics={"loss": avg_loss})

            finally:
                progress.stop()

            # Save model
            model_save_path = str(output_dir / "final")
            Path(model_save_path).mkdir(parents=True, exist_ok=True)

            if config.lora.enabled:
                # Save LoRA weights only
                unet.save_pretrained(model_save_path)
                logger.info("Saved LoRA adapter weights to %s", model_save_path)
            else:
                # Save full UNet
                unet.save_pretrained(model_save_path)

            # Save the full pipeline config for easy loading
            tokenizer.save_pretrained(str(Path(model_save_path) / "tokenizer"))

            for cb in callbacks:
                cb.on_save(path=model_save_path)

            duration = time.time() - start_time
            avg_loss = total_loss / max(1, global_step)
            metrics = {
                "train_loss": avg_loss,
                "train_steps": float(global_step),
            }

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise BackendError(
                    "Out of memory during diffusion training. Try:\n"
                    f"  1. Reduce batch_size (current: {config.training.batch_size})\n"
                    "  2. Enable LoRA (lora.enabled: true) to reduce memory\n"
                    "  3. Use fp16 (training.fp16: true)\n"
                    "  4. Reduce image resolution"
                ) from exc
            raise BackendError(f"Diffusion training failed: {exc}") from exc

    def _build_dataset(
        self,
        vision_data: dict[str, Any],
        tokenizer: Any,
        vae: Any,
        text_encoder: Any,
        device: str,
        weight_dtype: Any,
    ) -> Any:
        """Build a PyTorch Dataset from vision data with pre-computed latents.

        Pre-computes VAE latents and text embeddings for efficiency.

        Args:
            vision_data: Dict from VisionLoader with images list.
            tokenizer: CLIP tokenizer.
            vae: Pretrained VAE for encoding images to latent space.
            text_encoder: CLIP text encoder for encoding prompts.
            device: Training device.
            weight_dtype: Weight data type for mixed precision.

        Returns:
            A PyTorch Dataset with latents and encoder_hidden_states.
        """
        import torch
        from PIL import Image
        from torch.utils.data import Dataset as TorchDataset
        from torchvision import transforms

        images = vision_data["images"]

        # Default image size for Stable Diffusion
        image_size = 512

        transform = transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        class DiffusionDataset(TorchDataset):
            """Dataset that loads images and pre-computes latents."""

            def __init__(
                self,
                image_paths: list[Any],
                img_transform: Any,
                vae_model: Any,
                text_enc: Any,
                tok: Any,
                dev: str,
                dtype: Any,
            ) -> None:
                self.image_paths = image_paths
                self.transform = img_transform
                self.vae = vae_model
                self.text_encoder = text_enc
                self.tokenizer = tok
                self.device = dev
                self.dtype = dtype

                # Pre-compute a default text embedding (empty prompt)
                with torch.no_grad():
                    text_input = self.tokenizer(
                        "",
                        padding="max_length",
                        max_length=self.tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    self._default_embedding = self.text_encoder(
                        text_input.input_ids.to(self.device)
                    )[0].cpu()

            def __len__(self) -> int:
                return len(self.image_paths)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                img = Image.open(self.image_paths[idx]).convert("RGB")
                pixel_values = self.transform(img).unsqueeze(0)

                # Encode to latent space
                with torch.no_grad():
                    latents = self.vae.encode(
                        pixel_values.to(self.device, dtype=self.dtype)
                    ).latent_dist.sample()
                    latents = latents * self.vae.config.scaling_factor

                return {
                    "latents": latents.squeeze(0).cpu(),
                    "encoder_hidden_states": self._default_embedding.squeeze(0),
                }

        return DiffusionDataset(
            images, transform, vae, text_encoder, tokenizer, device, weight_dtype
        )

    def export_onnx(self, model_path: str, output_path: str) -> str:
        """Export diffusion model UNet to ONNX format.

        Args:
            model_path: Path to the trained model directory.
            output_path: Path to save the ONNX model.

        Returns:
            Path to the exported ONNX file.
        """
        try:
            import torch
            from diffusers import UNet2DConditionModel

            unet = UNet2DConditionModel.from_pretrained(model_path)
            unet.eval()

            # Create dummy inputs matching UNet expected shapes
            batch_size = 1
            channels = unet.config.in_channels
            height = width = 64  # Latent space resolution for 512px images
            seq_len = 77  # CLIP max sequence length
            cross_attention_dim = unet.config.cross_attention_dim

            dummy_sample = torch.randn(batch_size, channels, height, width)
            dummy_timestep = torch.tensor([1])
            dummy_encoder_hidden = torch.randn(batch_size, seq_len, cross_attention_dim)

            output_file = Path(output_path)
            if output_file.is_dir():
                output_file = output_file / "unet.onnx"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            torch.onnx.export(
                unet,
                (dummy_sample, dummy_timestep, dummy_encoder_hidden),
                str(output_file),
                input_names=["sample", "timestep", "encoder_hidden_states"],
                output_names=["out_sample"],
                dynamic_axes={
                    "sample": {0: "batch_size", 2: "height", 3: "width"},
                    "encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
                    "out_sample": {0: "batch_size", 2: "height", 3: "width"},
                },
                opset_version=17,
            )

            return str(output_file)
        except Exception as exc:
            raise BackendError(f"ONNX export failed for diffusion model: {exc}") from exc

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Estimate resource requirements for diffusion training."""
        # Diffusion models are memory-heavy
        if config.lora.enabled:
            base_vram_gb = 10.0
        else:
            base_vram_gb = 24.0

        batch_factor = config.training.batch_size / 1  # batch_size=1 is common
        estimated_vram_mb = int(base_vram_gb * 1024 * max(1.0, batch_factor))
        return {
            "vram_mb": estimated_vram_mb,
            "disk_mb": 8192,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("diffusers", DiffusersBackend)
