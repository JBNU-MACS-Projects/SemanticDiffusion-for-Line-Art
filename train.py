import argparse
import os

import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from diffusers import DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.webtoon_dataset import WebtoonDataset, custom_collate_fn
from src.models import (
    PanelDiffModel, ContiEncoder, TextEncoder, LineArtEncoder,
    MemoryBank, SimilarityInterpreter, PanelAwareDiT
)
from src.modules import LightweightVAE
from src.utils import PanelDiffLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Train PanelDiff Model")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to config file")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory for tensorboard logs")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    args = parser.parse_args()
    return args


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    config = load_config(args.config)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=args.log_dir)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        log_with="tensorboard",
        project_config=accelerator_project_config
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    dataset = WebtoonDataset(
        root_dir=config['data']['dataset_path'],
        split="train",
        image_size=config['data']['image_size']
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config['data']['train_batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        collate_fn=custom_collate_fn,
        pin_memory=config['data']['pin_memory']
    )

    m_conf = config['model']

    conti_enc = ContiEncoder(**m_conf['conti_encoder'])
    text_enc = TextEncoder(**m_conf['text_encoder'])
    line_enc = LineArtEncoder(**m_conf['line_art_encoder'])

    memory_bank = MemoryBank(
        feature_dim=m_conf['memory_bank']['feature_dim'],
        max_dynamic_size=m_conf['memory_bank']['max_dynamic_size'],
        lambda_time=m_conf['memory_bank']['lambda_time']
    )

    sim_interpreter = SimilarityInterpreter(
        input_dim=m_conf['memory_bank']['feature_dim'],
        hidden_dim=m_conf['similarity_interpreter']['hidden_dim'],
        lambda_time=m_conf['memory_bank']['lambda_time']
    )

    dit = PanelAwareDiT(**m_conf['dit_backbone'])

    model = PanelDiffModel(
        conti_enc, text_enc, line_enc, dit, memory_bank, sim_interpreter, accelerator.device
    )

    vae = LightweightVAE()
    vae.eval()
    vae.requires_grad_(False)
    vae.to(accelerator.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config['training']['optimizer']['lr']),
        weight_decay=float(config['training']['optimizer']['weight_decay']),
        betas=tuple(config['training']['optimizer']['betas'])
    )

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)

    criterion = PanelDiffLoss(
        lambda_id=config['training']['losses']['lambda_id'],
        lambda_cons=config['training']['losses']['lambda_cons']
    )

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    num_epochs = config['training']['num_epochs']
    num_training_steps = len(dataloader) * num_epochs

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config['training']['optimizer']['warmup_steps'],
        num_training_steps=num_training_steps
    )

    if args.resume_from_checkpoint:
        accelerator.load_state(args.resume_from_checkpoint)
        accelerator.print(f"Resumed training from {args.resume_from_checkpoint}")

    global_step = 0

    for epoch in range(num_epochs):
        model.train()
        progress_bar = tqdm(total=len(dataloader), disable=not accelerator.is_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        for batch in dataloader:
            with accelerator.accumulate(model):
                conti_imgs = batch['conti_img']
                line_imgs = batch['line_img']
                panel_idxs = batch['panel_idx']
                char_infos = batch['char_infos']

                for b_idx, c_info in enumerate(char_infos):
                    for i, cid in enumerate(c_info['char_ids']):
                        refs = c_info['static_refs'][i].to(accelerator.device)
                        with torch.no_grad():
                            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                                ref_feats = model.module.line_enc(refs)
                            else:
                                ref_feats = model.line_enc(refs)

                            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                                model.module.memory_bank.init_static({cid: [ref_feats]})
                            else:
                                model.memory_bank.init_static({cid: [ref_feats]})

                with torch.no_grad():
                    latents = F.interpolate(line_imgs, scale_factor=0.125, mode='bilinear')
                    latents = latents.repeat(1, 4, 1, 1) * 0.18215

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,),
                                          device=latents.device).long()

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                noise_pred = model(conti_imgs, noisy_latents, timesteps, panel_idxs, char_infos)

                loss_dict = criterion(noise_pred, noise)
                loss = loss_dict["loss_diff"]

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config['training']['max_grad_norm'])

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if global_step % config['training']['log_interval_steps'] == 0:
                    logs = {"loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]}
                    accelerator.log(logs, step=global_step)
                    progress_bar.set_postfix(**logs)

            progress_bar.update(1)

        if (epoch + 1) % config['training']['save_interval_epochs'] == 0:
            save_path = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch + 1}")
            accelerator.save_state(save_path)
            accelerator.print(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()