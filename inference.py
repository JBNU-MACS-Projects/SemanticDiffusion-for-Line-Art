import argparse
import os
import yaml
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from diffusers import DDIMScheduler
from tqdm import tqdm

from src.models import (
    PanelDiffModel, ContiEncoder, TextEncoder, LineArtEncoder,
    MemoryBank, SimilarityInterpreter, PanelAwareDiT
)
from src.modules import LightweightVAE


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_transforms(size=512):
    image_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    ref_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    return image_transform, ref_transform


def setup_model(config, checkpoint_path, device):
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
        conti_enc, text_enc, line_enc, dit, memory_bank, sim_interpreter, device
    )

    vae = LightweightVAE().to(device)

    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Successfully loaded model weights from {checkpoint_path}")
    else:
        print(f"Warning: No checkpoint found at {checkpoint_path}. Using random initialization.")

    model.to(device)
    model.eval()
    vae.eval()

    return model, vae


def run_inference(args, model, vae, device):
    image_tf, ref_tf = get_transforms(args.image_size)

    conti_img = Image.open(args.conti_path).convert('RGB')
    conti_tensor = image_tf(conti_img).unsqueeze(0).to(device)

    ref_img = Image.open(args.ref_path).convert('RGB')
    ref_tensor = ref_tf(ref_img).unsqueeze(0).to(device)

    char_id = 0
    with torch.no_grad():
        ref_feat = model.line_enc(ref_tensor)
        model.memory_bank.init_static({char_id: [ref_feat]})

    dummy_text_tokens = torch.zeros(64, dtype=torch.long)

    char_infos = [{
        "char_ids": [char_id],
        "text_tokens": [dummy_text_tokens]
    }]

    panel_idx = torch.tensor([args.panel_idx]).to(device)

    scheduler = DDIMScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(args.num_inference_steps)

    latent_dim = args.image_size // 8
    latent = torch.randn(1, 4, latent_dim, latent_dim).to(device)

    print(f"Starting inference on device: {device}")

    for t in tqdm(scheduler.timesteps):
        with torch.no_grad():
            t_in = t.unsqueeze(0).to(device)
            noise_pred = model(conti_tensor, latent, t_in, panel_idx, char_infos)
            latent = scheduler.step(noise_pred, t, latent).prev_sample

    with torch.no_grad():
        decoded_img = vae(latent)

    decoded_img = (decoded_img / 2 + 0.5).clamp(0, 1)
    decoded_img = decoded_img.cpu().permute(0, 2, 3, 1).numpy()[0]
    result_image = (decoded_img * 255).astype('uint8')

    if result_image.shape[2] == 1:
        result_image = result_image.squeeze(2)

    return Image.fromarray(result_image)


def main():
    parser = argparse.ArgumentParser(description="PanelDiff: Character-Consistent Line Art Generation")

    parser.add_argument("--config", type=str, default="configs/default_config.yaml",
                        help="Path to model configuration file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--conti_path", type=str, required=True, help="Path to input conti (storyboard) image")
    parser.add_argument("--ref_path", type=str, required=True, help="Path to character reference image")
    parser.add_argument("--text", type=str, default="default character", help="Text description of the character")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save generated outputs")
    parser.add_argument("--output_name", type=str, default="generated_lineart.png",
                        help="Filename for the output image")

    parser.add_argument("--panel_idx", type=int, default=0, help="Current panel index for memory tracking")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of DDIM sampling steps")
    parser.add_argument("--image_size", type=int, default=512, help="Input/Output image resolution")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda", help="Computation device (cuda/cpu)")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    config = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, vae = setup_model(config, args.checkpoint, device)

    result_image = run_inference(args, model, vae, device)

    save_path = os.path.join(args.output_dir, args.output_name)
    result_image.save(save_path)
    print(f"Generation complete. Saved to {save_path}")


if __name__ == "__main__":
    main()