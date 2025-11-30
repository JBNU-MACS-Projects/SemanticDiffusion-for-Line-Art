import torch
import torch.nn as nn
from .encoders import ContiEncoder, TextEncoder, LineArtEncoder
from .memory import MemoryBank, SimilarityInterpreter
from .dit import PanelAwareDiT


class PanelDiffModel(nn.Module):
    def __init__(
            self,
            conti_encoder: ContiEncoder,
            text_encoder: TextEncoder,
            line_encoder: LineArtEncoder,
            dit_backbone: PanelAwareDiT,
            memory_bank: MemoryBank,
            similarity_interpreter: SimilarityInterpreter,
            device="cuda"
    ):
        super().__init__()
        self.conti_enc = conti_encoder
        self.text_enc = text_encoder
        self.line_enc = line_encoder
        self.dit = dit_backbone
        self.memory_bank = memory_bank
        self.sim_interpreter = similarity_interpreter
        self.device = device

        dit_hidden = dit_backbone.x_embedder.proj.out_channels
        self.panel_embed = nn.Embedding(4096, dit_hidden)

        self.char_proj = nn.Linear(256, dit_hidden)
        self.text_proj = nn.Linear(512, dit_hidden)
        self.conti_proj = nn.Linear(384, dit_hidden)

    def build_condition_tokens(self, conti_img, char_infos, panel_idx):
        B = conti_img.size(0)

        # 1. Conti Encoding
        z_x, g_t = self.conti_enc(conti_img)  # z_x: [B, N, 384], g_t: [B, 384]
        z_x = self.conti_proj(z_x)
        g_t_dim = self.sim_interpreter.gate_vec.in_features // 2
        if g_t.shape[-1] != g_t_dim:
            # Projection for similarity interpreter if dims mismatch
            # Assuming encoders output correct dims or using adapter here
            pass

            # 2. Panel Index Embedding
        p_t = self.panel_embed(panel_idx)  # [B, D]
        p_t = p_t.unsqueeze(1)  # [B, 1, D]

        # 3. Process Characters (Text + Memory)
        # Note: Handling variable number of characters in a batch requires padding or masking.
        # This implementation assumes the batch is processed such that we can concat tokens.

        all_char_tokens = []
        all_text_tokens = []

        # char_infos is a list of dicts (one per batch item)
        # We process each batch item to handle variable lengths

        for b_idx in range(B):
            batch_char_info = char_infos[b_idx]
            char_ids = batch_char_info["char_ids"]
            text_tokens_input = batch_char_info["text_tokens"]

            b_char_tokens = []
            b_text_tokens = []

            for i, cid in enumerate(char_ids):
                # Text Encoding
                tok_input = text_tokens_input[i].unsqueeze(0).to(self.device)
                z_text_seq, e_text_c = self.text_enc(tok_input)

                # Project text tokens to DiT dim
                z_text_seq = self.text_proj(z_text_seq)
                b_text_tokens.append(z_text_seq)

                # Memory Retrieval
                s_feats, d_feats, d_panels = self.memory_bank.get_static_dynamic(cid)

                # Canonical Static Feature
                if len(s_feats) > 0:
                    s_stack = torch.stack(s_feats).to(self.device)
                    h_static = s_stack.mean(dim=0, keepdim=True)
                else:
                    h_static = torch.zeros(1, 256, device=self.device)

                # Similarity Interpreter
                # Need to resize g_t[b_idx] and e_text_c for interpreter input dims
                # Assuming simple projection or direct usage based on config

                # For implementation simplicity, passing raw vectors:
                h_tilde = self.sim_interpreter(
                    g_t=g_t[b_idx].unsqueeze(0),  # [1, 384] -> needs matching dim logic
                    e_text_c=e_text_c,  # [1, 512] -> needs matching dim logic
                    static_feats=s_feats,
                    dyn_feats=d_feats,
                    dyn_panels=d_panels,
                    cur_panel_idx=panel_idx[b_idx].item(),
                    canonical_static=h_static,
                    device=self.device
                )

                h_tilde = self.char_proj(h_tilde)
                b_char_tokens.append(h_tilde.unsqueeze(1))

            # Stack for this batch item (concat along sequence)
            if b_char_tokens:
                all_char_tokens.append(torch.cat(b_char_tokens, dim=1))
                all_text_tokens.append(torch.cat(b_text_tokens, dim=1))
            else:
                # Handle empty character case
                all_char_tokens.append(torch.zeros(1, 0, self.dit.x_embedder.proj.out_channels, device=self.device))
                all_text_tokens.append(torch.zeros(1, 0, self.dit.x_embedder.proj.out_channels, device=self.device))

        # Pad sequences to create a batch tensor
        # Simplified: Calculating max length and padding
        max_char_len = max([t.size(1) for t in all_char_tokens])
        max_text_len = max([t.size(1) for t in all_text_tokens])

        z_char_batch = torch.zeros(B, max_char_len, self.dit.x_embedder.proj.out_channels, device=self.device)
        z_text_batch = torch.zeros(B, max_text_len, self.dit.x_embedder.proj.out_channels, device=self.device)

        for i in range(B):
            c_len = all_char_tokens[i].size(1)
            t_len = all_text_tokens[i].size(1)
            if c_len > 0: z_char_batch[i, :c_len] = all_char_tokens[i]
            if t_len > 0: z_text_batch[i, :t_len] = all_text_tokens[i]

        # 4. Concatenate All Conditions
        # [p_t; Z_x; Z_text; Z_char]
        z_in = torch.cat([p_t, z_x, z_text_batch, z_char_batch], dim=1)

        return z_in

    def forward(self, conti_img, latent_z, t, panel_idx, char_infos):
        """
        Args:
            conti_img: (B, 3, H, W)
            latent_z: (B, 4, H/8, W/8) Noised latent
            t: (B,) Timesteps
            panel_idx: (B,) Panel indices
            char_infos: List[Dict] Character metadata
        """
        cond_tokens = self.build_condition_tokens(
            conti_img, char_infos, panel_idx
        )

        # DiT Forward
        noise_pred = self.dit(latent_z, t, cond_tokens)

        return noise_pred

    @torch.no_grad()
    def update_memory(self, generated_img, char_infos, panel_idx):
        """
        Post-generation memory update (Dynamic Memory).
        """
        # Crop characters from generated_img using bboxes in char_infos
        # Encode crops using self.line_enc
        # Add to self.memory_bank
        pass