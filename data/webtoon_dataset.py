import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class WebtoonDataset(Dataset):
    def __init__(
            self,
            root_dir,
            split="train",
            image_size=512,
            tokenizer=None,
            max_text_len=64,
            max_refs=8  # 논문 Table 6 참조 (최대 8개까지 실험)
    ):
        """
        Args:
            root_dir (str): 데이터셋 루트 경로. 구조는 다음과 같다고 가정:
                            root_dir/
                                images/ (conti_*.png, line_*.png, ref_*.png)
                                metadata.json
            split (str): 'train', 'val', 'test' 중 하나.
            image_size (int): 이미지 리사이즈 크기 (기본 512).
            tokenizer: 텍스트 인코더용 토크나이저 (HuggingFace 등).
            max_text_len (int): 텍스트 토큰 최대 길이.
            max_refs (int): 캐릭터당 최대 레퍼런스 이미지 수.
        """
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.max_refs = max_refs

        # 메타데이터 로드
        meta_path = os.path.join(root_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found at {meta_path}")

        with open(meta_path, 'r', encoding='utf-8') as f:
            full_metadata = json.load(f)

        # Split에 맞는 데이터 필터링
        self.data = [item for item in full_metadata if item['split'] == split]

        # 이미지 전처리: 0~1 사이 값으로 정규화 및 리사이즈
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # [0, 1] 범위로 변환
            transforms.Normalize(mean=[0.5], std=[0.5])  # [-1, 1] 범위로 정규화 (DiT 표준)
        ])

        # 선화(Line Art)는 Grayscale 1채널로 처리 (논문 Section 5.1.3)
        self.line_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 1. 파일 경로 설정
        conti_path = os.path.join(self.root_dir, "images", item['conti_file'])
        line_path = os.path.join(self.root_dir, "images", item['line_file'])

        # 2. 이미지 로드 및 변환
        conti_img = Image.open(conti_path).convert('RGB')
        line_img = Image.open(line_path).convert('RGB')  # 변환 전 RGB로 로드

        conti_tensor = self.transform(conti_img)  # [3, 512, 512]
        line_tensor = self.line_transform(line_img)  # [1, 512, 512] - LineArtEncoder 입력용

        # 3. 캐릭터 정보 처리 (Multi-character 지원)
        # item['characters']는 리스트 형태: [{"id": 0, "text": "HERO_A...", "refs": ["ref1.png", ...]}, ...]
        char_infos = {
            "char_ids": [],
            "text_tokens": [],
            "static_refs": [],  # [C, K, 1, H, W]
            "bboxes": []
        }

        for char_data in item['characters']:
            # 3-1. 텍스트 토큰화
            text_desc = char_data.get('text', "")
            if self.tokenizer:
                tokens = self.tokenizer(
                    text_desc,
                    max_length=self.max_text_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                ).input_ids.squeeze(0)
            else:
                # 토크나이저가 없는 경우 (디버그용 더미)
                tokens = torch.zeros(self.max_text_len, dtype=torch.long)

            # 3-2. Static References 로드
            ref_files = char_data.get('refs', [])[:self.max_refs]  # 최대 K개 선택
            ref_tensors = []
            for ref_file in ref_files:
                ref_path = os.path.join(self.root_dir, "images", ref_file)
                ref_img = Image.open(ref_path).convert('RGB')
                ref_tensors.append(self.line_transform(ref_img))  # [1, 512, 512]

            # 레퍼런스가 부족할 경우 패딩하거나 비워둠 (여기선 0 패딩 처리 예시)
            if len(ref_tensors) == 0:
                # 최소 1개는 있어야 에러 방지 (Blank image)
                ref_tensors.append(torch.zeros(1, self.image_size, self.image_size))

            # Stack references: [K, 1, H, W]
            ref_stack = torch.stack(ref_tensors)

            char_infos["char_ids"].append(char_data['id'])
            char_infos["text_tokens"].append(tokens)
            char_infos["static_refs"].append(ref_stack)

            # Bounding Box (Layout IoU 평가용, [x1, y1, x2, y2] 비율 좌표)
            bbox = char_data.get('bbox', [0.0, 0.0, 1.0, 1.0])
            char_infos["bboxes"].append(torch.tensor(bbox, dtype=torch.float32))

        # 4. 배치 구성을 위한 Collator에서 처리를 쉽게 하기 위해 리스트 반환이 아닌
        #    개별 데이터 항목으로 반환. DataLoader의 collate_fn에서 패딩 처리 필요.

        return {
            "panel_idx": item['panel_index'],  # Episode 내 순서 (Memory Update용)
            "conti_img": conti_tensor,
            "line_img": line_tensor,  # Ground Truth
            "char_infos": char_infos
        }


def custom_collate_fn(batch):
    """
    가변 길이의 캐릭터 리스트를 처리하기 위한 Custom Collator
    """
    panel_idxs = torch.tensor([b['panel_idx'] for b in batch])
    conti_imgs = torch.stack([b['conti_img'] for b in batch])
    line_imgs = torch.stack([b['line_img'] for b in batch])

    # char_infos는 리스트의 리스트 형태이므로 별도 처리
    # 각 샘플별 캐릭터 정보는 리스트로 유지 (모델 내부에서 루프 처리)
    char_infos_list = [b['char_infos'] for b in batch]

    return {
        "panel_idx": panel_idxs,
        "conti_img": conti_imgs,
        "line_img": line_imgs,
        "char_infos": char_infos_list
    }