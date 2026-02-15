"""
PyTorch Dataset and DataLoader for tool-calling fine-tuning.

Architecture: Wraps the synthetic dataset into a standard PyTorch Dataset that tokenizes
on-the-fly and handles padding/truncation. The collate function pads to the longest
sequence in each batch (dynamic padding) rather than max_seq_len, saving compute.

Labels are set to -100 for all tokens except the decision token position (the token
immediately after "Assistant:"), so the loss focuses entirely on the tool-call decision.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast

from configs.experiment_config import CONFIG
from data.synthetic_generator import ToolExample


class ToolCallingDataset(Dataset):
    """PyTorch Dataset that tokenizes ToolExamples and builds per-token labels.

    The label tensor is -100 everywhere except at the final token position (the
    decision token), where it holds the token ID of <|tool_call|> or <|no_tool|>.
    This means cross-entropy loss is computed only on the decision, not the prompt.
    """

    def __init__(
        self,
        examples: list[ToolExample],
        tokenizer: PreTrainedTokenizerFast,
        max_seq_len: int = CONFIG.data.max_seq_len,
    ) -> None:
        """
        Pre: examples is non-empty, tokenizer has <|tool_call|> and <|no_tool|> tokens.
        Post: self[i] returns a dict with 'input_ids', 'attention_mask', and 'labels' tensors.
        """
        if not examples:
            raise ValueError("Cannot create dataset from empty example list")

        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.examples[idx]

        encoding = self.tokenizer(
            example.formatted,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)       # (seq_len,)
        attention_mask = encoding["attention_mask"].squeeze(0)  # (seq_len,)

        # Labels: -100 everywhere except the last token (the decision token)
        labels = torch.full_like(input_ids, fill_value=-100)
        labels[-1] = input_ids[-1]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _make_collate_fn(pad_token_id: int):
    """Create a collate function closed over the correct pad_token_id.

    We need the actual pad token ID for input_ids padding. Constructing via closure
    avoids passing the tokenizer into the DataLoader collate.
    """

    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)

        input_ids_list = []
        attention_mask_list = []
        labels_list = []

        for item in batch:
            seq_len = item["input_ids"].size(0)
            pad_len = max_len - seq_len

            input_ids_list.append(torch.nn.functional.pad(
                item["input_ids"], (0, pad_len), value=pad_token_id,
            ))
            attention_mask_list.append(torch.nn.functional.pad(
                item["attention_mask"], (0, pad_len), value=0,
            ))
            labels_list.append(torch.nn.functional.pad(
                item["labels"], (0, pad_len), value=-100,
            ))

        return {
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "labels": torch.stack(labels_list),
        }

    return collate_fn


def create_dataloaders(
    examples: list[ToolExample],
    tokenizer: PreTrainedTokenizerFast,
    config: type(CONFIG) = CONFIG,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Split examples into train/val/test and return three DataLoaders.

    Pre: examples is non-empty, split ratios in config sum to 1.0,
         tokenizer has decision tokens in vocabulary.
    Post: returns (train_loader, val_loader, test_loader) with deterministic splits
          based on config.data.seed. No data leakage between splits.
    """
    if not examples:
        raise ValueError("Cannot create dataloaders from empty example list")

    data_cfg = config.data
    train_cfg = config.train

    ratio_sum = data_cfg.train_ratio + data_cfg.val_ratio + data_cfg.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.4f} "
            f"(train={data_cfg.train_ratio}, val={data_cfg.val_ratio}, test={data_cfg.test_ratio})"
        )

    # Deterministic shuffle before splitting
    generator = torch.Generator().manual_seed(data_cfg.seed)
    indices = torch.randperm(len(examples), generator=generator).tolist()
    shuffled = [examples[i] for i in indices]

    n = len(shuffled)
    n_train = int(n * data_cfg.train_ratio)
    n_val = int(n * data_cfg.val_ratio)
    # Test gets the remainder to avoid off-by-one rounding issues
    train_examples = shuffled[:n_train]
    val_examples = shuffled[n_train:n_train + n_val]
    test_examples = shuffled[n_train + n_val:]

    train_ds = ToolCallingDataset(train_examples, tokenizer)
    val_ds = ToolCallingDataset(val_examples, tokenizer)
    test_ds = ToolCallingDataset(test_examples, tokenizer)

    collate = _make_collate_fn(tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(train_cfg.seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    return train_loader, val_loader, test_loader
