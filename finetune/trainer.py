"""
Mixed-precision fine-tuning loop for GPT-2 Small on tool-calling decisions.

Architecture: Standard PyTorch training loop with gradient accumulation (effective batch=16
from physical batch=4) and mixed precision (fp16) to fit within 12GB VRAM. The loss is
computed only on the decision token position (labels are -100 elsewhere), so the model
learns to predict <|tool_call|> vs <|no_tool|> given the prompt context.

Key design choice: we train the FULL model (not LoRA/adapters) because we want the
interpretability analysis to examine how the pretrained circuits adapt to this new task,
not how an adapter layer routes around them.

Ownership: Called from the main training script. Depends on model_utils for checkpoint I/O,
data.token_utils for decision token IDs, and utils for memory/logging.
"""

import torch
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast, get_linear_schedule_with_warmup

from configs.experiment_config import ExperimentConfig
from data.token_utils import get_decision_token_ids
from finetune.model_utils import save_checkpoint
from utils.logging_utils import setup_logger, log_metrics
from utils.memory_utils import log_memory, clear_gpu_cache


class Trainer:
    """Manages the full fine-tuning lifecycle: training, validation, checkpointing.

    Tracks per-class accuracy (tool_call vs no_tool) separately to detect class collapse,
    where the model degenerates into always predicting one class. This is a real risk
    with binary classification on imbalanced data.
    """

    def __init__(
        self,
        model: GPT2LMHeadModel,
        tokenizer: PreTrainedTokenizerFast,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: ExperimentConfig,
    ) -> None:
        if not len(train_loader):
            raise ValueError("train_loader is empty")
        if not len(val_loader):
            raise ValueError("val_loader is empty")

        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        token_ids = get_decision_token_ids(tokenizer)
        self.tool_call_id = token_ids[config.model.tool_call_token]
        self.no_tool_id = token_ids[config.model.no_tool_token]

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.train.lr,
            weight_decay=config.train.weight_decay,
        )

        total_steps = (
            len(train_loader) * config.train.epochs
            // config.train.gradient_accumulation_steps
        )
        warmup_steps = int(total_steps * config.train.warmup_ratio)

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        self.scaler = GradScaler(enabled=config.train.fp16)
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.global_step = 0

        self.logger = setup_logger("trainer", config.paths.logs_dir)

    def train(self) -> dict:
        """Run the full training loop across all epochs.

        Post: returns dict with keys {train_losses, val_losses, val_tool_accs, val_no_tool_accs}
              each being a list of per-epoch values. Model checkpoint for best val_loss is
              saved to config.paths.checkpoint_dir.
        """
        history = {
            "train_losses": [],
            "val_losses": [],
            "val_tool_accs": [],
            "val_no_tool_accs": [],
        }

        log_memory(self.logger, "training_start")

        for epoch in range(self.config.train.epochs):
            self.logger.info("Epoch %d/%d", epoch + 1, self.config.train.epochs)
            train_loss = self._train_epoch(epoch)
            val_result = self._validate()

            history["train_losses"].append(train_loss)
            history["val_losses"].append(val_result["val_loss"])
            history["val_tool_accs"].append(val_result["tool_accuracy"])
            history["val_no_tool_accs"].append(val_result["no_tool_accuracy"])

            log_metrics(self.logger, "epoch_summary", epoch, {
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_result["val_loss"], 4),
                "tool_acc": round(val_result["tool_accuracy"], 4),
                "no_tool_acc": round(val_result["no_tool_accuracy"], 4),
            })

            # Early stopping check happens per-eval inside _train_epoch too,
            # but we also do an epoch-level check for the final epoch summary
            if self.patience_counter >= self.config.train.patience:
                self.logger.info(
                    "Early stopping triggered after %d eval rounds without improvement",
                    self.patience_counter,
                )
                break

        return history

    def _train_epoch(self, epoch: int) -> float:
        """Run one training epoch with gradient accumulation and periodic validation.

        Pre: epoch >= 0.
        Post: returns mean training loss for this epoch.
        """
        self.model.train()
        epoch_loss = 0.0
        n_batches = 0
        accum_steps = self.config.train.gradient_accumulation_steps

        progress = tqdm(self.train_loader, desc=f"Train epoch {epoch + 1}")
        for batch_idx, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast("cuda", enabled=self.config.train.fp16):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                # Scale loss by accumulation steps so gradient magnitude stays consistent
                # regardless of how many micro-batches we accumulate over
                loss = outputs.loss / accum_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.train.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                # Periodic validation and checkpointing
                if self.global_step % self.config.train.eval_every_n_steps == 0:
                    val_result = self._validate()
                    self._maybe_save_and_update_patience(val_result, epoch)
                    self.model.train()

                    if self.patience_counter >= self.config.train.patience:
                        break

            epoch_loss += outputs.loss.item()
            n_batches += 1
            progress.set_postfix(loss=f"{outputs.loss.item():.4f}")

        return epoch_loss / max(n_batches, 1)

    def _validate(self) -> dict:
        """Evaluate on validation set, returning loss and per-class accuracy.

        Post: returns dict with keys {val_loss, tool_accuracy, no_tool_accuracy}.
              Per-class tracking catches degenerate models that always predict one class.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        tool_correct = 0
        tool_total = 0
        no_tool_correct = 0
        no_tool_total = 0

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                with autocast("cuda", enabled=self.config.train.fp16):
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )

                total_loss += outputs.loss.item()
                n_batches += 1

                # Per-class accuracy: check prediction at the decision token position
                tc, tt, nc, nt = self._count_class_predictions(
                    outputs.logits, input_ids, labels,
                )
                tool_correct += tc
                tool_total += tt
                no_tool_correct += nc
                no_tool_total += nt

        val_loss = total_loss / max(n_batches, 1)
        tool_acc = tool_correct / max(tool_total, 1)
        no_tool_acc = no_tool_correct / max(no_tool_total, 1)

        log_memory(self.logger, "validation_end")

        return {
            "val_loss": val_loss,
            "tool_accuracy": tool_acc,
            "no_tool_accuracy": no_tool_acc,
        }

    def _count_class_predictions(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        """Count correct predictions broken down by true class.

        Labels use -100 for non-decision positions (standard HuggingFace ignore index).
        We find the decision position per example and check whether the model's top
        prediction among {tool_call_id, no_tool_id} matches the true label.

        Post: returns (tool_correct, tool_total, no_tool_correct, no_tool_total).
        """
        tool_correct = 0
        tool_total = 0
        no_tool_correct = 0
        no_tool_total = 0

        batch_size = input_ids.shape[0]
        for i in range(batch_size):
            # Find the position where the label is not -100 (the decision position)
            label_mask = labels[i] != -100
            if not label_mask.any():
                continue

            # The decision position: last non-masked label
            decision_pos = label_mask.nonzero(as_tuple=False)[-1].item()
            true_label = labels[i, decision_pos].item()

            # Compare logits for the two decision tokens at this position
            # Shift by -1 because GPT-2 logits at position t predict token t+1
            logit_pos = decision_pos - 1
            if logit_pos < 0:
                continue

            tool_logit = logits[i, logit_pos, self.tool_call_id]
            no_tool_logit = logits[i, logit_pos, self.no_tool_id]
            predicted = self.tool_call_id if tool_logit > no_tool_logit else self.no_tool_id

            if true_label == self.tool_call_id:
                tool_total += 1
                tool_correct += int(predicted == true_label)
            elif true_label == self.no_tool_id:
                no_tool_total += 1
                no_tool_correct += int(predicted == true_label)

        return tool_correct, tool_total, no_tool_correct, no_tool_total

    def _get_decision_logits(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract logits at the decision position for the two special tokens.

        Pre: logits shape is (batch, seq_len, vocab_size); input_ids shape is (batch, seq_len).
        Post: returns (tool_call_logits, no_tool_logits) each of shape (batch,).

        Finds the position of the last non-pad token in each sequence (the position
        just before the decision token) and extracts logits for both decision token IDs.
        """
        batch_size = logits.shape[0]
        pad_id = self.tokenizer.pad_token_id

        # Last non-pad position per sequence — this is where the model predicts the next token
        seq_lens = (input_ids != pad_id).sum(dim=1) - 1  # shape: (batch,)
        seq_lens = seq_lens.clamp(min=0)

        batch_indices = torch.arange(batch_size, device=logits.device)
        decision_logits = logits[batch_indices, seq_lens]  # (batch, vocab_size)

        tool_call_logits = decision_logits[:, self.tool_call_id]
        no_tool_logits = decision_logits[:, self.no_tool_id]

        return tool_call_logits, no_tool_logits

    def _maybe_save_and_update_patience(self, val_result: dict, epoch: int) -> None:
        """Save checkpoint if val loss improved; otherwise increment patience counter."""
        val_loss = val_result["val_loss"]

        log_metrics(self.logger, "validation", self.global_step, {
            "val_loss": round(val_loss, 4),
            "tool_acc": round(val_result["tool_accuracy"], 4),
            "no_tool_acc": round(val_result["no_tool_accuracy"], 4),
        })

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.patience_counter = 0

            checkpoint_path = self.config.paths.checkpoint_dir / "best"
            save_checkpoint(
                self.model, self.tokenizer, self.optimizer,
                epoch, self.global_step, val_loss, checkpoint_path,
            )
            self.logger.info(
                "New best val_loss=%.4f — checkpoint saved to %s",
                val_loss, checkpoint_path,
            )
        else:
            self.patience_counter += 1
            self.logger.info(
                "No improvement (val_loss=%.4f, best=%.4f, patience=%d/%d)",
                val_loss, self.best_val_loss,
                self.patience_counter, self.config.train.patience,
            )
