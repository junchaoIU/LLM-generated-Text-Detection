"""可选 HF Trainer 与检查点检测接口，标签与 split 必须明确。"""

import inspect
from pathlib import Path

import numpy as np

from opendetectrl.core.base import BaseDetector
from opendetectrl.datasets.provenance import audit_splits
from opendetectrl.experiments.artifacts import write_json


class HFDetectorTrainer:
    def __init__(self, spec, output_dir, seed=0):
        self.spec, self.output_dir, self.seed = spec, Path(output_dir), seed

    def train(self, splits):
        if self.spec.model is None:
            raise FileNotFoundError("训练必须提供 ModelSpec")
        if set(splits) != {"train", "validation", "calibration", "test"}:
            raise ValueError("训练需要隔离的四个 split")
        if any(r["text_overlap"] or r["source_overlap"] for r in audit_splits(splits)["overlaps"]):
            raise ValueError("训练 split 存在来源泄漏")
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from opendetectrl.core.model_manager import ModelManager

        path = ModelManager().resolve(self.spec.model)
        labels = self.spec.label2id
        if any(s.label not in labels.values() for rows in splits.values() for s in rows):
            raise ValueError("数据标签与训练 label2id 不一致")
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=self.spec.model.local_files_only,
            trust_remote_code=self.spec.model.trust_remote_code,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model_kwargs = {
            "num_labels": len(labels),
            "id2label": {v: k for k, v in labels.items()},
            "label2id": labels,
            "local_files_only": self.spec.model.local_files_only,
            "trust_remote_code": self.spec.model.trust_remote_code,
        }
        if self.spec.model.dtype and self.spec.model.dtype != "auto":
            model_kwargs["torch_dtype"] = getattr(torch, self.spec.model.dtype)
        model = AutoModelForSequenceClassification.from_pretrained(path, **model_kwargs)
        model.config.pad_token_id = tokenizer.pad_token_id
        max_length = self.spec.max_length
        # 二分类输入仍为 0=human/1=AI；模型类别顺序由显式 label2id 决定。
        binary_mapping = (
            {0: labels["human"], 1: labels["ai"]} if set(labels) == {"human", "ai"} else None
        )
        if binary_mapping is not None and self.spec.ai_class_index != labels["ai"]:
            raise ValueError("ai_class_index 必须匹配 label2id 的 ai 类别")

        class Records:
            def __init__(self, rows):
                self.rows = rows

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                sample = self.rows[index]
                value = tokenizer(sample.text, truncation=True, max_length=max_length)
                value["labels"] = (
                    binary_mapping[sample.label] if binary_mapping is not None else sample.label
                )
                return value

        arguments = dict(
            output_dir=str(self.output_dir),
            num_train_epochs=self.spec.epochs,
            learning_rate=self.spec.learning_rate,
            per_device_train_batch_size=self.spec.batch_size,
            per_device_eval_batch_size=self.spec.batch_size,
            seed=self.seed,
            data_seed=self.seed,
            report_to=[],
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
        )
        parameters = inspect.signature(TrainingArguments).parameters
        arguments["eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"] = (
            "epoch"
        )
        if "use_cpu" in parameters:
            arguments["use_cpu"] = self.spec.model.device == "cpu"
        trainer_kwargs = dict(
            model=model,
            args=TrainingArguments(**arguments),
            train_dataset=Records(splits["train"]),
            eval_dataset=Records(splits["validation"]),
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        trainer_kwargs[
            "processing_class"
            if "processing_class" in inspect.signature(Trainer).parameters
            else "tokenizer"
        ] = tokenizer
        from opendetectrl.core.resources import check_resources

        class ResourceCallback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                check_resources()
                return control

        trainer = Trainer(**trainer_kwargs, callbacks=[ResourceCallback()])
        checkpoint = self.output_dir / "detector"
        try:
            trainer.train(resume_from_checkpoint=self.spec.resume_checkpoint)
            check_resources()
            trainer.save_model(str(checkpoint))
            tokenizer.save_pretrained(str(checkpoint))
        finally:
            if not getattr(model, "hf_device_map", None):
                model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        info = {
            "schema_version": 1,
            "label2id": labels,
            "ai_class_index": self.spec.ai_class_index,
            "training_seed": self.seed,
            "fit_split": "train",
            "selection_split": "validation",
            "calibration_split": "calibration",
            "test_used_for_training": False,
            "source_model": path,
            "validation_status": "unverified",
        }
        write_json(checkpoint / "training_manifest.json", info)
        return {"status": "pass", "model_path": str(checkpoint), "manifest": info}


class TrainedClassifier(BaseDetector):
    def __init__(
        self, model_path, ai_class_index, batch_size=32, seed=0, device=None, max_length=512
    ):
        super().__init__(batch_size=batch_size, seed=seed, device=device)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model, loading = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, output_loading_info=True
        )
        if any(
            any(marker in key for marker in ("classifier", "classification_head", "score."))
            for key in loading.get("missing_keys", [])
        ):
            raise FileNotFoundError(
                "检查点缺少训练好的分类头，不能将随机初始化分类器当作 AI 检测器"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if (
            type(ai_class_index) is not int
            or not 0 <= ai_class_index < self.model.config.num_labels
        ):
            raise ValueError("AI 类索引与模型输出不一致")
        self.ai_class_index, self.batch_size, self.seed = ai_class_index, batch_size, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length, self._scoring = max_length, False
        self.model.to(self.device).eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def predict_proba(self, texts):
        import torch

        results = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                encoded = self.tokenizer(
                    texts[start : start + self.batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)
                probabilities = self.model(**encoded).logits.softmax(-1)
                results.extend(probabilities.cpu().tolist())
        return np.asarray(results)

    def score(self, texts):
        return self.predict_proba(texts)[:, self.ai_class_index]
