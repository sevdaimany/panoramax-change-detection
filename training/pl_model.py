import torch
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from torchmetrics.detection import MeanAveragePrecision
from torchmetrics import MeanMetric
from cyws360.model import Model
from cyws360.geometry import remove_bboxes_with_area_less_than, suppress_overlapping_bboxes
from cyws360.model import extract_single_bbox_result
import numpy as np
import gc

class PLModel(LightningModule):
    
    def __init__(self, args, intraclasse, load_weights_from=None):
        super().__init__()
        self.save_hyperparameters()
        self.args = args
        self.intraclasse = intraclasse
        self.model = Model(args, intraclasse, load_weights_from=load_weights_from)

        print(f"[INFO] Number of trainable parameters: {self.count_trainable_parameters()}")

        self.train_map = MeanAveragePrecision(iou_type="bbox", box_format="xyxy")
        self.val_map   = MeanAveragePrecision(iou_type="bbox", box_format="xyxy")
        self.test_map  = MeanAveragePrecision(iou_type="bbox", box_format="xyxy")

    def forward(self, batch):
        return self.model(batch)
    
    def training_step(self, batch, batch_idx):
        image1_outputs, image2_outputs = self(batch)
        # Compute loss here based on your model's outputs and the ground truth
        loss = self.model.compute_loss(batch, image1_outputs, image2_outputs)
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss}
    
    def validation_step(self, batch, batch_idx):
        image1_outputs, image2_outputs = self(batch)
        val_loss = self.model.compute_loss(batch, image1_outputs, image2_outputs)
        
        # Log the loss
        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        
        # Convert logits to bounding boxes
        det_samples1, det_samples2 = self.model.get_bboxes_from_logits(
            image1_outputs, image2_outputs, batch)
            
        preds1 = self._decode_predictions(det_samples1) # Convert raw model outputs to mAP-compatible format
        preds2 = self._decode_predictions(det_samples2)
        targets = self._build_targets(batch)
        preds  = preds1 + preds2

        if targets is not None:
            self.val_map.update(preds, targets)

        return {"val_loss": val_loss.detach(), "preds1": preds1, "preds2": preds2}


    def on_validation_epoch_end(self):
        gc.collect()
        torch.cuda.empty_cache()

        # Compute the final metric dictionary for the whole epoch
        mAP_dict = self.val_map.compute()
        
        self.log_dict({
            "val_mAP":    mAP_dict["map"],
            "val_mAP_50": mAP_dict["map_50"],
            "val_mAP_75": mAP_dict["map_75"],
        }, prog_bar=True, logger=True)
        
        # Reset the metric so it's clean for the next epoch
        self.val_map.reset()
        torch.cuda.empty_cache()

    def test_step(self, batch, batch_idx):
        image1_outputs, image2_outputs = self(batch)
        det_samples1, det_samples2 = self.model.get_bboxes_from_logits(
            image1_outputs, image2_outputs, batch
        )
        preds1   = self._decode_predictions(det_samples1)
        preds2   = self._decode_predictions(det_samples2)
        targets  = self._build_targets(batch)

        if targets is not None:
            self.test_map.update(preds1 + preds2, targets)
    
        return {"preds1": preds1, "preds2": preds2}

    def on_test_epoch_end(self):
        mAP_dict = self.test_map.compute()
        
        self.log_dict({
            "test_mAP":    mAP_dict["map"],
            "test_mAP_50": mAP_dict["map_50"],
            "test_mAP_75": mAP_dict["map_75"],
        }, prog_bar=True, logger=True)
        
        self.test_map.reset()

    def on_train_epoch_end(self):
        # Force PyTorch to clean up fragmented VRAM at the end of every training loop
        torch.cuda.empty_cache()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay) 
        return optimizer
    
    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def _decode_predictions(self, outputs, score_threshold=0.3,
                            min_area=4, max_dets=100):
        """
        Convert raw CenterNet outputs to a list of dicts compatible with
        torchmetrics MeanAveragePrecision:
            [{"boxes": Tensor[N,4], "scores": Tensor[N], "labels": Tensor[N]}, ...]
        """
        results = []
        for det in outputs:
            extracted = extract_single_bbox_result(det)
            if len(extracted) == 0 or extracted.ndim != 2:
                results.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)})
                continue
            
            filtered = remove_bboxes_with_area_less_than(extracted, min_area)
            if len(filtered) == 0:
                results.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)})
                continue
                
            boxes, scores = suppress_overlapping_bboxes(filtered[:, :4], filtered[:, 4])
            keep = scores >= score_threshold
            
            # boxes  = torch.from_numpy(boxes[keep][:max_dets]).float().to(self.device)
            # scores = torch.from_numpy(scores[keep][:max_dets]).float().to(self.device)
            
            boxes  = torch.from_numpy(boxes[keep][:max_dets]).detach().float()
            scores = torch.from_numpy(scores[keep][:max_dets]).detach().float()


            # FORCE ALL PREDICTIONS TO CLASS 0
            # labels = torch.zeros(len(scores), dtype=torch.long, device=self.device)
            labels = torch.zeros(len(scores), dtype=torch.long)

            
            results.append({"boxes": boxes, "scores": scores, "labels": labels})
        return results

    def _build_targets(self, batch):
        """
        Reads the bounding boxes parsed by the DataLoader and safely
        formats them for TorchMetrics MeanAveragePrecision.
        """
        if "target_bbox_1" not in batch:
            return None
            
        targets = []
        batch_size = len(batch["target_bbox_1"])
        
        # 1. Process all "Before" targets
        for i in range(batch_size):
            # boxes = batch["target_bbox_1"][i].to(self.device)
            boxes = batch["target_bbox_1"][i].cpu() # Keep targets on CPU to avoid GPU memory issues

            
            # FIX: Force all labels to 0 for binary Change Detection!
            # labels = torch.zeros_like(batch["target_bbox_labels1"][i]).to(self.device)
            labels = torch.zeros_like(batch["target_bbox_labels1"][i]).cpu() # Keep targets on CPU to avoid GPU memory issues

            targets.append({"boxes": boxes, "labels": labels})
            
        # 2. Process all "After" targets
        for i in range(batch_size):
            # boxes = batch["target_bbox_2"][i].to(self.device)
            boxes = batch["target_bbox_2"][i].cpu() # Keep targets on CPU to avoid GPU memory issues
            
            # FIX: Force to 0
            # labels = torch.zeros_like(batch["target_bbox_labels2"][i]).to(self.device)
            labels = torch.zeros_like(batch["target_bbox_labels2"][i]).cpu() # Keep targets on CPU to avoid GPU memory issues

            targets.append({"boxes": boxes, "labels": labels})
            
        return targets