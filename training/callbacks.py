import os
import torch
import torchvision.utils as vutils
from torchvision.utils import draw_bounding_boxes
from lightning.pytorch.callbacks import Callback
from datetime import datetime
import traceback
from lightning.pytorch.loggers import MLFlowLogger

class ImagePredictionLogger(Callback):
    def __init__(self, output_dir, score_threshold=0.3):
        super().__init__()
        self.vis_dir = os.path.join(output_dir, "visualizations")
        os.makedirs(self.vis_dir, exist_ok=True)
        self.score_threshold = score_threshold

    def _denormalize_image(self, image_tensor):
        mean = torch.tensor([0.485, 0.456, 0.406], device=image_tensor.device).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=image_tensor.device).view(3, 1, 1)
        img  = (image_tensor * std + mean).clamp(0, 1)
        return (img * 255).to(torch.uint8).cpu()

    def _draw_boxes(self, image, gt_boxes, pred_boxes, pred_scores):
        img_uint8 = self._denormalize_image(image)
        
        if gt_boxes is not None and len(gt_boxes) > 0:
            img_uint8 = draw_bounding_boxes(
                img_uint8, 
                gt_boxes.cpu(), 
                colors="green", 
                width=3
            )
            
        if pred_boxes is not None and len(pred_boxes) > 0:
            keep = pred_scores >= self.score_threshold
            valid_boxes = pred_boxes[keep].cpu()
            valid_scores = pred_scores[keep].cpu()
            
            if len(valid_boxes) > 0:
                labels = [f"{s:.2f}" for s in valid_scores.tolist()]
                img_uint8 = draw_bounding_boxes(
                    img_uint8, 
                    valid_boxes, 
                    labels=labels, 
                    colors="red", 
                    width=2,
                    font_size=10
                )
                
        return img_uint8.float() / 255.0

    def _save_grid(self, trainer, batch, outputs, batch_idx, phase, epoch):
        if not outputs or "preds1" not in outputs:
            return
            
        idx = 0
        image1 = batch.get("image1", None)
        image2 = batch.get("image2", None)
        
        if image1 is None or image2 is None:
            return
            
        gt_boxes1 = batch.get("target_bbox_1", [torch.zeros((0, 4))])[idx]
        gt_boxes2 = batch.get("target_bbox_2", [torch.zeros((0, 4))])[idx]

        preds1 = outputs["preds1"][idx]
        preds2 = outputs["preds2"][idx]

        vis_img1 = self._draw_boxes(image1[idx], gt_boxes1, preds1["boxes"], preds1["scores"])
        vis_img2 = self._draw_boxes(image2[idx], gt_boxes2, preds2["boxes"], preds2["scores"])

        grid = vutils.make_grid([vis_img1, vis_img2], nrow=2, padding=4, pad_value=0.8)

        phase_dir = os.path.join(self.vis_dir, phase)
        os.makedirs(phase_dir, exist_ok=True)
        fname = os.path.join(phase_dir, f"epoch{epoch:03d}_batch{batch_idx:04d}.png")
        
        vutils.save_image(grid, fname)

        if trainer.logger and isinstance(trainer.logger, MLFlowLogger):
            trainer.logger.experiment.log_artifact(
                run_id=trainer.logger.run_id, 
                local_path=fname, 
                artifact_path=f"visualizations/{phase}" # Groups images neatly in the UI
            )

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx < 5:  # Save first 5 batches of validation
            self._save_grid(trainer, batch, outputs, batch_idx, "val", pl_module.current_epoch)

    def _save_all_in_batch(self, trainer, batch, outputs, batch_idx, phase):
        """Like _save_grid, but saves every sample in the batch instead of just index 0
        and doesn't cap the number of batches -- used for test so a full run's worth of
        predictions can be reviewed, not just a small preview."""
        if not outputs or "preds1" not in outputs:
            return

        image1 = batch.get("image1", None)
        image2 = batch.get("image2", None)
        if image1 is None or image2 is None:
            return

        batch_size = image1.shape[0]
        phase_dir = os.path.join(self.vis_dir, phase)
        os.makedirs(phase_dir, exist_ok=True)

        for i in range(batch_size):
            gt_boxes1 = batch["target_bbox_1"][i]
            gt_boxes2 = batch["target_bbox_2"][i]
            preds1 = outputs["preds1"][i]
            preds2 = outputs["preds2"][i]

            vis_img1 = self._draw_boxes(image1[i], gt_boxes1, preds1["boxes"], preds1["scores"])
            vis_img2 = self._draw_boxes(image2[i], gt_boxes2, preds2["boxes"], preds2["scores"])
            grid = vutils.make_grid([vis_img1, vis_img2], nrow=2, padding=4, pad_value=0.8)

            # Manual-annotated samples carry location_id/class_name; regular pipeline
            # samples carry city/seq_id instead -- key the filename off whichever is there.
            if "location_id" in batch:
                sample_key = f"{batch['location_id'][i]}_{batch['class_name'][i]}"
            else:
                sample_key = f"{batch['city'][i]}_{batch['seq_id'][i]}"
            fname = os.path.join(phase_dir, f"{sample_key}_b{batch_idx:04d}_i{i}.png")

            vutils.save_image(grid, fname)

            if trainer.logger and isinstance(trainer.logger, MLFlowLogger):
                trainer.logger.experiment.log_artifact(
                    run_id=trainer.logger.run_id,
                    local_path=fname,
                    artifact_path=f"visualizations/{phase}"
                )

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._save_all_in_batch(trainer, batch, outputs, batch_idx, "test")

            

class PrintEpochMetricsCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        # Ignore the pre-training sanity checks
        if trainer.sanity_checking:
            return

        # Lightning stores all your self.log() values in trainer.callback_metrics
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch

        def fmt(key):
            v = metrics.get(f"{key}_epoch", metrics.get(key))
            return f"{v.item():.4f}" if v is not None else "N/A"
            
        t = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'='*70}")
        print(f" [{t}]  EPOCH {epoch}")
        print(f"  Train Loss : {fmt('train_loss')}")
        print(f"  Val   Loss : {fmt('val_loss')}")
        print(f"  Val   mAP  : {fmt('val_mAP')}")
        print(f"  Val mAP@50 : {fmt('val_mAP_50')}") 
        print(f"  Val mAP@75 : {fmt('val_mAP_75')}") 

        print(f"{'='*70}\n")

class SanityCheckCallback(Callback):
    """
    Runs a forward pass on a single fixed batch at the start of training
    and logs shapes and loss value — helps catch shape mismatches early.
    """
    def __init__(self, output_dir):
        super().__init__()
        self.output_dir = output_dir
        self._done = False
    
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._done:
            return
        self._done = True

        device = pl_module.device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        
        print('\n' + "="*60)
        print(' SANITY CHECK - single batch forward pass')
        print("device:", device)
        print(f' image1 shape : {batch["image1"].shape}')
        print(f' image2 shape : {batch["image2"].shape}')

        if batch.get("depth1") is not None and isinstance(batch["depth1"], torch.Tensor):
            print(f" depth1 shape : {batch['depth1'].shape}")
        
        try:
            with torch.no_grad():
                out1, out2 = pl_module(batch)
            loss = pl_module.model.compute_loss(batch, out1, out2)
            print(f' Loss value : {loss.item():.4f}')
        except Exception as e:
            print(f"  ERROR during sanity check forward pass: {e}")
            traceback.print_exc()
        
        print('='*60 + '\n')
        # save a sample input image for visual inspection
        save_path = os.path.join(self.output_dir, "sanity_check_inputs.png")
        grid = vutils.make_grid(
            torch.cat([batch["image1"][:4], batch["image2"][:4]], dim=0),
            nrow=4, normalize=True
        )
        vutils.save_image(grid, save_path)
        print(f"  Sample input grid saved → {save_path}\n")

