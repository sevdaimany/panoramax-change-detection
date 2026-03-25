import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from PIL import Image
import torch
import os
import json
import kornia as K
import numpy as np
import torch
from utils import (
    read_image_as_tensor,
    normalise_image,
    convert_kornia_transformation_matrix_to_normalised_coordinates,
    plot_correspondences,
    undo_imagenet_normalization,
    read_image_as_pilrgb
)
from cyws360.segmentation import segment_image
from cyws360.depthpromodule import depth,unidepths
from pathlib import Path
import matplotlib.pyplot as plt
import DAP.test.infer as DAP_infer 
from cyws360.registeration_module import estimate_Rt_using_points_panorama
import time



class ChangeDetectionDataset(Dataset):
    def __init__(self, precomputed_dir, split="train"):
        """
        precomputed_dir: The path where you saved the .pt files 
                         (e.g., "output_dir/precomputed/train")
        """
        self.precomputed_dir = Path(precomputed_dir)
        self.split = split        
        self.data_files = sorted(list(self.precomputed_dir.glob("*.pt")))
        
        print(f"[INFO] Initialized dataset with {len(self.data_files)} precomputed samples for split '{split}'")
        # print(f"[INFO] Loading {len(self.data_files)} files into RAM...")
        # LOAD EVERYTHING INTO MEMORY ONCE
        # self.cached_data = [torch.load(f, map_location='cpu') for f in self.data_files]

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        # Load the precomputed dictionary
        file_path = self.data_files[idx]
        item = torch.load(file_path, map_location='cpu')
        return item
        # return self.cached_data[idx]

def change_detection_collate_fn(batch):
    """
    Combines a list of single-item dictionaries into a single batched dictionary.
    """
    batched_data = {}
    
    keys = batch[0].keys()
    
    for key in keys:
        # Extract the values for this specific key across all items in the batch
        values = [item[key] for item in batch]
        
        # 1. Handle Tensors (Images, Masks, Depths, Intrinsics)
        if isinstance(values[0], torch.Tensor):
            try:
                # Try to stack them into a single batched tensor.
                # E.g., a list of 4 tensors of shape (3, 224, 224) becomes (4, 3, 224, 224)
                batched_data[key] = torch.stack(values)
            except RuntimeError:
                # CRITICAL: If you used apply_resize=False and images are different sizes,
                # torch.stack will fail. In that case, we fall back to a standard Python list.
                batched_data[key] = values

        # List of tensors (e.g. features1/features2 — one tensor per layer)
        elif isinstance(values[0], list) and isinstance(values[0][0], torch.Tensor):
            # values is [B x [N_layers x tensor(C,H,W)]]
            # transpose to [N_layers x [B x tensor(C,H,W)]] then stack each layer
            n_layers = len(values[0])
            batched_data[key] = [
                torch.stack([values[b][i] for b in range(len(values))], dim=0)
                for i in range(n_layers)
            ]

        # 2. Handle Strings (Text Prompts, File Paths) or None values
        elif isinstance(values[0], str) or values[0] is None:
            # PyTorch can't tensor-ify strings or Nones, so we keep them as a list
            batched_data[key] = values
            
        # 3. Handle Metadata Dictionaries
        elif isinstance(values[0], dict):
            # Keep the query_metadata as a list of dictionaries
            batched_data[key] = values
            
        # 4. Handle Standard Numbers (Ints, Floats)
        else:
            try:
                # Group standard numbers into a 1D tensor
                batched_data[key] = torch.tensor(values)
            except Exception:
                batched_data[key] = values
                
    return batched_data     

def get_dataset_file_paths(folder_path, split):

        image_pairs = []
        text_prompts = []
        label_paths_before = []
        label_paths_after = []

        split_folder = os.path.join(folder_path, split)
        images_folder = os.path.join(split_folder, "images")
        masks_folder = os.path.join(split_folder, "labels")
        meta_folder = os.path.join(split_folder, "meta")
        for image_name in os.listdir(images_folder):
            if 'inpainted' in image_name:
                continue  
            image_a_path = os.path.join(images_folder, image_name)
            image_b_path = os.path.join(images_folder, image_name.replace("before", "inpainted")) 

            label_path_before = os.path.join(masks_folder, image_name.replace(".png", ".txt"))
            label_path_after = os.path.join(masks_folder, image_name.replace("before.png", "after.txt"))

            meta_path = os.path.join(meta_folder, image_name.replace("before.png", "meta.json"))

            if os.path.exists(image_a_path) and os.path.exists(image_b_path) and os.path.exists(label_path_after) and os.path.exists(label_path_before) and os.path.exists(meta_path):
                image_pairs.append((image_a_path, image_b_path))
                label_paths_before.append(label_path_before)
                label_paths_after.append(label_path_after)

                with open(meta_path, 'r') as f:
                    meta_data = json.load(f)
                    text_prompts.append(meta_data.get("class_name", ""))
                    text_prompts.append(meta_data.get("class_name", ""))
            else:
                print(f"Warning: Missing files for {image_name}. Skipping this sample.")

        print(f"[DEBUG Paths] Successfully found {len(image_pairs)} valid image pairs with number of label_path_before: {len(label_paths_before)}, label_path_after: {len(label_paths_after)}.")
        return image_pairs, text_prompts, label_paths_before, label_paths_after

def parse_voc_bboxes(txt_path, w_scale=1.0, h_scale=1.0):
    boxes = []
    labels = []
    
    if not os.path.exists(txt_path):
        print(f"[DEBUG BBox] No text file found at {txt_path}. Returning empty.")
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
        
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                # Grab the last 4 elements as coordinates, ignore the rest
                x1, y1, x2, y2 = map(float, parts[-4:])
                
                # Apply scaling
                boxes.append([x1 * w_scale, y1 * h_scale, x2 * w_scale, y2 * h_scale])
                
                # Hardcode label to 1 (Binary Change)
                labels.append(1) 
                
    if len(boxes) == 0:
        print(f"[DEBUG BBox] No valid boxes found in {txt_path}.")
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    
    print(f"[DEBUG BBox] Parsed {len(boxes)} boxes from {os.path.basename(txt_path)}.")
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

def save_depth_results(depth1, depth2, output_dir, i, depth_model="dap"):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(depth1, cmap='magma_r')
    plt.colorbar(label='Depth')
    plt.title('Depth Map Image 1')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(depth2, cmap='magma_r')
    plt.colorbar(label='Depth')
    plt.title('Depth Map Image 2')
    plt.axis('off')

    plt.tight_layout()
    os.makedirs(os.path.join(output_dir, 'depth'), exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'depth', f'depth_maps_{i}_{depth_model}.png'), bbox_inches='tight')
    plt.close()

def save_overlay_mask(img, instance_img, output_dir, i):
    plt.figure(figsize=(10, 10))
    plt.imshow(img)  # image originale
    plt.imshow(instance_img, alpha=0.5, cmap='jet')  # masque superposé
    plt.axis('off')

    os.makedirs(os.path.join(output_dir, 'mask'), exist_ok=True)
    out_path = os.path.join(output_dir, 'mask', f"mask_overlay{i}.png")
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"[INFO] Mask overlay saved to {out_path}")

def preprocess_dataset(configs, correspondence_extractor, depth_predictor, feature_backbone, split="train", save_mask_depth_correspondences=False):
    print(f"\n{'='*50}\nStarting preprocessing for {split} split...\n{'='*50}")
    
    folder_path = configs.data_path
    output_dir = configs.output_dir
    save_results = save_mask_depth_correspondences
    apply_resize = configs.apply_resize
    depth_model = configs.depth_model
    matching_model = configs.matching_model
    save_dir = Path(output_dir) / "precomputed" / split
    save_dir.mkdir(parents=True, exist_ok=True)
    
    
    image_pairs, text_prompts, label_paths_before, label_paths_after = get_dataset_file_paths(folder_path, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for idx, (image_a_path, image_b_path) in enumerate(image_pairs):
        base_name = f"pair_{idx:05d}"
        save_path = save_dir / f"{base_name}_{depth_model}_{matching_model}.pt"
        
        if save_path.exists():
            print(f"Skipping {base_name}, already exists.")
            continue
            
        print(f"\n{'='*50}Processing {base_name}...")
        
        # the base item dictionary
        item = {
            "image1_path": image_a_path,
            "image2_path": image_b_path,
            "label_path_before": label_paths_before[idx],
            "label_path_after": label_paths_after[idx],
            "text_prompt": text_prompts[idx],
            "registration_strategy": "3d", 
            "mask1": None, "mask2": None,
            "depth1": None, "depth2": None,
        }

        

        # Heavy Computations (Depth, Segmentation, Focal Length)
        item['image1'] = read_image_as_pilrgb(image_a_path)
        item['image2'] = read_image_as_pilrgb(image_b_path)
        
        item['mask1'] = segment_image(item['image1'], output_dir, 2*idx)
        item['mask2'] = segment_image(item['image2'], output_dir, 2*idx+1)
        if save_results:
            save_overlay_mask(item['image1'], item['mask1'], output_dir, 2*idx)
            save_overlay_mask(item['image2'], item['mask2'], output_dir, 2*idx+1)
    
        item['image1'] = read_image_as_tensor(item['image1'])
        item['image2'] = read_image_as_tensor(item['image2'])
        
        # zero out the 25 percent of images bottom
        h1, w1 = item["image1"].shape[-2:]
        h2, w2 = item["image2"].shape[-2:]
        item["image1"][:, int(h1*0.77):, :] = 0
        item["image2"][:, int(h2*0.77):, :] = 0
        

        original_hw1 = item["image1"].shape[-2:]
        original_hw2 = item["image2"].shape[-2:]

        if item["registration_strategy"] == "3d":
            if depth_model == "unidepth":
                item["depth1"] = torch.from_numpy(unidepths(item["image1"], depth_predictor))
                item["depth2"] = torch.from_numpy(unidepths(item["image2"], depth_predictor))
            else:   
                item["depth1"] = torch.from_numpy(DAP_infer.infer_raw(depth_predictor, device, item["image1"].permute(1, 2, 0).numpy()))
                item["depth2"] = torch.from_numpy(DAP_infer.infer_raw(depth_predictor, device, item["image2"].permute(1, 2, 0).numpy()))

                
            if save_results:
                save_depth_results(item["depth1"].cpu().numpy(), item["depth2"].cpu().numpy(), output_dir, idx, depth_model=depth_model)
                print(f"Depth maps saved for {base_name}.")

        item['image1'] = item['image1'] / 255.0
        item['image2'] = item['image2'] / 255.0

        for key in ["intrinsics1", "intrinsics2", 
                "rotation1", "rotation2",
                "position1", "position2",
                "transfm2d_1_to_2", "transfm2d_2_to_1", "focale1", "focale2"]:
            if key not in item:
                item[key] = None
        
        # Correspondence Extraction
        dummy_batch = {k: [v] for k, v in item.items()}
        dummy_batch = correspondence_extractor(dummy_batch)
        for k, v in dummy_batch.items():
            item[k] = v[0]
        

        # save correspondences visualization
        if save_results:
            os.makedirs(os.path.join(output_dir, 'correspondences'), exist_ok=True)
            # num_to_plot = min(10, len(item["points1"]))
            num_to_plot = len(item["points1"])
            
            best_pts1 = item["points1"][:num_to_plot].cpu()
            best_pts2 = item["points2"][:num_to_plot].cpu()
            
            plot_correspondences( item["image1"].cpu(), item["image2"].cpu(), best_pts1, best_pts2, 
                save_path=os.path.join(output_dir, "correspondences", f"correspondences_{idx}_{configs.matching_model}.png")
            ) 
            print(f"  Correspondences visualization saved → {os.path.join(output_dir, 'correspondences', f'correspondences_{idx}_{configs.matching_model}.png')}\n")


        w_scale, h_scale = 1.0, 1.0
        # Optional Resizing
        if apply_resize:
            target_shape = (224, 224)
            h_scale = target_shape[0] / original_hw1[0]
            w_scale = target_shape[1] / original_hw1[1]

            nearest_resize = K.augmentation.Resize(target_shape, resample=0, align_corners=None, keepdim=True)
            bicubic_resize = K.augmentation.Resize(target_shape, resample=2, keepdim=True)

            item["image1"] = bicubic_resize(normalise_image(item["image1"]))
            item["image2"] = bicubic_resize(normalise_image(item["image2"]))

            if item["depth1"] is not None: item["depth1"] = nearest_resize(item["depth1"])
            if item["depth2"] is not None: item["depth2"] = nearest_resize(item["depth2"])

            for m_key in ["mask1", "mask2"]:
                if item[m_key] is not None:
                    mask = item[m_key] if torch.is_tensor(item[m_key]) else torch.from_numpy(item[m_key]).float()
                    if len(mask.shape) == 2: mask = mask.unsqueeze(0)
                    item[m_key] = nearest_resize(mask).squeeze(0)
        else:
            print(f"[DEBUG Preprocess] No resize applied. Keeping original dimensions.")
            # If not resizing, we might still want to normalise the images
            item["image1"] = normalise_image(item["image1"])
            item["image2"] = normalise_image(item["image2"])
            for m_key in ["mask1", "mask2"]:
                if item[m_key] is not None and not torch.is_tensor(item[m_key]):
                    item[m_key] = torch.from_numpy(item[m_key]).float()

        # Parse the BEFORE bounding boxes
        boxes1, labels1 = parse_voc_bboxes(item["label_path_before"], w_scale, h_scale)
        item["target_bbox_1"] = boxes1
        item["target_bbox_labels1"] = labels1
        
        # Parse the AFTER bounding boxes
        boxes2, labels2 = parse_voc_bboxes(item["label_path_after"], w_scale, h_scale)
        item["target_bbox_2"] = boxes2
        item["target_bbox_labels2"] = labels2

        # Generate query metadata
        target_shape = (224, 224) if apply_resize else original_hw1
        item["query_metadata"] = {
            "img_shape": target_shape,
            "ori_shape": original_hw1,
            "pad_shape": target_shape,
            "scale_factor": (target_shape[0] / original_hw1[0], target_shape[1] / original_hw1[1]),
            "border": np.array([0, 0, 0, 0]),
            "batch_input_shape": target_shape
        }
        
        # Estimate Rt using correspondences + depth
        time_start = time.time()
        batch = {}
        for k, v in item.items():
            if torch.is_tensor(v):
                batch[k] = v.unsqueeze(0).to(device) # Add batch dimension [1, C, H, W]
            elif isinstance(v, (int, float)):
                batch[k] = torch.tensor([v], dtype=torch.float32).to(device)
            else:
                batch[k] = [v] # Keep strings, None types, and lists inside a list

        K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1 = estimate_Rt_using_points_panorama(
                batch["points1"],
                batch["points2"],
                batch["depth1"],
                batch["depth2"],
            )
        item["K_inv_1"] = K_inv_1
        item["K_inv_2"] = K_inv_2
        item["Rt_1_to_2"] = Rt_1_to_2
        item["Rt_2_to_1"] = Rt_2_to_1
        end_time = time.time()
        print(f"[INFO] Estimating transformation matrix (Rt), time to compute:  {end_time - time_start:.2f} seconds.")

        # extract features using the backbone
        with torch.no_grad():
            feats1 = feature_backbone(item["image1"].unsqueeze(0).to(device))
            feats2 = feature_backbone(item["image2"].unsqueeze(0).to(device))

        item["features1"] = [f.cpu().squeeze(0) for f in feats1]
        item["features2"] = [f.cpu().squeeze(0) for f in feats2]

        torch.save(item, save_path)
    print("[INFO] Preprocessing complete!")