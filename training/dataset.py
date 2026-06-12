from torch.utils.data import Dataset
import torch
import os
import json
import kornia as K
import numpy as np
import torch
from utils import (
    read_image_as_tensor,
    normalise_image,
    undo_imagenet_normalization,
    read_image_as_pilrgb
)
import time
from torchvision.utils import save_image
import glob


images_name_list = ['02_prev_1.png', '03_center.png', '04_next_1.png']
 
CHANGE_PAIRS = [
    ('02_prev_1.png', '03_center_changed.png'),
    ('03_center.png', '03_center_changed.png'),
    ('03_center_changed.png', '04_next_1.png'),
]
 

class ChangeDetectionDataset(Dataset):
    
    def __init__(self, data_path, pipeline_poses_dir, split_cities, input_size=None):
        """
        pipeline3_dir: Root of the images/labels (e.g., .../dataset_root)
        pipeline2_dir: Root of the poses (e.g., .../pipeline_data)
        """

        self.data_path = data_path
        self.pipeline_poses_dir = pipeline_poses_dir
        self.split_cities = split_cities
        self._pose_cache = {}
        self.samples = self._get_dataset_file_paths()
        self.input_size = input_size 
        print(f"[INFO] Initialized dataset with {len(self.samples)} samples for cities: {split_cities}")

    def __len__(self):
        return len(self.samples)
    
    def _frame_path(self, sample_dir, name):
        p = os.path.join(sample_dir, name)
        return p if os.path.exists(p) else None
 
    def _bbox_path(self, sample_dir, img_name):
        clean_name = img_name.split('.')[0].replace('_changed', '')
        p = os.path.join(sample_dir, f"{clean_name}_bbox.txt")
        return p if os.path.exists(p) else None

    def _pose_path(self, city_name, seq_id):
        p = os.path.join(self.pipeline_poses_dir, city_name, seq_id, 'poses', 'relative_poses.npz')
        return p if os.path.exists(p) else None
    
    def _depth_path(self, city_name, seq_id, img_name):
        clean_name = img_name.split('.')[0].replace('_changed', '')
        p = os.path.join(self.pipeline_poses_dir, city_name, seq_id, 'depth', f"{clean_name}.npz")
        return p if os.path.exists(p) else None

    def _get_dataset_file_paths(self):
        samples = []
        
        if not os.path.exists(self.data_path):
            print(f"[WARNING] Data path not found: {self.data_path}")
            return samples

        for city in self.split_cities:
            city_dir = os.path.join(self.data_path, city)
            
            if not os.path.exists(city_dir):
                print(f"[DEBUG] City folder not found in data path, skipping: {city}")
                continue

            meta_glob = os.path.join(city_dir, "*", "*", "metadata.json")
            for meta_file in sorted(glob.glob(meta_glob)):
                sample_dir = os.path.dirname(meta_file)
                
                try:
                    with open(meta_file, "r") as f:
                        meta = json.load(f)
                except Exception as e:
                    print(f"[WARNING] Could not read {meta_file}: {e}")
                    continue

                seq_id = meta.get("sequence_id")
                class_name = meta.get("class_name", "")

                raw_fwo = meta.get("frames_with_object", []) or []
                
                images_name_fwo = [img for img in images_name_list if img in raw_fwo]
                images_name_fwo.append('03_center_changed.png')

                pose_path = self._pose_path(city, seq_id)
                if pose_path is None:
                    print(f"[WARNING] Pose file not found for {city}/{seq_id}. Skipping sample.")
                    continue

                for img_a, img_b in CHANGE_PAIRS:
                    if img_a not in images_name_fwo or img_b not in images_name_fwo:
                        continue
                        
                    # 3. Streamlined dictionary appending
                    samples.append({
                        "image1_path": self._frame_path(sample_dir, img_a),
                        "image2_path": self._frame_path(sample_dir, img_b),
                        "label_path_1": self._bbox_path(sample_dir, img_a),
                        "label_path_2": self._bbox_path(sample_dir, img_b),
                        "meta_path": meta_file,
                        "city": city,
                        "seq_id": seq_id,
                        "class_name": class_name,
                        'pose_path': pose_path,
                        'depth_path_1': self._depth_path(city, seq_id, img_a),
                        'depth_path_2': self._depth_path(city, seq_id, img_b)
                    })

        print(f"[DEBUG] Built {len(samples)} samples "
            f"({len(samples)//3 if samples else 0} centers x 3 pairs) for cities: {self.split_cities}.")
        return samples

    def _load_pose_file(self, pose_path):
        if pose_path not in self._pose_cache:
            with np.load(pose_path) as data:
                self._pose_cache[pose_path] = {
                    'pair_names': data['pair_names'].copy(),
                    'relative_poses': data['relative_poses'].copy(),
                }
        return self._pose_cache[pose_path]

    def _get_rt_from_pose_file(self, pose_path, img_a_name, img_b_name):
        try:
            clean_a = img_a_name.split('.')[0].replace('_changed', '')
            clean_b = img_b_name.split('.')[0].replace('_changed', '')

            if clean_a == clean_b:
                return torch.eye(4, dtype=torch.float32), torch.eye(4, dtype=torch.float32)

            pair_key_1 = f"{clean_a}__{clean_b}"
            pair_key_2 = f"{clean_b}__{clean_a}"
            # use the cached pose data to find the relative pose for this pair
            pose_data = self._load_pose_file(pose_path)
            pair_names = pose_data['pair_names']
            relative_poses = pose_data['relative_poses']

            idx_1_to_2 = np.where(pair_names == pair_key_1)[0]
            idx_2_to_1 = np.where(pair_names == pair_key_2)[0]
            Rt_1_to_2 = torch.tensor(relative_poses[idx_1_to_2[0]], dtype=torch.float32) if idx_1_to_2.size > 0 else None
            Rt_2_to_1 = torch.tensor(relative_poses[idx_2_to_1[0]], dtype=torch.float32) if idx_2_to_1.size > 0 else None
            if Rt_1_to_2 is not None and Rt_2_to_1 is not None:
                return Rt_1_to_2, Rt_2_to_1
            else:
                return None, None
        except Exception as e:
            print(f"[ERROR] Could not load pose from {pose_path}: {e}")
            return None
        
    def _get_depth_from_depth_file(self, depth_path):
        """
        Dynamically loads the depth map from Pipeline 2's output.
        """
        try:
            with np.load(depth_path) as data:
                depth_np = data['depth'] # Shape: [H, W]
                # Convert to tensor and add a channel dimension -> [1, H, W]
                depth_tensor = torch.tensor(depth_np, dtype=torch.float32).unsqueeze(0)
                return depth_tensor
        except Exception as e:
            print(f"[ERROR] Could not load depth from {depth_path}: {e}")
            return None

    def __getitem__(self, idx):
        item = self.samples[idx]
        image1_pil = read_image_as_pilrgb(item['image1_path'])
        image2_pil = read_image_as_pilrgb(item['image2_path'])

        img1_tensor = read_image_as_tensor(image1_pil)
        img2_tensor = read_image_as_tensor(image2_pil)      

        # zero out the 25 percent of images bottom
        h1, w1 = img1_tensor.shape[-2:]
        h2, w2 = img2_tensor.shape[-2:]
        img1_tensor[:, int(h1*0.77):, :] = 0
        img2_tensor[:, int(h2*0.77):, :] = 0

        img1_tensor = img1_tensor / 255.0
        img2_tensor = img2_tensor / 255.0

        item['image1'] = normalise_image(img1_tensor)
        item['image2'] = normalise_image(img2_tensor)

        item["depth1"] = self._get_depth_from_depth_file(item['depth_path_1'])
        item["depth2"] = self._get_depth_from_depth_file(item['depth_path_2'])

        if self.input_size is not None:
            target_h, target_w = self.input_size
            orig_h, orig_w = item['image1'].shape[-2:]
            h_scale = target_h / orig_h
            w_scale = target_w / orig_w
            
            bicubic = K.augmentation.Resize((target_h, target_w), resample=2, keepdim=True)
            nearest  = K.augmentation.Resize((target_h, target_w), resample=0, align_corners=None, keepdim=True)
            item['image1'] = bicubic(item['image1'])
            item['image2'] = bicubic(item['image2'])
            if item['depth1'] is not None:
                item['depth1'] = nearest(item['depth1'])
            if item['depth2'] is not None:
                item['depth2'] = nearest(item['depth2'])
        else:
            h_scale, w_scale = 1.0, 1.0

        # labels
        boxes1, labels1 = parse_voc_bboxes(item["label_path_1"], w_scale, h_scale)
        item["target_bbox_1"] = boxes1
        item["target_bbox_labels1"] = labels1
        
        boxes2, labels2 = parse_voc_bboxes(item["label_path_2"], w_scale, h_scale)
        item["target_bbox_2"] = boxes2
        item["target_bbox_labels2"] = labels2
    
        # relative pose
        item["K_inv_1"] = torch.eye(3, dtype=torch.float32)
        item["K_inv_2"] = torch.eye(3, dtype=torch.float32)
        image1_name = os.path.basename(item["image1_path"])
        image2_name = os.path.basename(item["image2_path"])

        Rt_1_to_2, Rt_2_to_1 = self._get_rt_from_pose_file(item['pose_path'], image1_name, image2_name)
        
        item["Rt_1_to_2"] = Rt_1_to_2 if Rt_1_to_2 is not None else torch.eye(4, dtype=torch.float32)
        item["Rt_2_to_1"] = Rt_2_to_1 if Rt_2_to_1 is not None else torch.eye(4, dtype=torch.float32)

    

        images_shape = item["image1"].shape[-2:]
        target_shape = self.input_size if self.input_size is not None else images_shape
        # print(f"[DEBUG] Final image shape for sample {idx}: {target_shape}, original: {item['image1'].shape} (scale: {h_scale:.2f}x{w_scale:.2f})")
        item["query_metadata"] = {
            "img_shape": target_shape,
            "ori_shape": images_shape,
            "pad_shape": target_shape,
            "scale_factor": (target_shape[0] / images_shape[0], target_shape[1] / images_shape[1]),
            "border": np.array([0, 0, 0, 0]),
            "batch_input_shape": target_shape
        }

        return item

def change_detection_collate_fn(batch):
    """
    Safely combines a list of single-item dictionaries into a single batched dictionary.
    """
    batched_data = {}
    keys = batch[0].keys()
    
    for key in keys:
        values = [item[key] for item in batch]
        
        # 1. Handle Tensors (Images, RT Matrices, Bboxes)
        if isinstance(values[0], torch.Tensor):
            try:
                batched_data[key] = torch.stack(values)
            except RuntimeError:
                # Fallback to list if sizes mismatch (e.g., varying number of bboxes)
                batched_data[key] = values

        # 2. Handle List of Tensors (e.g., variable sized feature maps if added later)
        elif isinstance(values[0], list) and len(values[0]) > 0 and isinstance(values[0][0], torch.Tensor):
            try:
                n_layers = len(values[0])
                batched_data[key] = [
                    torch.stack([values[b][i] for b in range(len(values))], dim=0)
                    for i in range(n_layers)
                ]
            except RuntimeError:
                batched_data[key] = values

        # 3. Handle Strings (Paths), Empty Lists, or None types
        elif isinstance(values[0], (str, list)) or values[0] is None:
            batched_data[key] = values
            
        # 4. Handle Metadata Dictionaries
        elif isinstance(values[0], dict):
            batched_data[key] = values
            
        # 5. Handle Standard Numbers (Ints, Floats)
        else:
            try:
                batched_data[key] = torch.tensor(values)
            except Exception:
                batched_data[key] = values
                
    return batched_data  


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
    
    # print(f"[DEBUG BBox] Parsed {len(boxes)} boxes from {os.path.basename(txt_path)}.")
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)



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