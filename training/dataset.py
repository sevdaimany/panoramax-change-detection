from torch.utils.data import Dataset
import torch
import os
import json
import kornia as K
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from utils import (
    read_image_as_tensor,
    normalise_image,
    read_image_as_pilrgb
)
import time
from torchvision.utils import save_image
import glob
from geopipeline_api import LazyLiteEstimators, ensure_sequence_cache


images_name_list = ['02_prev_1.png', '03_center.png', '04_next_1.png']
 
CHANGE_PAIRS = [
    ('02_prev_1.png', '03_center_changed.png'),
    ('03_center.png', '03_center_changed.png'),
    ('03_center_changed.png', '04_next_1.png'),
]
 

class ChangeDetectionDataset(Dataset):
    
    def __init__(self, data_path, pipeline_poses_dir=None, split_cities=None, input_size=None,
                 geometry_config=None, geometry_device=None,
                 dataset_mode="pipeline", manual_cache_dir=None):
        """
        dataset_mode: "pipeline" (default) reads the usual city/seq_id samples via
            _get_dataset_file_paths, requiring pose/depth to already be cached under
            pipeline_poses_dir. "manual_annotated" instead reads flat
            data_path/images/*.jpg + data_path/labels/<class_name>/SegmentationClass/*.png
            pairs via _get_dataset_file_paths_manual_annotated, for testing on manually
            annotated data that never went through the offline pipeline -- it always runs
            the on-the-fly geometry pipeline, since this data has no precomputed cache by
            definition. pipeline_poses_dir/split_cities are unused in this mode.
        manual_cache_dir: required when dataset_mode="manual_annotated". Root directory
            where the on-the-fly pose/depth cache is written, keyed by location_id (this
            data has no city/seq_id).
        """

        self.data_path = data_path
        self.pipeline_poses_dir = pipeline_poses_dir
        self.split_cities = split_cities
        self._pose_cache = {}

        if dataset_mode not in ("pipeline", "manual_annotated"):
            raise ValueError(f"Unknown dataset_mode: {dataset_mode!r}")
        if dataset_mode == "pipeline" and (pipeline_poses_dir is None or split_cities is None):
            raise ValueError("pipeline_poses_dir and split_cities are required for dataset_mode='pipeline'")
        if dataset_mode == "manual_annotated" and manual_cache_dir is None:
            raise ValueError("manual_cache_dir is required for dataset_mode='manual_annotated'")
        self.dataset_mode = dataset_mode
        self.manual_cache_dir = manual_cache_dir

        self._geometry_cfg = None
        self._geometry_device = geometry_device
        self._pipeline_estimators = None
        self._geometry_attempted = set()
        if self.dataset_mode == "manual_annotated":
            self._geometry_cfg = geometry_config
            if self._geometry_device is None:
                local_rank = os.environ.get("LOCAL_RANK", 0)
                self._geometry_device = torch.device(
                    f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
                )

        if self.dataset_mode == "manual_annotated":
            self.samples = self._get_dataset_file_paths_manual_annotated()
        else:
            self.samples = self._get_dataset_file_paths()
        self.input_size = input_size
        print(f"[INFO] Initialized dataset (mode={self.dataset_mode}) with {len(self.samples)} samples.")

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

    def _manual_pose_path(self, location_id):
        p = os.path.join(self.manual_cache_dir, location_id, 'poses', 'relative_poses.npz')
        return p if os.path.exists(p) else None

    def _manual_depth_path(self, location_id, img_path):
        clean_name = os.path.splitext(os.path.basename(img_path))[0]
        p = os.path.join(self.manual_cache_dir, location_id, 'depth', f"{clean_name}.npz")
        return p if os.path.exists(p) else None

    def _ensure_manual_geometry_cache(self, location_id, before_path, after_path):
        """Computes+caches relative poses & depth for a manually-annotated location's
        before/after pair straight from geopipeline_api -- this data has no offline
        pipeline output by definition. No-op if already attempted this run."""
        if location_id in self._geometry_attempted:
            return
        self._geometry_attempted.add(location_id)

        if self._pipeline_estimators is None:
            self._pipeline_estimators = LazyLiteEstimators(self._geometry_cfg, self._geometry_device)

        print(f"[INFO] Generating geometry cache for manual location {location_id}...")
        image_names = [
            os.path.splitext(os.path.basename(before_path))[0],
            os.path.splitext(os.path.basename(after_path))[0],
        ]
        out_dir = os.path.join(self.manual_cache_dir, location_id)
        ok = ensure_sequence_cache(
            image_paths=[before_path, after_path],
            image_names=image_names,
            seq_id=location_id,
            out_dir=out_dir,
            cfg=self._geometry_cfg,
            estimators=self._pipeline_estimators,
            include_occlusion = True,
            save_occlusion_visualizations=True
        )
        if not ok:
            print(f"[WARNING] Failed to generate geometry cache for manual location {location_id}.")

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

    def _get_dataset_file_paths_manual_annotated(self):
        """
        Reads a manually-annotated test set with a flat layout:
            data_path/images/<location_id>_center_before.jpg
            data_path/images/<location_id>_center_after.jpg
            data_path/labels/<class_name>/SegmentationClass/<image_basename>.png
        Unlike _get_dataset_file_paths, this data was never run through the offline
        geometry pipeline, so poses/depth are always generated on the fly (cached
        under manual_cache_dir/<location_id>/) rather than looked up as a precondition.
        A sample is one-directional (ground truth covers only image1, has_gt_2=False)
        when only one of the before/after images has a matching label; if both images
        are annotated, one bidirectional sample is built instead (has_gt_2=True) so
        neither side's ground truth is dropped. See PLModel._combine_preds_and_targets
        for how has_gt_2=False is handled at test time.
        """
        samples = []

        if not os.path.exists(self.data_path):
            print(f"[WARNING] Data path not found: {self.data_path}")
            return samples

        classes = os.listdir(os.path.join(self.data_path, "labels"))
        all_images = sorted(glob.glob(os.path.join(self.data_path, "images", "*.jpg")))

        # Images are named "<location_id>_center_before.jpg" / "<location_id>_center_after.jpg".
        # Group by location_id so before/after images from the same location are paired
        locations = {}
        for img_path in all_images:
            name = os.path.splitext(os.path.basename(img_path))[0]
            for stage, suffix in (("before", "_center_before"), ("after", "_center_after")):
                if name.endswith(suffix):
                    location_id = name[: -len(suffix)]
                    locations.setdefault(location_id, {})[stage] = img_path
                    break
            else:
                print(f"[WARNING] Unrecognized image name pattern, skipping: {img_path}")

        for location_id, stages in locations.items():
            if "before" not in stages or "after" not in stages:
                print(f"[WARNING] Incomplete before/after pair for {location_id}, skipping")
                continue
            before_path = stages["before"]
            after_path = stages["after"]

            self._ensure_manual_geometry_cache(location_id, before_path, after_path)
            pose_path = self._manual_pose_path(location_id)
            if pose_path is None:
                print(f"[WARNING] Geometry cache not available for {location_id}. Skipping location.")
                continue
            depth_path_before = self._manual_depth_path(location_id, before_path)
            depth_path_after = self._manual_depth_path(location_id, after_path)

            def _matched_labels(query_path):
                query_name = os.path.splitext(os.path.basename(query_path))[0]
                matched_classes, label_paths = [], []
                for class_name in classes:
                    # labels are same name as images, in data_path/labels/{class_name}/SegmentationClass/*.png
                    label_path = os.path.join(self.data_path, "labels", class_name, "SegmentationClass", query_name + ".png")
                    if os.path.exists(label_path):
                        matched_classes.append(class_name)
                        label_paths.append(label_path)
                return matched_classes, label_paths

            before_classes, before_labels = _matched_labels(before_path)
            after_classes, after_labels = _matched_labels(after_path)

            if not before_labels and not after_labels:
                continue

            if before_labels and after_labels:
                # Both images are annotated for this location -- build one bidirectional
                # sample instead of dropping either side's ground truth.
                all_classes = list(dict.fromkeys(before_classes + after_classes))
                samples.append({
                    "image1_path": before_path,
                    "image2_path": after_path,
                    "label_path_1": before_labels,  # list -- mask_to_bboxes unions them
                    "label_path_2": after_labels,
                    "meta_path": None,
                    "location_id": location_id,
                    "class_name": "+".join(all_classes),
                    "text_prompt": "+".join(all_classes),
                    "pose_path": pose_path,
                    "depth_path_1": depth_path_before,
                    "depth_path_2": depth_path_after,
                    "has_gt_2": True,
                })
                print(f"[DEBUG] Bidirectional labels for {location_id}: before={before_classes}, after={after_classes}")
            else:
                # Only one side is annotated -- whichever image actually has the label
                # becomes image1, so the sample stays one-directional (has_gt_2=False).
                if before_labels:
                    query_path, other_path = before_path, after_path
                    depth_query, depth_other = depth_path_before, depth_path_after
                    matched_classes, label_paths = before_classes, before_labels
                else:
                    query_path, other_path = after_path, before_path
                    depth_query, depth_other = depth_path_after, depth_path_before
                    matched_classes, label_paths = after_classes, after_labels

                samples.append({
                    "image1_path": query_path,
                    "image2_path": other_path,
                    "label_path_1": label_paths,  # list -- mask_to_bboxes unions them
                    "meta_path": None,
                    "location_id": location_id,
                    "class_name": "+".join(matched_classes),
                    "text_prompt": "+".join(matched_classes),
                    "pose_path": pose_path,
                    "depth_path_1": depth_query,
                    "depth_path_2": depth_other,
                    "has_gt_2": False,
                })
                print(f"[DEBUG] One-directional label(s) {matched_classes} for {os.path.basename(query_path)}, pair: {query_path}, {other_path}")

        if self._pipeline_estimators is not None:
            self._pipeline_estimators.release()

        print(f"[DEBUG] Built {len(samples)} manual-annotated samples from {self.data_path}.")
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

        orig_h, orig_w = item['image1'].shape[-2:]
        if self.input_size is not None:
            target_h, target_w = self.input_size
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
            target_h, target_w = orig_h, orig_w
            h_scale, w_scale = 1.0, 1.0

        # labels
        label_path_2 = item.get("label_path_2")
        item["label_path_2"] = label_path_2  # ensure key exists on every sample dict, for change_detection_collate_fn
        if self.dataset_mode == "manual_annotated":
            # Masks scale off their OWN pixel dimensions, not w_scale/h_scale (which is
            # derived from the source jpg's size) -- CVAT segmentation exports are not
            # guaranteed to be the same resolution as the raw uploaded image, and using
            # the jpg's scale factor against a differently-sized mask silently produces
            # boxes in the wrong place.
            boxes1, labels1 = mask_to_bboxes(item["label_path_1"], target_h, target_w)
            if label_path_2 is not None:
                boxes2, labels2 = mask_to_bboxes(label_path_2, target_h, target_w)
            else:
                # No ground truth for image2 (one-directional manual-annotated sample);
                # PLModel.test_step skips scoring image2 for these via has_gt_2.
                boxes2, labels2 = torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
        else:
            boxes1, labels1 = parse_voc_bboxes(item["label_path_1"], w_scale, h_scale)
            boxes2, labels2 = parse_voc_bboxes(label_path_2, w_scale, h_scale)
        item["target_bbox_1"] = boxes1
        item["target_bbox_labels1"] = labels1
        item["target_bbox_2"] = boxes2
        item["target_bbox_labels2"] = labels2
        item["has_gt_2"] = item.get("has_gt_2", True)
    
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


def mask_to_bboxes(mask_paths, target_h=None, target_w=None, min_area=4):
    """
    Converts one or more segmentation masks (any nonzero pixel = foreground) into one
    bbox per connected component of their union. Mirrors parse_voc_bboxes' return
    format so both can feed the same target_bbox_* fields.

    target_h/target_w: the pixel size boxes should be returned in (e.g. the model's
    input size). Scale is computed from the mask file's OWN dimensions, not assumed
    to match the source image -- CVAT segmentation exports aren't guaranteed to be
    the same resolution as the raw uploaded image. If omitted, boxes are returned in
    the mask's native pixel coordinates.
    """
    if isinstance(mask_paths, str):
        mask_paths = [mask_paths]
    mask_paths = [p for p in mask_paths if os.path.exists(p)]
    if not mask_paths:
        print(f"[DEBUG Mask] No mask file(s) found. Returning empty.")
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

    binary_mask = None
    mask_h = mask_w = None
    for mask_path in mask_paths:
        mask = np.array(Image.open(mask_path))
        if mask.ndim == 3:
            mask = mask.any(axis=-1)
        if mask_h is None:
            mask_h, mask_w = mask.shape[:2]
        elif mask.shape[:2] != (mask_h, mask_w):
            print(f"[WARNING] Mask {mask_path} has shape {mask.shape[:2]}, expected {(mask_h, mask_w)} to match the other mask(s) for this sample. Skipping it.")
            continue
        binary_mask = (mask > 0) if binary_mask is None else (binary_mask | (mask > 0))

    h_scale = (target_h / mask_h) if target_h is not None else 1.0
    w_scale = (target_w / mask_w) if target_w is not None else 1.0
    if target_h is not None and (abs(h_scale - 1.0) > 1e-6 or abs(w_scale - 1.0) > 1e-6):
        print(f"[DEBUG Mask] {mask_paths[0]}: native size {(mask_h, mask_w)} != target {(target_h, target_w)} -- scaling by ({h_scale:.4f}, {w_scale:.4f}).")

    labeled, num_components = ndimage.label(binary_mask)
    boxes = []
    for component_id in range(1, num_components + 1):
        ys, xs = np.where(labeled == component_id)
        if ys.size < min_area:
            continue
        x1, x2 = float(xs.min()), float(xs.max() + 1)
        y1, y2 = float(ys.min()), float(ys.max() + 1)
        boxes.append([x1 * w_scale, y1 * h_scale, x2 * w_scale, y2 * h_scale])

    if len(boxes) == 0:
        print(f"[DEBUG Mask] No valid regions found in {mask_paths}.")
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

    # Hardcode label to 1 (Binary Change), matching parse_voc_bboxes
    labels = [1] * len(boxes)
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)



