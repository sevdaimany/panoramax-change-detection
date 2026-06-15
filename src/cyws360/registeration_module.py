import kornia as K
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from pytorch3d.renderer import AlphaCompositor, PerspectiveCameras, PointsRasterizationSettings, PointsRasterizer, PointsRenderer
from pytorch3d.structures import Pointclouds

import cyws360.geometry as geometry
import torchvision.utils as vutils
import numpy as np
import os
from torchvision.transforms.functional import to_pil_image
from PIL import Image, ImageDraw, ImageFont


class FeatureRegisterationModule(nn.Module):
    def __init__(self, args,intraclasse):
        super().__init__()
        self.args = args
        self.panorama_mode = getattr(args, "panorama_mode", False)
        self.feature_warper = DifferentiableFeatureWarper(panorama_mode=self.panorama_mode)
        self.intraclasse=intraclasse
        self.run_debug_saving_warped_images = self.args.run_debug_saving_warped_images

    def warp_and_save_images(self, batch, K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1, save_name=None):

        save_dir = os.path.join(self.args.output_dir, "debug_warped_images")
        os.makedirs(save_dir, exist_ok=True)
        
        image1 = batch["image1"]  # [B, 3, H, W]
        image2 = batch["image2"]
        depth1 = batch["depth1"]  # [B, H, W]
        depth2 = batch["depth2"]  # [B, H, W]
        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=image1.device).view(3,1,1)
        IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=image1.device).view(3,1,1)

        def denorm(img):
            return (img * IMAGENET_STD + IMAGENET_MEAN).clamp(0,1)

        if image1.shape[-2:] != depth1.shape[-2:]:
            resize = K.augmentation.Resize(image1.shape[-2:], keepdim=True)
            depth1 = resize(depth1)
            depth2 = resize(depth2)

        image1_warped = self.feature_warper.warp(image1, depth1, K_inv_1, K_inv_2, Rt_1_to_2)
        image2_warped = self.feature_warper.warp(image2, depth2, K_inv_2, K_inv_1, Rt_2_to_1)

        
        for i in range(image1.shape[0]):
            
            if "image1_path" in batch and "seq_id" in batch:
                seq_id = str(batch['seq_id'][i])
                img_name = str(batch["image1_path"][i]).split("/")[-1].split(".")[0]
                idx = f"{seq_id}_{img_name}"
            else:
                idx = str(i) 
                
            side_by_side_1 = vutils.make_grid([denorm(image2[i]), denorm(image1[i]), denorm(image1_warped[i])], nrow=3, padding=5, pad_value=0.8)  
            side_by_side_2 = vutils.make_grid([denorm(image1[i]), denorm(image2[i]), denorm(image2_warped[i])], nrow=3, padding=5, pad_value=0.8)

            vutils.save_image(side_by_side_1, os.path.join(save_dir, f"{idx}_side_by_side_1.png"))
            vutils.save_image(side_by_side_2, os.path.join(save_dir, f"{idx}_side_by_side_2.png"))
            
        
    def register_3d_features(self, batch, features1, features2):

        if self.panorama_mode:            
        
            if batch["K_inv_1"] is not None and batch["K_inv_2"] is not None and batch["Rt_1_to_2"] is not None and batch["Rt_2_to_1"] is not None:
                # print("[INFO] register_3d_features: Using precomputed transformation matrices from batch data.")
                
                K_inv_1 = batch["K_inv_1"].view(-1, 3, 3) if batch["K_inv_1"].dim() == 4 else batch["K_inv_1"] #[b, 1, 3, 3] -> [b, 3, 3]
                K_inv_2 = batch["K_inv_2"].view(-1, 3, 3) if batch["K_inv_2"].dim() == 4 else batch["K_inv_2"]     
                Rt_1_to_2 = batch["Rt_1_to_2"].view(-1, 4, 4) if batch["Rt_1_to_2"].dim() == 4 else batch["Rt_1_to_2"]
                Rt_2_to_1 = batch["Rt_2_to_1"].view(-1, 4, 4) if batch["Rt_2_to_1"].dim() == 4 else batch["Rt_2_to_1"]
            
            else:
                K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1 = estimate_Rt_using_points_panorama(
                    batch["points1"],
                    batch["points2"],
                    batch["depth1"],
                    batch["depth2"],
                )

            if self.run_debug_saving_warped_images:
                
                self.warp_and_save_images(batch, K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1)
                self.run_debug_saving_warped_images = False
        
        else:
            i=0
            using_camera_parameters = [x is not None for x in batch["intrinsics1"]]
            K_inv_1 = torch.zeros(len(batch["intrinsics1"]), 3, 3).type_as(features1)
            K_inv_2 = torch.zeros(len(batch["intrinsics2"]), 3, 3).type_as(features2)
            Rt_1_to_2 = torch.zeros(len(batch["intrinsics1"]), 4, 4).type_as(features1)
            Rt_2_to_1 = torch.zeros(len(batch["intrinsics2"]), 4, 4).type_as(features2)
            if sum(using_camera_parameters) > 0:
                _K_inv_1, _K_inv_2, _Rt_1_to_2, _Rt_2_to_1 = estimate_Rt_using_camera_parameters(
                    torch.stack([batch["intrinsics1"][i] for i, x in enumerate(using_camera_parameters) if x]),
                    torch.stack([batch["intrinsics2"][i] for i, x in enumerate(using_camera_parameters) if x]),
                    torch.stack([batch["rotation1"][i] for i, x in enumerate(using_camera_parameters) if x]),
                    torch.stack([batch["rotation2"][i] for i, x in enumerate(using_camera_parameters) if x]),
                    torch.stack([batch["position1"][i] for i, x in enumerate(using_camera_parameters) if x]),
                    torch.stack([batch["position2"][i] for i, x in enumerate(using_camera_parameters) if x]),
                )
                K_inv_1[using_camera_parameters] = _K_inv_1
                K_inv_2[using_camera_parameters] = _K_inv_2
                Rt_1_to_2[using_camera_parameters] = _Rt_1_to_2
                Rt_2_to_1[using_camera_parameters] = _Rt_2_to_1
                os.makedirs('demo_data/examples_tranformations',exist_ok=True)
                i+=1
                np.save(os.path.join('demo_data/tranformations',f'transformation1-2_{i}_cameraparams.npy'),Rt_1_to_2)
                np.save(os.path.join('demo_data/tranformations',f'transformation2-1_{i}_cameraparams.npy'),Rt_2_to_1)

            using_points = [x is None for x in batch["intrinsics1"]]
            if sum(using_points) > 0:
                _K_inv_1, _K_inv_2, _Rt_1_to_2, _Rt_2_to_1 = estimate_Rt_using_points(
                    [batch["points1"][i] for i, x in enumerate(using_points) if x],
                    [batch["points2"][i] for i, x in enumerate(using_points) if x],
                    batch["depth1"][using_points],
                    batch["depth2"][using_points],
                    [batch['focale1'][i] for i, x in enumerate(using_points) if x],
                    [batch['focale2'][i] for i, x in enumerate(using_points) if x],
                )

                K_inv_1[using_points] = _K_inv_1
                K_inv_2[using_points] = _K_inv_2
                Rt_1_to_2[using_points] = _Rt_1_to_2
                Rt_2_to_1[using_points] = _Rt_2_to_1
                os.makedirs('demo_data/tranformations',exist_ok=True)
                i+=1
                np.save(os.path.join('demo_data/tranformations',f'transformation1to2_{i}_usingpoints.npy'),Rt_1_to_2)
                np.save(os.path.join('demo_data/tranformations',f'transformation2to1_{i}_usingpoints.npy'),Rt_2_to_1)
            
        
        #sauvegarder les matrices de transformations:
        nearest_resize = K.augmentation.Resize(features1.shape[-2:], resample=0, align_corners=None, keepdim=True)
        depth1 = nearest_resize(batch["depth1"])
        depth2 = nearest_resize(batch["depth2"])

        
        image1_warped_onto_image2 = self.feature_warper.warp(features1, depth1, K_inv_1, K_inv_2, Rt_1_to_2)
        image2_warped_onto_image1 = self.feature_warper.warp(features2, depth2, K_inv_2, K_inv_1, Rt_2_to_1)



        def transform_points_1_to_2(points, index_in_batch):
            points = points.unsqueeze(0)
            return geometry.convert_world_to_image_coordinates(
                geometry.convert_image_coordinates_to_world(
                    image_coords=points,
                    depth=geometry.sample_depth_for_given_points(batch["depth1"][index_in_batch].unsqueeze(0), points),
                    K_inv=K_inv_1[index_in_batch].unsqueeze(0),
                    Rt=Rt_1_to_2[index_in_batch].unsqueeze(0),
                ),
                K_inv_2[index_in_batch].unsqueeze(0),
                torch.eye(4).unsqueeze(0).repeat(1, 1, 1).type_as(Rt_1_to_2),
                keep_depth=False,
            )[0]

        def transform_points_2_to_1(points, index_in_batch):
            points = points.unsqueeze(0)
            return geometry.convert_world_to_image_coordinates(
                geometry.convert_image_coordinates_to_world(
                    image_coords=points,
                    depth=geometry.sample_depth_for_given_points(batch["depth2"][index_in_batch].unsqueeze(0), points),
                    K_inv=K_inv_2[index_in_batch].unsqueeze(0),
                    Rt=Rt_2_to_1[index_in_batch].unsqueeze(0),
                ),
                K_inv_1[index_in_batch].unsqueeze(0),
                torch.eye(4).unsqueeze(0).repeat(1, 1, 1).type_as(Rt_1_to_2),
                keep_depth=False,
            )[0]

        return (image1_warped_onto_image2, image2_warped_onto_image1, 
        # mask1_warped_onto_mask2, mask2_warped_onto_mask1,
        # depth1_warped_onto_depth2, depth2_warped_onto_depth1,
        transform_points_1_to_2, transform_points_2_to_1)

    def register_2d_features(self, batch, features1, features2):
        M_1_to_2 = []
        M_2_to_1 = []
        for i, (p1, p2) in enumerate(zip(batch["points1"], batch["points2"])):
            if p1 is not None:
                p1, p2 = p1.unsqueeze(0), p2.unsqueeze(0)
                M_1_to_2.append(geometry.estimate_linear_warp(p1, p2).squeeze(0))
                M_2_to_1.append(geometry.estimate_linear_warp(p2, p1).squeeze(0))
            else:
                M_1_to_2.append(batch["transfm2d_1_to_2"][i])
                M_2_to_1.append(batch["transfm2d_2_to_1"][i])
        
        M_1_to_2 = torch.stack(M_1_to_2)
        M_2_to_1 = torch.stack(M_2_to_1)

        b, _, h, w = features1.shape
        image_coords = rearrange(
            geometry.get_index_grid(h, w, batch=b, type_as=features1),
            "b h w t -> b (h w) t",
        )
        image1_points_warped = geometry.transform_points(M_1_to_2, image_coords, keep_depth=True)
        image2_points_warped = geometry.transform_points(M_2_to_1, image_coords, keep_depth=True)
        image1_warped_onto_image2 = self.feature_warper.render_features_from_points(image1_points_warped, features1)
        image2_warped_onto_image1 = self.feature_warper.render_features_from_points(image2_points_warped, features2)

        def transform_points_1_to_2(points, index_in_batch):
            points = points.unsqueeze(0)
            return geometry.transform_points(M_1_to_2[index_in_batch].unsqueeze(0), points, keep_depth=False)[0]

        def transform_points_2_to_1(points, index_in_batch):
            points = points.unsqueeze(0)
            return geometry.transform_points(M_2_to_1[index_in_batch].unsqueeze(0), points, keep_depth=False)[0]

        return image1_warped_onto_image2, image2_warped_onto_image1, transform_points_1_to_2, transform_points_2_to_1

    def register_identity_features(self, batch, features1, features2):
        b, _, h, w = features1.shape
        image_coords = rearrange(
            geometry.get_index_grid(h, w, batch=b, type_as=features1),
            "b h w t -> b (h w) t",
        )
        image_coords = F.pad(image_coords, (0, 1), value=1)
        image1_warped_onto_image2 = self.feature_warper.render_features_from_points(image_coords, features1)
        image2_warped_onto_image1 = self.feature_warper.render_features_from_points(image_coords, features2)

        def transform_points(points, index_in_batch):
            return points

        return image1_warped_onto_image2, image2_warped_onto_image1, transform_points, transform_points 

    def register_features(self, batch, image1, image2, strategy):
        if len(image1) == 0:
            return [], [], None, None

        b, c, h, w = image1.shape

        if strategy == "3d":
            visibility = torch.ones((b, 1, h, w), requires_grad=False).type_as(image1)
      
            image1_warped_onto_image2, image2_warped_onto_image1, trasform_points_1_to_2, transform_points_2_to_1 = self.register_3d_features(
                batch, torch.cat([image1, visibility], dim=1), torch.cat([image2, visibility], dim=1)
            )

            # Extract visibility channels
            visibility1 = image1_warped_onto_image2[:, -1:, :, :]
            visibility2 = image2_warped_onto_image1[:, -1:, :, :]
            image1_warped_onto_image2_m = image1_warped_onto_image2[:, :-1, :, :]
            image2_warped_onto_image1_m = image2_warped_onto_image1[:, :-1, :, :]

            # Compute differences
            image1_diff = visibility2 * (image1 - image2_warped_onto_image1_m)
            image2_diff = visibility1 * (image2 - image1_warped_onto_image2_m)

            image1 = image1_diff
            image2 = image2_diff

        elif strategy == "2d":
            visibility = torch.ones((b, 1, h, w), requires_grad=False).type_as(image1)
            image1_warped_onto_image2, image2_warped_onto_image1, trasform_points_1_to_2, transform_points_2_to_1 = self.register_2d_features(
                batch, torch.cat([image1, visibility], dim=1), torch.cat([image2, visibility], dim=1)
            )
            visibility1 = image1_warped_onto_image2[:, -1:, :, :]
            visibility2 = image2_warped_onto_image1[:, -1:, :, :]
            image1_warped_onto_image2 = image1_warped_onto_image2[:, :-1, :, :]
            image2_warped_onto_image1 = image2_warped_onto_image1[:, :-1, :, :]
        elif strategy == "identity":
            image1_warped_onto_image2, image2_warped_onto_image1, trasform_points_1_to_2, transform_points_2_to_1 = self.register_identity_features(batch, image1, image2)
            visibility1 = torch.ones((b, 1, h, w), requires_grad=False).type_as(image1)
            visibility2 = torch.ones((b, 1, h, w), requires_grad=False).type_as(image1)
        return image1, image2, trasform_points_1_to_2, transform_points_2_to_1

    def forward(self, batch, image1, image2):
        image1, image2, transform_points_1_to_2, transform_points_2_to_1 = self.register_features(batch, image1, image2, "3d")

        batch["transform_points_1_to_2"] = lambda points, index: transform_points_1_to_2(points, index)
        batch["transform_points_2_to_1"] = lambda points, index: transform_points_2_to_1(points, index)

        return image1, image2


def estimate_Rt_using_camera_parameters(intrinsics1, intrinsics2, rotation1, rotation2, position1, position2):
    K_inv_1 = intrinsics1.inverse()
    K_inv_2 = intrinsics2.inverse()
    Rt_1_to_2, Rt_2_to_1 = geometry.get_relative_pose(
        rotation1,
        rotation2,
        position1,
        position2,
        as_single_matrix=True,
    )
    return K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1


def estimate_Rt_using_points_panorama(points1, points2, depth1, depth2):
    """
    Estimates the Rigid Transformation (Rt) between two panoramic images,
    utilizing the existing geometry.equirect_to_3d function.
    """
    b = len(points1)
    device_type = points1[0]
    
    # Identity matrices for K (panoramas have no pinhole focal length)
    K1_inv = torch.eye(3).unsqueeze(0).repeat(b, 1, 1).type_as(device_type)
    K2_inv = torch.eye(3).unsqueeze(0).repeat(b, 1, 1).type_as(device_type)
    
    batch_points1_in_world = []
    batch_points2_in_world = []
    
    for i in range(b):
        if depth1.dim() == 4:
            H, W = depth1[i, 0].shape
        elif depth1.dim() == 3:
            H, W = depth1[i].shape
        else:
            H, W = depth1.shape[-2:]
            
        pts1 = points1[i] # [N, 2] in absolute pixels
        pts2 = points2[i] # [N, 2] in absolute pixels
        
        # Sample Depth
        d1 = geometry.sample_depth_for_given_points(depth1[i].unsqueeze(0), pts1.unsqueeze(0)).view(-1)
        d2 = geometry.sample_depth_for_given_points(depth2[i].unsqueeze(0), pts2.unsqueeze(0)).view(-1)
        
        # Lift to 3D using YOUR function
        # Returns [N, 4] homogeneous coordinates [X, Y, Z, 1]
        pts1_3d_homo = geometry.equirect_to_3d(pts1, d1, W, H)
        pts2_3d_homo = geometry.equirect_to_3d(pts2, d2, W, H)
        
        # Drop the homogeneous '1' to get [N, 3] [X, Y, Z]
        pts1_3d = pts1_3d_homo[..., :3]
        pts2_3d = pts2_3d_homo[..., :3]
        
        batch_points1_in_world.append(pts1_3d)
        batch_points2_in_world.append(pts2_3d)

    #  Estimate Rigid Transformation (Rotation & Translation)
    Rt_1_to_2 = geometry.estimate_linear_warp(batch_points1_in_world, batch_points2_in_world)
    Rt_2_to_1 = geometry.estimate_linear_warp(batch_points2_in_world, batch_points1_in_world)
    
    return K1_inv, K2_inv, Rt_1_to_2, Rt_2_to_1


def estimate_Rt_using_points(points1, points2, depth1, depth2,foc1,foc2):
    # print(foc1,foc2,type(foc1),type(foc2))
    K_inv, Rt = geometry.setup_canonical_cameras(len(points1), tensor_to_infer_type_from=points1[0])
    # if foc1!=None and foc2!=None: # fixed
    if all(f is not None for f in foc1) and all(f is not None for f in foc2):

        if isinstance(foc1, list):
            foc1 = torch.tensor(foc1, dtype=torch.float32)
        if isinstance(foc2, list):
            foc2 = torch.tensor(foc2, dtype=torch.float32)
        print(f"Focales reçues - foc1: {foc1}, foc2: {foc2}")
        print(f"Ratio f1/f2: {foc1/foc2}")
        print(f"Ratio f1/f2: {foc2/foc1}")
        # Calcul du ratio de focales (f1/f2)
        ratio_f1_over_f2 = foc1 / foc2
        b = len(points1)
        device_type = points1[0]
        
        # Matrices fixes pour les deux directions (cohérence garantie)
        # Caméra 1 = référence canonique (identité)
        K1_inv = torch.eye(3).unsqueeze(0).repeat(b, 1, 1).type_as(device_type)
        
        # Caméra 2 = relative à caméra 1 (ratio f1/f2)
        K2_inv = torch.eye(3).unsqueeze(0).repeat(b, 1, 1).type_as(device_type)
        K2_inv[:, 0, 0] = ratio_f1_over_f2  # f1/f2
        K2_inv[:, 1, 1] = ratio_f1_over_f2  # f1/f2
    else:
        K1_inv,K2_inv=K_inv,K_inv
    
    batch_points1_in_world_coordinates = []
    batch_points2_in_world_coordinates = []
    for i in range(len(points1)):
        points1_in_world_coordinates = geometry.convert_image_coordinates_to_world(
            image_coords=points1[i].unsqueeze(0),
            depth=geometry.sample_depth_for_given_points(depth1[i].unsqueeze(0), points1[i].unsqueeze(0)),
            K_inv=K1_inv[i].unsqueeze(0),
            Rt=Rt[i].unsqueeze(0),
        ).squeeze(0)
        points2_in_world_coordinates = geometry.convert_image_coordinates_to_world(
            image_coords=points2[i].unsqueeze(0),
            depth=geometry.sample_depth_for_given_points(depth2[i].unsqueeze(0), points2[i].unsqueeze(0)),
            K_inv=K2_inv[i].unsqueeze(0),
            Rt=Rt[i].unsqueeze(0),
        ).squeeze(0)
        batch_points1_in_world_coordinates.append(points1_in_world_coordinates)
        batch_points2_in_world_coordinates.append(points2_in_world_coordinates)

    Rt_1_to_2 = geometry.estimate_linear_warp(batch_points1_in_world_coordinates, batch_points2_in_world_coordinates)
    Rt_2_to_1 = geometry.estimate_linear_warp(batch_points2_in_world_coordinates, batch_points1_in_world_coordinates)
    return K1_inv, K2_inv, Rt_1_to_2, Rt_2_to_1

def slice_batch_given_bool_array(batch, mask):
    sliced_batch = {}
    for key in batch.keys():
        if "transform" in key:
            continue
        if isinstance(batch[key], list):
            sliced_batch[key] = [batch[key][i] for i in range(len(batch[key])) if mask[i]]
            if "bbox" in key or "point" in key:
                continue
            if len(sliced_batch[key]) > 0 and isinstance(sliced_batch[key][0], torch.Tensor):
                sliced_batch[key] = rearrange(sliced_batch[key], "... -> ...")
        else:
            sliced_batch[key] = batch[key][mask]
    return sliced_batch


        
class DifferentiableFeatureWarper(nn.Module):
    def __init__(self, panorama_mode=False):
        super().__init__()
        self.panorama_mode = panorama_mode
        self._renderer_cache = {}

    def render(self, point_cloud, device, image_hw):
        cache_key = (image_hw, device)
        # no need to create a new renderer if we already have one for this image size and device
        if cache_key not in self._renderer_cache:
            raster_settings = PointsRasterizationSettings(
                image_size=image_hw,
                radius=float(1.5) / min(image_hw) * 2.0,
                bin_size=0,
                points_per_pixel=8,
            )
            canonical_cameras = PerspectiveCameras(
                R=rearrange(torch.eye(3), "r c -> 1 r c"),
                T=rearrange(torch.zeros(3), "n -> 1 n"),
            )
            canonical_rasterizer = PointsRasterizer(cameras=canonical_cameras, raster_settings=raster_settings)
            renderer = PointsRenderer(rasterizer=canonical_rasterizer, compositor=AlphaCompositor())
            renderer.to(device)
            self._renderer_cache[cache_key] = renderer
        with torch.autocast(device_type='cuda', enabled=False):
            rendered_features = rearrange(self._renderer_cache[cache_key](point_cloud, eps=1e-5), "b h w c -> b c h w")
        return rendered_features

    def setup_given_cameras(self, batch):
        src_camera_K_inv = torch.linalg.inv(batch["intrinsics1"])
        dst_camera_K_inv = torch.linalg.inv(batch["intrinsics2"])
        src_camera_Rt = geometry.construct_Rt_matrix(batch["rotation1"], batch["position1"])
        dst_camera_Rt = geometry.construct_Rt_matrix(batch["rotation2"], batch["position2"])
        return src_camera_K_inv, dst_camera_K_inv, src_camera_Rt, dst_camera_Rt

    def warp(self, features_src, depth_src, src_camera_K_inv, dst_camera_K_inv, Rt_src_to_dst):
        b, _, h, w = features_src.shape
        image_coords = rearrange(
            geometry.get_index_grid(h, w, batch=b, type_as=features_src),
            "b h w t -> b (h w) t",
        )
        if self.panorama_mode:

            # Step 1: lift to 3D using spherical back-projection
            # depth_src is [B, H, W] -> [B, H*W]
            if depth_src.dim() == 4:
                depth_flat = rearrange(depth_src, "b 1 h w -> b (h w)")
            else:
                depth_flat = rearrange(depth_src, "b h w -> b (h w)")
            # Use original W,H of panorama (features may be downsampled)
            points_3d = geometry.equirect_to_3d(image_coords, depth_flat, W=w, H=h)
            # [B, N, 4] homogeneous
            # Step 2: apply the 3D rigid transform Rt_src_to_dst
            # points_3d: [B, N, 4], Rt: [B, 4, 4]
            points_3d_warped = torch.einsum(
                "bij,bnj->bni", Rt_src_to_dst, points_3d
            )  # [B, N, 4]
            # Step 3: project warped points back to equirectangular coords
            src_points_in_dst = geometry.project_3d_to_equirect(
                points_3d_warped, W=w, H=h
            )  # [B, N, 3] -> (u_norm, v_norm, depth)

        else:

            src_points_in_dst = geometry.convert_world_to_image_coordinates(
                geometry.convert_image_coordinates_to_world(
                    image_coords=image_coords,
                    depth=rearrange(depth_src, "b h w -> b (h w)"),
                    K_inv=src_camera_K_inv,
                    Rt=Rt_src_to_dst,
                ),
                dst_camera_K_inv,
                torch.eye(4).unsqueeze(0).repeat(b, 1, 1).type_as(Rt_src_to_dst),
                keep_depth=True,
            )
        return self.render_features_from_points(src_points_in_dst, features_src)

    def render_features_from_points(self, points_in_3d, features):
        # unchanged
        b, _, h, w = features.shape
        src_point_cloud = Pointclouds(
            # points=geometry.convert_to_pytorch3d_coordinate_system(points_in_3d),
            # Cast to float32: pytorch3d rasterizer doesn't support BFloat16
            points=geometry.convert_to_pytorch3d_coordinate_system(points_in_3d, image_hw=(h, w)).float(),
            features=rearrange(features, "b c h w -> b (h w) c").float(),
        )
        # 1. Get the raw render (with the tears at the poles)
        rendered = self.render(src_point_cloud, features.device, (h, w))
            
        return rendered

    def render_warped_images_from_ground_truth_data(self, batch):
        (
            image1_camera_K_inv,
            image2_camera_K_inv,
            image1_camera_Rt,
            image2_camera_Rt,
        ) = self.setup_given_cameras(batch)
        Rt_1_to_2 = torch.einsum("bij,bjk->bik", torch.linalg.inv(image2_camera_Rt), image1_camera_Rt)
        Rt_2_to_1 = torch.einsum("bij,bjk->bik", torch.linalg.inv(image1_camera_Rt), image2_camera_Rt)
        image1_warped_onto_image2 = self.warp(batch["image1"], batch["depth1"], image1_camera_K_inv, image2_camera_K_inv, Rt_1_to_2)
        image2_warped_onto_image1 = self.warp(batch["image2"], batch["depth2"], image2_camera_K_inv, image1_camera_K_inv, Rt_2_to_1)
        return image1_warped_onto_image2, image2_warped_onto_image1
    
    
    def warp_with_mask(self, features_src, depth_src, mask_2d_classes, src_camera_K_inv, dst_camera_K_inv, Rt_src_to_dst):
        # All the mask/depth preprocessing stays exactly as your original code
        b, c, h, w = features_src.shape
        
        # Convertir en tensor PyTorch
        if mask_2d_classes is None:
            print("mask_2d_classes est None, création d'une matrice de 1s")
            mask_2d_classes = torch.ones(b, h, w, dtype=torch.float32, device=features_src.device)
        else:
            if isinstance(mask_2d_classes, list):
                if all(m is None for m in mask_2d_classes):
                    print("Tous les masques de la liste sont None, création d'une matrice de 1s")
                    mask_2d_classes = torch.ones(b, h, w, dtype=torch.float32, device=features_src.device)
                else:
                    processed_masks = []
                    for i, m in enumerate(mask_2d_classes):
                        if m is None:
                            print(f"Masque {i} est None, création d'une matrice de 1s")
                            processed_masks.append(torch.ones(h, w, dtype=torch.float32))
                        else:
                            if isinstance(m, np.ndarray):
                                processed_masks.append(torch.from_numpy(m))
                            else:
                                processed_masks.append(torch.tensor(m))
                    mask_2d_classes = torch.stack(processed_masks)
            elif isinstance(mask_2d_classes, np.ndarray):
                mask_2d_classes = torch.from_numpy(mask_2d_classes)
            elif not torch.is_tensor(mask_2d_classes):
                mask_2d_classes = torch.tensor(mask_2d_classes)

        mask_2d_classes = mask_2d_classes.float().to(features_src.device)

        # --- Resize selon ta logique ---
        if mask_2d_classes.shape[-2:] != (h, w):
            # print(f"Resize masque avec Kornia: {mask_2d_classes.shape} → ({h}, {w})")
            resize = K.augmentation.Resize((h, w), resample=2, keepdim=True)
            mask_2d_classes = resize(mask_2d_classes.unsqueeze(1)).squeeze(1)
            mask_2d_binary = (mask_2d_classes > 0).float()
        else:
            mask_2d_binary = (mask_2d_classes > 0).float()

        # --- Ajuster batch si nécessaire ---
        if mask_2d_classes.shape[0] != b:
            if mask_2d_classes.shape[0] > b:
                mask_2d_classes = mask_2d_classes[:b]
                mask_2d_binary = mask_2d_binary[:b]
            else:
                mask_2d_classes = mask_2d_classes.repeat(b // mask_2d_classes.shape[0] + 1, 1, 1)[:b]
                mask_2d_binary = mask_2d_binary.repeat(b // mask_2d_binary.shape[0] + 1, 1, 1)[:b]

        # --- Appliquer le masque binaire sur features et depth ---
        masked_depth = depth_src * mask_2d_binary
        mask_features = mask_2d_binary.unsqueeze(1)  # [b, 1, h, w]
        masked_features = features_src * mask_features
        # --- Ajouter le masque multi-classes comme canal supplémentaire ---
        mask_classes_channel = mask_2d_classes.unsqueeze(1)
        masked_depth_channel=masked_depth.unsqueeze(1)
        features_plus_mask = torch.cat([masked_features, mask_classes_channel,masked_depth_channel], dim=1)
        #features_plus_mask_plus_depth=torch.cat([features_plus_mask,masked_depth_channel],dim=1)
        
        # depth_src passed here is the ORIGINAL (unmasked) depth for geometry
        return self.warp(features_plus_mask, depth_src, src_camera_K_inv, dst_camera_K_inv, Rt_src_to_dst)
        
    