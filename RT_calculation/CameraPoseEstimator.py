import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch_compat_patch # remove it if not using romav2
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import py360convert
from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs
from depth_anything_3.api import DepthAnything3
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from einops import rearrange
import kornia as K
from cyws360.correspondence_extractor import CorrespondenceExtractor
import DAP.test.infer as DAP_infer 
from DAP.test.infer import load_model as DAP_load_model
import yaml
from easydict import EasyDict
from cyws360.registeration_module import estimate_Rt_using_points_panorama
from cyws360.registeration_module import FeatureRegisterationModule
import copy
import torchvision.utils as vutils


class CameraPoseEstimator:
    def __init__(self, cfg, device):
        self.device = device
        self.cfg = cfg
        self.face_size = self.cfg['face_size']
        self.translation_tolerance = self.cfg['translation_tolerance']
        self.fov_degrees = self.cfg['fov_degrees']
        self.intrinsic_matrix = self.get_intrinsic_matrix(self.fov_degrees)
        if self.cfg['use_mapanything']:
            self.model = MapAnything.from_pretrained(self.cfg['mapanything_model_name']).to(self.device)
            self.model_name = "mapanything"
        else:
            self.model = DepthAnything3.from_pretrained(self.cfg['depthanything_model_name']).to(self.device)
            self.model_name = "depthanything3"
        print(f'[INFO] Initialized CameraPoseEstimator with model "{self.model_name}" on device "{self.device}".')

        # for occlusion
        self.dfrm_module = FeatureRegisterationModule(cfg, intraclasse=False).to(device)
        self.depth_predictor = DAP_depth_estimation(cfg)

    def get_intrinsic_matrix(self, fov_degrees):
        '''
        Calculates the intrinsic matrix for a given Field of View.
        '''
        fov_rad = np.deg2rad(fov_degrees)
        
        # True focal length formula based on FOV and image width
        focal_length = (self.face_size / 2.0) / np.tan(fov_rad / 2.0)
        
        K = np.array([
            [focal_length, 0, self.face_size / 2.0],
            [0, focal_length, self.face_size / 2.0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        return K

    def get_inverse_local_offsets(self):
        """
        Dynamically generates the 4x4 inverse transformation matrices 
        based on the number of views in the configuration.
        """
        offsets = {}
        num_views = self.cfg.get('num_views', 8)
        step_angle = 360.0 / num_views

        for i in range(num_views):
            yaw = i * step_angle
            name = f'yaw_{int(yaw)}'
            
            # The inverse of a positive Yaw is a negative Yaw
            inverse_yaw = -yaw
            
            # Create a 3x3 rotation matrix for the inverse yaw rotation
            r = R.from_euler('y', inverse_yaw, degrees=True).as_matrix()

            # Create the 4x4 Homogeneous transformation matrix
            inverse_transform = np.eye(4)
            inverse_transform[:3, :3] = r
            offsets[name] = inverse_transform
            
        return offsets
    
    def extract_horizontal_cubemap_faces(self, panorama_image, sequence_id, output_dir=None, image_name=None, save_results=False):
        """
        Extract N overlapping horizontal perspective views from the panorama.
        """
        fov_degrees = self.cfg['fov_degrees']
        num_views = self.cfg.get('num_views', 8)
        step_angle = 360.0 / num_views
        
        faces_dict = {}
        
        for i in range(num_views):
            yaw = i * step_angle
            name = f'yaw_{int(yaw)}' # e.g., 'yaw_0', 'yaw_45', etc.
            
            face = py360convert.e2p(
                panorama_image, 
                fov_deg=(fov_degrees, fov_degrees), 
                u_deg=yaw, 
                v_deg=0.0, 
                out_hw=(self.face_size, self.face_size), 
                in_rot_deg=0, 
                mode='bilinear'
            )
            faces_dict[name] = face

        if save_results and output_dir and image_name:
            self.save_faces_as_images(faces_dict, output_dir=output_dir, image_name=image_name, sequence_id=sequence_id)

        return faces_dict

    def save_faces_as_images(self, faces_dict, output_dir, image_name, sequence_id):
        '''
        save the cubemap faces in one plot for visualization
        '''
        face_names = list(faces_dict.keys())
        face_images = list(faces_dict.values())
        border_size = 10
        num_images = len(face_names)
        grid_image = np.zeros((self.face_size, self.face_size * num_images + border_size * (num_images - 1), 3), dtype=np.uint8)
        for i, face in enumerate(face_names):
            start_x = i * (self.face_size + border_size)
            grid_image[:, start_x:start_x + self.face_size] = face_images[i]

        cv2.imwrite(os.path.join(output_dir, sequence_id, 'cubemaps', f'{image_name}_cubemap_faces.png'), grid_image)
        print(f'[INFO] Saved cubemap faces for {image_name} to {os.path.join(output_dir, sequence_id, "cubemaps", f"{image_name}_cubemap_faces.png")}')

    def inference_mapanything(self, face_images):
        '''
        Run MapAnything inference on the input face image to get camera poses.
        '''
        # MapAnything expects a list of dictionaries for multi-modal inputs
        ma_views = []

        for img in face_images:
            ma_views.append({
                'img': img,
                'intrinsics': self.intrinsic_matrix,
                'data_norm_type': ['dinov2']
            })

        processed_views = preprocess_inputs(ma_views)
        ma_predictions = self.model.infer(processed_views)
        print(f'[INFO] MapAnything raw predictions len: {len(ma_predictions)} views, each with keys: {ma_predictions[0].keys()}')
        # Extract the 4x4 matrices
        ma_poses = []
        for pred in ma_predictions:
            pose = pred['camera_poses'].cpu().numpy().squeeze(0)
            scale = pred['metric_scaling_factor'].item()
            # print(f'[DEBUG] MapAnything scale:\n{scale}')
            ma_poses.append(pose)
            
        print(f'[INFO] MapAnything predicted poses shape: {ma_poses[0].shape}')
        return ma_poses
    
    def inference_depthanything(self, face_images):
        '''
        Run DepthAnything inference on the input face images to get camera poses.
        '''
        
        da3_intrinsics = np.stack([self.intrinsic_matrix] * len(face_images))

        da_predictions = self.model.inference(face_images, intrinsics=da3_intrinsics, use_ray_pose=True)

        da_poses = da_predictions.extrinsics
        print(f'[INFO] DepthAnything3 predicted poses shape: {da_poses.shape}')
        

        # Pad the 3x4 matrices to 4x4
        N = da_poses.shape[0]
        da_poses_4x4 = np.zeros((N, 4, 4), dtype=np.float32)
        da_poses_4x4[:, :3, :] = da_poses   # Copy the 3x4 data into the top
        da_poses_4x4[:, 3, 3] = 1.0             # Add the '1' to the bottom right
        
        # Convert from World-to-Camera (Extrinsics) to Camera-to-World (Poses)
        c2w_poses = []
        for i in range(N):
            w2c_matrix = da_poses_4x4[i]
            c2w_matrix = np.linalg.inv(w2c_matrix)
            c2w_poses.append(c2w_matrix)
            
        da_poses_final = np.array(c2w_poses)
        print(f'[INFO] DA3 formatted 4x4 Poses shape: {da_poses_final.shape}')
        return da_poses_final
    
    def compute_panorama_pose(self, predicted_face_poses, translation_tolerance=0.5):
        """
        Takes the glocal poses of the cubemap faces, applies the inverse offsets,
        filters out bad matches, and return the true panorama center pose.

        Args:
            :param predicted_face_poses: Dictionary {'yaw_0': Rt_matrix, 'yaw_45': Rt_matrix, ...}
                                    where Rt_matrix is a 4x4 numpy array.
            :param translation_tolerance: Max allowed distance (in meters/units) from the median center to be considered a "good" match.
        """
        inverse_offsets = self.get_inverse_local_offsets()

        predicted_centers = []
        predicted_rotations = []
        valid_faces = []

        # Calculate the predicted panorama center from every face
        for face, RT_global in predicted_face_poses.items():
            if RT_global is None:
                continue
            
            RT_center = RT_global @ inverse_offsets[face]
            
            # extracrt the translation (center) and rotation
            translation = RT_center[:3, 3]
            rotation_matrix = RT_center[:3, :3]

            predicted_centers.append(translation)
            predicted_rotations.append(rotation_matrix)
            valid_faces.append(face)
        
        if len(predicted_centers) == 0:
            print('!! [ERROR] No valid face poses provided.')
            return None
        
        predicted_centers = np.array(predicted_centers)
        print(f'[INFO] Predicted centers from valid faces: {predicted_centers}')
        median_center = np.median(predicted_centers, axis=0)

        # Filter out bad matches based on translation distance from the median center
        filtered_centers = []
        filtered_rotations = []

        for center, rotation, face in zip(predicted_centers, predicted_rotations, valid_faces):
            distance = np.linalg.norm(center - median_center)
            if distance <= translation_tolerance:
                filtered_centers.append(center)
                filtered_rotations.append(rotation)
                print(f'[INFO] Face "{face}" is a good match (distance {distance:.2f} <= tolerance {translation_tolerance}).')
            else:
                print(f'!! [WARNING] Face "{face}" is a bad match (distance {distance:.2f} > tolerance {translation_tolerance}).')


        if len(filtered_centers) == 0:
            print('!! [ERROR] No valid face poses after filtering.')
            return None
        
        # Average the valid poses
        final_translation = np.mean(filtered_centers, axis=0)

        # average rotation (using Scipy for stable Quaternion averaging)
        rotations_scipy = R.from_matrix(filtered_rotations)
        final_rotation = rotations_scipy.mean().as_matrix()

        # Construct the final 4x4 transformation matrix
        final_RT = np.eye(4)
        final_RT[:3, :3] = final_rotation
        final_RT[:3, 3] = final_translation
        return final_RT
    
    def run(self, panorama_A, panorama_B, sequence_id, save_results=False, output_dir=None, image_names=None):
        """
        Main function to estimate the transformation between two panoramas.
        """

        # Step 1: Extract cubemap faces from both panoramas
        faces_A = self.extract_horizontal_cubemap_faces(panorama_A, sequence_id, output_dir, image_names[0] if image_names else None, save_results)
        faces_B = self.extract_horizontal_cubemap_faces(panorama_B, sequence_id, output_dir, image_names[1] if image_names else None, save_results)

        combined_faces = list(faces_A.values()) + list(faces_B.values())

        if self.cfg['use_mapanything']:
            predicted_poses = self.inference_mapanything(combined_faces)
        else:
            predicted_poses = self.inference_depthanything(combined_faces)
        
        # Dynamically split the predicted poses back into A and B dictionaries
        keys_A = list(faces_A.keys())
        keys_B = list(faces_B.keys())
        num_A = len(keys_A)
        predicted_poses_A_dict = dict(zip(keys_A, predicted_poses[:num_A]))
        predicted_poses_B_dict = dict(zip(keys_B, predicted_poses[num_A:]))


        # Step 3: Compute the global panorama pose from the local face poses
        panorama_pose_A = self.compute_panorama_pose(predicted_poses_A_dict, translation_tolerance=self.translation_tolerance)
        panorama_pose_B = self.compute_panorama_pose(predicted_poses_B_dict, translation_tolerance=self.translation_tolerance)
        
        if panorama_pose_A is None or panorama_pose_B is None:
            print("!! [ERROR] Could not compute relative pose due to missing valid centers.")
            return None, None

        # CORRECTED: 
        Rt_1_to_2 = np.linalg.inv(panorama_pose_B) @ panorama_pose_A
        Rt_2_to_1 = np.linalg.inv(panorama_pose_A) @ panorama_pose_B

        Rt_1_to_2_tensor = torch.tensor(Rt_1_to_2, dtype=torch.float32)
        Rt_2_to_1_tensor = torch.tensor(Rt_2_to_1, dtype=torch.float32)
        
        return Rt_1_to_2_tensor, Rt_2_to_1_tensor
    
    def generate_occlusion_mask(self, panorama_A_path, panorama_B_path, sequence_id, save_dir, Rt_1_to_2_tensor=None, Rt_2_to_1_tensor=None, model_name=None, batch=None):

        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3,1,1)
        IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3,1,1)

        def denorm(img):
            return (img * IMAGENET_STD + IMAGENET_MEAN).clamp(0,1)

        panorama_A = cv2.imread(panorama_A_path)
        panorama_B = cv2.imread(panorama_B_path)
        h, w, _ = panorama_A.shape

        if batch is None:
            batch = prepare_batch(panorama_A_path, panorama_B_path, self.cfg, self.depth_predictor, None, self.device)

        visibility = torch.ones((1, 1, h, w), requires_grad=False).type_as(batch['image1'])
        # add visibility to image
        image1_with_visibility = torch.cat([batch['image1'], visibility], dim=1)
        image2_with_visibility = torch.cat([batch['image2'], visibility], dim=1)

        K1_inv = torch.eye(3).unsqueeze(0).repeat(1, 1, 1).type_as(batch['image1'])
        K2_inv = torch.eye(3).unsqueeze(0).repeat(1, 1, 1).type_as(batch['image2'])

        if Rt_1_to_2_tensor is None or Rt_2_to_1_tensor is None:
            Rt_1_to_2_tensor, Rt_2_to_1_tensor = self.run(panorama_A, panorama_B, sequence_id)

        if Rt_1_to_2_tensor.dim() == 2:
            Rt_1_to_2_tensor = Rt_1_to_2_tensor.unsqueeze(0)
        if Rt_2_to_1_tensor.dim() == 2:
            Rt_2_to_1_tensor = Rt_2_to_1_tensor.unsqueeze(0)

        # Ensure they are on the correct device (GPU) to prevent Einsum crashes
        Rt_1_to_2_tensor = Rt_1_to_2_tensor.to(self.device, dtype=batch['image1'].dtype)
        Rt_2_to_1_tensor = Rt_2_to_1_tensor.to(self.device, dtype=batch['image2'].dtype)

        image1_warped = self.dfrm_module.feature_warper.warp(image1_with_visibility, batch['depth1'], K1_inv, K2_inv, Rt_1_to_2_tensor)
        image2_warped = self.dfrm_module.feature_warper.warp(image2_with_visibility, batch['depth2'], K2_inv, K1_inv, Rt_2_to_1_tensor)

        # Extract RGB and visibility masks separately
        image1_warped_rgb = image1_warped[:, :3, :, :]
        visibility_mask_1 = image1_warped[:, -1:, :, :]

        image2_warped_rgb = image2_warped[:, :3, :, :]
        visibility_mask_2 = image2_warped[:, -1:, :, :]

        # Save results
        os.makedirs(save_dir, exist_ok=True)
        i = 0 
        # Make grids with only the 3-channel RGB images
        side_by_side_1 = vutils.make_grid([denorm(batch['image2'][i]), denorm(batch['image1'][i]), denorm(image1_warped_rgb[i])], nrow=3, padding=5, pad_value=0.8)  
        side_by_side_2 = vutils.make_grid([denorm(batch['image1'][i]), denorm(batch['image2'][i]), denorm(image2_warped_rgb[i])], nrow=3, padding=5, pad_value=0.8)

        # Save Side-by-Side Images
        if model_name is None:
            model_name = ""
        name = os.path.basename(panorama_A_path).split('.')[0]
        vutils.save_image(side_by_side_1, os.path.join(save_dir, f"{name}{model_name}_side_by_side_1.png"))
        vutils.save_image(side_by_side_2, os.path.join(save_dir, f"{name}{model_name}_side_by_side_2.png"))

        # Save Occlusion Masks
        vutils.save_image(visibility_mask_1[i], os.path.join(save_dir, f"{name}{model_name}_mask_1.png"))
        vutils.save_image(visibility_mask_2[i], os.path.join(save_dir, f"{name}{model_name}_mask_2.png"))
        print(f"\n[SUCCESS] Check the '{save_dir}' folder!")

    
    def plot_camera_frustum(self, ax, Rt_matrix, name, scale=0.5):
        """
        Plots a 3D camera frustum, swapping CV coordinates to Matplotlib coordinates
        so the Z-axis correctly represents forward depth.
        """
        center = Rt_matrix[:3, 3]
        rotation = Rt_matrix[:3, :3]
        
        # Local CV axes (X=Right, Y=Down, Z=Forward)
        x_axis = rotation[:, 0] 
        y_axis = rotation[:, 1] 
        z_axis = rotation[:, 2] 
        
        ip_center = center + z_axis * scale
        hw = scale * 0.5 
        
        # Calculate 4 corners in CV space 
        # (Note: Because CV Y is Down, -Y moves the corner to the "Top" of the camera)
        tl = ip_center - hw * x_axis - hw * y_axis 
        tr = ip_center + hw * x_axis - hw * y_axis 
        br = ip_center + hw * x_axis + hw * y_axis 
        bl = ip_center - hw * x_axis + hw * y_axis 
        up_point = ip_center - y_axis * (scale * 0.5) 

        # --- THE AXIS SWAP ---
        # Helper to convert [X(Right), Y(Down), Z(Forward)] -> [X(Right), Y(Forward), Z(Up)]
        def to_mpl(pt):
            return np.array([pt[0], pt[2], -pt[1]])

        mpl_center = to_mpl(center)
        mpl_corners = [to_mpl(tl), to_mpl(tr), to_mpl(br), to_mpl(bl)]
        mpl_up = to_mpl(up_point)

        # 1. Plot the center point (Lens)
        ax.scatter(*mpl_center, color='black', s=30)
        ax.text(mpl_center[0], mpl_center[1], mpl_center[2] + 0.1, f' {name}', color='black', fontweight='bold')
        
        # 2. Plot the pyramid lines
        for corner in mpl_corners:
            ax.plot([mpl_center[0], corner[0]], [mpl_center[1], corner[1]], [mpl_center[2], corner[2]], color='blue', alpha=0.6)
            
        # 3. Plot the image plane boundary (Red screen)
        plane_x = [c[0] for c in mpl_corners] + [mpl_corners[0][0]]
        plane_y = [c[1] for c in mpl_corners] + [mpl_corners[0][1]]
        plane_z = [c[2] for c in mpl_corners] + [mpl_corners[0][2]]
        ax.plot(plane_x, plane_y, plane_z, color='red', linewidth=2)
        
        # 4. Plot green antenna showing "Up"
        mpl_ip_center = to_mpl(ip_center)
        ax.plot([mpl_ip_center[0], mpl_up[0]], [mpl_ip_center[1], mpl_up[1]], [mpl_ip_center[2], mpl_up[2]], color='green', linewidth=3)

    def verify_poses_visually(self, Rt_1_to_2, image_name, sequence_id, scale=1.0):
        """
        Creates an Isometric 3D plot of Panorama A and Panorama B using frustums.
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        Rt_A = np.eye(4)
        Rt_B = Rt_1_to_2
        
        self.plot_camera_frustum(ax, Rt_A, "Pano A", scale=scale)
        self.plot_camera_frustum(ax, Rt_B, "Pano B", scale=scale)
        
        # Swapped dotted line
        mpl_A = np.array([Rt_A[0,3], Rt_A[2,3], -Rt_A[1,3]])
        mpl_B = np.array([Rt_B[0,3], Rt_B[2,3], -Rt_B[1,3]])
        ax.plot([mpl_A[0], mpl_B[0]], 
                [mpl_A[1], mpl_B[1]], 
                [mpl_A[2], mpl_B[2]], color='gray', linestyle='--', linewidth=2)
        
        # Labels updated to reflect the new Matplotlib reality
        ax.set_xlabel('X axis (Right)')
        ax.set_ylabel('Y axis (Forward / Depth)')
        ax.set_zlabel('Z axis (Up)')
        ax.set_title('Estimated Camera Poses (True Depth View)')
        
        # Calculate limits based on the swapped coordinates
        max_dist = np.abs(mpl_B).max()
        limit = max(max_dist, 1.5) 
        
        ax.set_xlim([-limit, limit])
        ax.set_ylim([-limit, limit])
        ax.set_zlim([-limit, limit])

        try:
            ax.set_box_aspect([1,1,1]) 
        except AttributeError:
            pass 

        # A beautiful isometric angle looking down slightly at the scene
        ax.view_init(elev=20, azim=-45)

        save_path = os.path.join(self.cfg['output_dir_ext'], sequence_id, "cubemaps", f'{image_name}_estimated_poses.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'[INFO] Saved 3D pose plot to {save_path}')

    def print_human_readable_pose(self, Rt_matrix, name="Relative Pose"):
        """
        Decomposes a 4x4 transformation matrix into human-readable 
        distance, directional shifts, and rotation angles (Yaw, Pitch, Roll).
        """
        if torch.is_tensor(Rt_matrix):
            Rt_matrix = Rt_matrix.cpu().numpy()

        # Extract Translation (3x1 vector) and Rotation (3x3 matrix)
        T = Rt_matrix[:3, 3]
        R_mat = Rt_matrix[:3, :3]
        
        # 1. Calculate Total Distance
        distance = np.linalg.norm(T)
        
        # 2. Extract Euler Angles (Degrees)
        # In Computer Vision (X=Right, Y=Down, Z=Forward):
        # Rotation around Y = Yaw (Turning left/right)
        # Rotation around X = Pitch (Looking up/down)
        # Rotation around Z = Roll (Tilting head sideways)
        rot = R.from_matrix(R_mat)
        # We use 'yxz' order to extract them cleanly
        euler_angles = rot.as_euler('yxz', degrees=True)
        yaw, pitch, roll = euler_angles[0], euler_angles[1], euler_angles[2]
        
        # Print the Summary
        print(f"\n==========================================")
        print(f" SUMMARY: {name}")
        print(f"==========================================")
        print(f" TRANSLATION")
        print(f"  Total Distance : {distance:.2f} units")
        print(f"  Right / Left   (X) : {T[0]:+8.2f} units")
        print(f"  Down / Up      (Y) : {T[1]:+8.2f} units")
        print(f"  Forward / Back (Z) : {T[2]:+8.2f} units")
        print(f"")
        print(f" ROTATION")
        print(f"  Yaw   (Turn L/R)   : {yaw:+8.2f}°")
        print(f"  Pitch (Look U/D)   : {pitch:+8.2f}°")
        print(f"  Roll  (Tilt Head)  : {roll:+8.2f}°")
        print(f"==========================================\n")


def read_image_as_pilrgb(path_to_image):
    assert path_to_image is not None
    with open(path_to_image, "rb") as file:
        pil_image = Image.open(file).convert("RGB")
    return pil_image

def normalise_image(img_as_tensor):
    imagenet_normalisation = K.enhance.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img = rearrange(img_as_tensor, "c h w -> 1 c h w")
    img = imagenet_normalisation(img)
    return img.squeeze()

def read_image_as_tensor(pil_image):
    image_as_tensor = pil_to_tensor(pil_image).float()
    return image_as_tensor


def get_easy_dict_from_yaml_file(path_to_yaml_file):
    """Reads a yaml and returns it as an easy dict."""
    with open(path_to_yaml_file, "r") as stream:
        yaml_file = yaml.safe_load(stream)
    return EasyDict(yaml_file)

def DAP_depth_estimation(cfg):
    config_path = cfg.dap_config_path
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print("DAP Config loaded.")

    config["load_weights_dir"] = cfg.dap_load_weights_dir
    model, _ = DAP_load_model(config)
    return model

def prepare_batch(image_a_path, image_b_path, configs, depth_predictor, correspondence_extractor=None, device=None):
    item = {
        "image1_path": image_a_path,
        "image2_path": image_b_path,
        "registration_strategy": "3d", 
    }

    # 1. Load Images
    img1_pil = read_image_as_pilrgb(image_a_path)
    img2_pil = read_image_as_pilrgb(image_b_path)
    
    item['image1'] = read_image_as_tensor(img1_pil)
    item['image2'] = read_image_as_tensor(img2_pil)
    
    # 2. Zero out the bottom 23% (Crucial for panoramas to hide tripod/car)
    h1, w1 = item["image1"].shape[-2:]
    h2, w2 = item["image2"].shape[-2:]
    item["image1"][:, int(h1*0.77):, :] = 0
    item["image2"][:, int(h2*0.77):, :] = 0

    original_hw1 = item["image1"].shape[-2:]

    # 3. Depth Estimation
    print("[INFO] Predicting Depth...")
    if configs.depth_model == "unidepth":
        # # Assuming unidepths is imported/available in your scope
        # item["depth1"] = torch.from_numpy(unidepths(item["image1"], depth_predictor))
        # item["depth2"] = torch.from_numpy(unidepths(item["image2"], depth_predictor))
        pass
    else:   
        # Assuming DAP_infer is imported/available in your scope
        item["depth1"] = torch.from_numpy(DAP_infer.infer_raw(depth_predictor, device, item["image1"].permute(1, 2, 0).numpy()))
        item["depth2"] = torch.from_numpy(DAP_infer.infer_raw(depth_predictor, device, item["image2"].permute(1, 2, 0).numpy()))

    # 4. First Normalization
    item['image1'] = item['image1'] / 255.0
    item['image2'] = item['image2'] / 255.0

    # Ensure keys exist for the correspondence extractor
    for key in ["intrinsics1", "intrinsics2", "rotation1", "rotation2", "position1", "position2", "transfm2d_1_to_2", "transfm2d_2_to_1", "focale1", "focale2"]:
        item[key] = None
    
    # 5. Correspondence Extraction
    print("[INFO] Extracting Correspondences...")
    if correspondence_extractor is not None:
        dummy_batch = {k: [v] for k, v in item.items()}
        dummy_batch = correspondence_extractor(dummy_batch)
        for k, v in dummy_batch.items():
            item[k] = v[0]

    # 6. Resizing & Final Normalization
    if configs.apply_resize:
        target_shape = (224, 224)
        nearest_resize = K.augmentation.Resize(target_shape, resample=0, align_corners=None, keepdim=True)
        bicubic_resize = K.augmentation.Resize(target_shape, resample=2, keepdim=True)

        item["image1"] = bicubic_resize(normalise_image(item["image1"]))
        item["image2"] = bicubic_resize(normalise_image(item["image2"]))

        if item["depth1"] is not None: item["depth1"] = nearest_resize(item["depth1"])
        if item["depth2"] is not None: item["depth2"] = nearest_resize(item["depth2"])
    else:
        item["image1"] = normalise_image(item["image1"])
        item["image2"] = normalise_image(item["image2"])

    # 7. Package into Batch and Compute RT
    print("[INFO] Computing RT Matrix...")
    batch = {}
    for k, v in item.items():
        if torch.is_tensor(v):
            batch[k] = v.unsqueeze(0).to(device)
        elif isinstance(v, (int, float)):
            batch[k] = torch.tensor([v], dtype=torch.float32).to(device)
        else:
            batch[k] = [v]
    
    return batch


def estimate_dfrm_raw_images(image_a_path, image_b_path, configs, depth_predictor, correspondence_extractor, device):
    """
    Computes DFRM RT for two raw images.
    """
    print(f"\n{'='*50}\nEstimating DFRM RT on-the-fly...\n{'='*50}")
    batch = prepare_batch(image_a_path, image_b_path, configs, depth_predictor, correspondence_extractor, device)
    
    K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1 = estimate_Rt_using_points_panorama(
        batch["points1"],
        batch["points2"],
        batch["depth1"],
        batch["depth2"],
    )
    
    return batch, K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1


def compare_RT_computed(image_a_path, image_b_path, sequence_id, cfg, estimator_da3, estimator_mapanything, depth_predictor, correspondence_extractor, device):
    """
    Compares the RT computed by DFRM and the CameraPoseEstimator (using MapAnything or DepthAnything3).
    """
    print(f"\n{'='*50}\nComparing DFRM RT with CameraPoseEstimator...\n{'='*50}")
    output_dir = cfg['output_dir_ext']
    os.makedirs(os.path.join(output_dir, sequence_id, 'cubemaps'), exist_ok=True)
    
    # 1. Compute DFRM RT
    torch.set_float32_matmul_precision('highest')
    print(torch.get_float32_matmul_precision())
    batch, K_inv_1, K_inv_2, Rt_dfrm_1_to_2, Rt_dfrm_2_to_1 = estimate_dfrm_raw_images(
        image_a_path, image_b_path, cfg, depth_predictor, correspondence_extractor, device
    )

    # 2. Load Panoramas for Extrinsic Estimation
    panorama_A = cv2.imread(image_a_path)
    panorama_B = cv2.imread(image_b_path)
    cv2.imwrite(os.path.join(output_dir, sequence_id, 'cubemaps', panorama_a_name), panorama_A)
    cv2.imwrite(os.path.join(output_dir, sequence_id, 'cubemaps', panorama_b_name), panorama_B)

    # 3. Compute Extrinsic Estimation RT (using MapAnything and DepthAnything3)
    Rt_ext_1_to_2_mapanything, Rt_ext_2_to_1_mapanything = estimator_mapanything.run(panorama_A, panorama_B, sequence_id,
                                                                                                        save_results=True, 
                                                                                                        output_dir=output_dir, 
                                                                                                        image_names=[os.path.basename(image_a_path).split('.')[0], os.path.basename(image_b_path).split('.')[0]])
    Rt_ext_1_to_2_depthanything, Rt_ext_2_to_1_depthanything = estimator_da3.run(panorama_A, panorama_B, sequence_id)
    # 4. Print Results
    print("\n--- DFRM Estimated RT from Panorama A to B ---")
    print(Rt_dfrm_2_to_1.cpu().numpy())
    if Rt_dfrm_2_to_1 is not None:
        estimator_mapanything.verify_poses_visually(Rt_dfrm_2_to_1[0].cpu().numpy(),sequence_id=sequence_id, scale = 0.5, image_name=f'{panorama_a_name.split(".")[0]}_to_{panorama_b_name.split(".")[0]}_dfrm')
        estimator_mapanything.print_human_readable_pose(Rt_dfrm_2_to_1[0], name="Pano A ➔ Pano B")
    
    print("\n--- CameraPoseEstimator (MapAnything) Estimated RT from Panorama A to B ---")
    print(Rt_ext_2_to_1_mapanything.cpu().numpy())
    if Rt_ext_2_to_1_mapanything is not None:
        estimator_mapanything.verify_poses_visually(Rt_ext_2_to_1_mapanything.cpu().numpy(), sequence_id=sequence_id, scale = 1, image_name=f'{panorama_a_name.split(".")[0]}_to_{panorama_b_name.split(".")[0]}_mapanything')
        estimator_mapanything.print_human_readable_pose(Rt_ext_2_to_1_mapanything, name="Pano A ➔ Pano B")


    print("\n--- CameraPoseEstimator (DepthAnything3) Estimated RT from Panorama A to B ---")
    print(Rt_ext_2_to_1_depthanything.cpu().numpy())
    if Rt_ext_2_to_1_depthanything is not None:
        estimator_mapanything.verify_poses_visually(Rt_ext_2_to_1_depthanything.cpu().numpy(), sequence_id=sequence_id, scale = 1, image_name=f'{panorama_a_name.split(".")[0]}_to_{panorama_b_name.split(".")[0]}_depthanything')
        estimator_mapanything.print_human_readable_pose(Rt_ext_2_to_1_depthanything, name="Pano A ➔ Pano B")

def compare_occlusion_masks(image_a_path, image_b_path, sequence_id, save_dir):
    """
    Compares the occlusion masks generated by DFRM and CameraPoseEstimator.
    """
    print(f"\n{'='*50}\nComparing Occlusion Masks...\n{'='*50}")
    config_file = "config.yml"
    args = get_easy_dict_from_yaml_file(config_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_mapanything = EasyDict(copy.deepcopy(args))
    cfg_mapanything['use_mapanything'] = True
    estimator_mapanything = CameraPoseEstimator(cfg_mapanything, device='cuda')

    cfg_da3 = EasyDict(copy.deepcopy(args))
    cfg_da3['use_mapanything'] = False
    estimator_da3 = CameraPoseEstimator(cfg_da3, device='cuda')

    save_dir = os.path.join(args['output_dir_ext'], sequence_id, 'occlusion_masks')
    # DFRM
    correspondence_extractor = CorrespondenceExtractor(matching_model=args.matching_model, use_magsac=args.use_magsac)
    torch.set_float32_matmul_precision('highest')
    batch, K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1 = estimate_dfrm_raw_images(image_a_path, image_b_path, cfg_mapanything, estimator_mapanything.depth_predictor, correspondence_extractor, device)
    estimator_mapanything.generate_occlusion_mask(image_a_path, image_b_path, sequence_id, save_dir, batch=batch, Rt_1_to_2_tensor=Rt_1_to_2, Rt_2_to_1_tensor=Rt_2_to_1, model_name="_dfrm")
    
    # MapAnything and DepthAnything3
    estimator_mapanything.generate_occlusion_mask(image_a_path, image_b_path, sequence_id, save_dir, batch=batch, model_name="_mapanything")
    estimator_da3.generate_occlusion_mask(image_a_path, image_b_path, sequence_id, save_dir, batch=batch, model_name="_depthanything3")


# # occlusion mask generation for a given panorama pair, not completely debugged
# if __name__ == "__main__":

#     config_file = "config.yml"
#     args = get_easy_dict_from_yaml_file(config_file)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     # panorama_a_name = args['panorama_a_name']
#     # panorama_b_name = args['panorama_b_name']
#     # panorama_a_path = os.path.join(args['data_path_ext'], args['sequence_id'], panorama_a_name)
#     # panorama_b_path = os.path.join(args['data_path_ext'], args['sequence_id'], panorama_b_name)
#     # save_dir = os.path.join(args['output_dir_ext'], args['sequence_id'], 'occlusion_masks')
#     # # estimator_mapanything = CameraPoseEstimator(args, device='cuda')
#     # # estimator_mapanything.generate_occlusion_mask(panorama_a_path, panorama_b_path, save_dir)
#     # compare_occlusion_masks(panorama_a_path, panorama_b_path, args['sequence_id'], save_dir)

#     panorama_pairs = [
#         ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
#         ('01_to_02_buildings_after.png', '01_to_02_buildings_before.png'),
#          ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
#     ]

#     sequence_ids = [
#         "2a0047d3-8cb0-47e9-ab51-2b59af8b0b5a",
#        "e2851a09-cc55-488a-a230-648e37feaf8b",
#         "f7c00cfc-b1c2-4acc-9986-79f9bbc5941d", 
#     ]

#     for seq_id , (panorama_a_name, panorama_b_name) in zip(sequence_ids, panorama_pairs):
#         print(f"\n\n{'#'*80}\nProcessing Sequence: {seq_id}, Panoramas: {panorama_a_name} -> {panorama_b_name}\n{'#'*80}\n")
#         panorama_a_path = os.path.join(args['data_path_ext'], seq_id, panorama_a_name)
#         panorama_b_path = os.path.join(args['data_path_ext'], seq_id, panorama_b_name)
#         save_dir = os.path.join(args['output_dir_ext'], seq_id, 'occlusion_masks')
#         compare_occlusion_masks(panorama_a_path, panorama_b_path, seq_id, save_dir)





# compare DFRM RT with CameraPoseEstimator RT on the same panorama pair
if __name__ == "__main__":
    
    # DFRM settings
    config_file = "config.yml"
    args = get_easy_dict_from_yaml_file(config_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    correspondence_extractor = CorrespondenceExtractor(matching_model=args.matching_model, use_magsac=args.use_magsac)
    depth_predictor = DAP_depth_estimation(args)

    cfg_mapanything = EasyDict(copy.deepcopy(args))
    cfg_mapanything['use_mapanything'] = True
    estimator_mapanything = CameraPoseEstimator(cfg_mapanything, device='cuda')

    cfg_da3 = EasyDict(copy.deepcopy(args))
    cfg_da3['use_mapanything'] = False
    estimator_da3 = CameraPoseEstimator(cfg_da3, device='cuda')

    # panorama_pairs = [
    #     ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
    #     ('01_to_02_buildings_after.png', '01_to_02_buildings_before.png'),
    #      ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
    # ]

    # sequence_ids = [
    #     "2a0047d3-8cb0-47e9-ab51-2b59af8b0b5a",
    #    "e2851a09-cc55-488a-a230-648e37feaf8b",
    #     "f7c00cfc-b1c2-4acc-9986-79f9bbc5941d", 
    # ]

     panorama_pairs = [
        ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
        ('01_to_02_buildings_after.png', '01_to_02_buildings_before.png'),
         ('01_to_03_buildings_after.png', '01_to_03_buildings_before.png'),
    ]

    sequence_ids = [
        "0b1aefa9-2a60-4ae7-a208-f6a934065086",
    #    "e2851a09-cc55-488a-a230-648e37feaf8b",
    #     "f7c00cfc-b1c2-4acc-9986-79f9bbc5941d", 
    ]

    for seq_id , (panorama_a_name, panorama_b_name) in zip(sequence_ids, panorama_pairs):
        print(f"\n\n{'#'*80}\nProcessing Sequence: {seq_id}, Panoramas: {panorama_a_name} -> {panorama_b_name}\n{'#'*80}\n")
        panorama_a_path = os.path.join(args['data_path_ext'], seq_id, panorama_a_name)
        panorama_b_path = os.path.join(args['data_path_ext'], seq_id, panorama_b_name)
        compare_RT_computed(panorama_a_path, panorama_b_path, seq_id, args, estimator_da3, estimator_mapanything, depth_predictor, correspondence_extractor, 'cuda')    


# run on of the methods to estimate the relative pose between two panoramas and visualize the results
# if __name__ == "__main__":
#     # Example usage
#     cfg = {
#         'face_size': 518,
#         'num_views': 8,  # (8 views = 45 degree steps)
#         'use_mapanything': True,
#         'mapanything_model_name': "facebook/map-anything",
#         'depthanything_model_name': "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
#         'translation_tolerance': 2,
#         'fov_degrees': 90.0,
#         'output_dir': 'results_extrinsic_estimation',
#         "data_path": "/mnt/stores/store-DAI/pocs/simany/results_pipeline/v1.2/data/",
#         "sequence_id": "2a0047d3-8cb0-47e9-ab51-2b59af8b0b5a",
#     }
#     print(f"[INFO] Starting Extrinsic Estimation with the following configuration: {cfg}")
#     print(f"[INFO] FOV: {cfg['fov_degrees']} degrees")
#     print(f"[INFO] Translation Tolerance: {cfg['translation_tolerance']} units")

#     estimator = CameraPoseEstimator(cfg, device='cuda')
    
#     panorama_a_name = '01_to_03_buildings_after.png'
#     panorama_b_name = '01_to_03_buildings_before.png'
#     save_results = True
#     os.makedirs(os.path.join(cfg['output_dir'], cfg['sequence_id'], 'cubemaps'), exist_ok=True)

#     panorama_A = cv2.imread(os.path.join(cfg['data_path'], cfg['sequence_id'], panorama_a_name))
#     panorama_B = cv2.imread(os.path.join(cfg['data_path'], cfg['sequence_id'], panorama_b_name))

#     print(f'[INFO] Loaded panorama A from with shape {panorama_A.shape}')
#     print(f'[INFO] Loaded panorama B from with shape {panorama_B.shape}')

#     Rt_1_to_2, Rt_2_to_1 = estimator.run(panorama_A, panorama_B, cfg['sequence_id'], save_results=True, output_dir=cfg['output_dir'], image_names=[panorama_a_name.split('.')[0], panorama_b_name.split('.')[0]])
    
#     if save_results:
#         output_dir = cfg['output_dir']
#         cv2.imwrite(os.path.join(output_dir, cfg['sequence_id'], 'cubemaps', panorama_a_name), panorama_A)
#         cv2.imwrite(os.path.join(output_dir, cfg['sequence_id'], 'cubemaps', panorama_b_name), panorama_B)

#         if Rt_1_to_2 is not None:
#             estimator.verify_poses_visually(Rt_1_to_2.cpu().numpy(), sequence_id=cfg['sequence_id'], scale = 1, image_name=f'{panorama_a_name.split(".")[0]}_to_{panorama_b_name.split(".")[0]}')
#             estimator.print_human_readable_pose(Rt_1_to_2, name="Pano A ➔ Pano B")
#     print("Estimated Rt from Panorama B to A:\n", Rt_2_to_1)
#     print("Estimated Rt from Panorama A to B:\n", Rt_1_to_2)