import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import yaml
from easydict import EasyDict
import lightning.pytorch as pl
from training.pl_model import PLModel
from training.dataset import ChangeDetectionDataset, change_detection_collate_fn, preprocess_dataset
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from training.callbacks import (
    ImagePredictionLogger,
    PrintEpochMetricsCallback,
    SanityCheckCallback,
)
from cyws360.correspondence_extractor import CorrespondenceExtractor
from unidepth.models import UniDepthV2
from cyws360.registeration_module import FeatureRegisterationModule, estimate_Rt_using_points_panorama
from cyws360.model import build_model, FeatureBackbone
import torchvision.utils as vutils
import os
import torch
torch.set_float32_matmul_precision('medium')
from DAP.test.infer import load_model as DAP_load_model
from lightning.pytorch.strategies import DDPStrategy
from datetime import datetime
import json
from lightning.pytorch.loggers import MLFlowLogger
import mlflow

def print_config(configs):
    print("Current Configurations:")
    for key, value in configs.items():
        print(f"  {key}: {value}")

def build_loaders(configs):
    data_path = configs.data_path
    pipeline_poses_dir = configs.pipeline_poses_dir
    city_splits_file = configs.city_splits_file
    
    # read city splits from city_splits.json
    with open(city_splits_file, "r") as f:
        city_splits = json.load(f)
    

    train_dataset = ChangeDetectionDataset(
        data_path=data_path,
        pipeline_poses_dir=pipeline_poses_dir,
        split_cities=city_splits.get('train'),
        input_size=tuple(configs.input_size),
    )
    val_dataset = ChangeDetectionDataset(
        data_path=data_path,
        pipeline_poses_dir=pipeline_poses_dir,
        split_cities=city_splits.get('val'),
        input_size=tuple(configs.input_size),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=configs.batch_size,
        shuffle=True,
        num_workers=configs.num_dataloader_workers,
        pin_memory=False,
        collate_fn=change_detection_collate_fn,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs.batch_size,
        shuffle=False,
        num_workers=configs.num_dataloader_workers,
        pin_memory=False,
        collate_fn=change_detection_collate_fn,
        persistent_workers=False,
    )
    return train_loader, val_loader

def train():
    
    config_file = "config.yml"
    configs = get_easy_dict_from_yaml_file(config_file)
    print_config(configs)

    pl.seed_everything(configs.seed)

    train_loader, val_loader = build_loaders(configs)

    model = PLModel(
        configs, 
        intraclasse=configs.intraclasse, 
        load_weights_from=configs.load_weights_from)

    # Paste MLflow Run ID here to append to the exact same graphs
    # If set to None, MLflow will create a brand new run.
    PREVIOUS_RUN_ID = configs.mlflow_previous_run_id 
    if PREVIOUS_RUN_ID:    
        print(f"[INFO] Continuing training from previous MLflow run: {PREVIOUS_RUN_ID}")
        mlf_logger = MLFlowLogger(
            experiment_name="Change_Detection_Experiment",
            tracking_uri="file:/mnt/common/hdd/home/SImany/panoramax-innovation/mlruns",
            log_model="all",
            run_id=PREVIOUS_RUN_ID # Appends data to existing run if provided
        )
    else:
        mlf_logger = MLFlowLogger(
            experiment_name="Change_Detection_Experiment",
            tracking_uri="file:/mnt/common/hdd/home/SImany/panoramax-innovation/mlruns",
            log_model="all"
        )

    callbacks = [
        ModelCheckpoint(
            dirpath=f"{configs.output_dir}/checkpoints",
            filename="epoch{epoch:02d}-val_mAP{val_mAP:.3f}",
            monitor="val_mAP",
            mode="max",
            save_top_k=3,
            save_last=True,
            verbose=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        ModelCheckpoint(
            dirpath=f"{configs.output_dir}/checkpoints",
            filename="epoch{epoch:02d}-val_loss{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            verbose=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        ImagePredictionLogger(output_dir=configs.output_dir),
        PrintEpochMetricsCallback(),
        # SanityCheckCallback(output_dir=configs.output_dir),
    ]

    trainer = pl.Trainer(
        max_epochs=configs.epochs,
        accelerator='gpu',
        devices=configs.devices,
        num_nodes=configs.num_nodes,
        precision="bf16-mixed",
        callbacks=callbacks,
        logger=mlf_logger,
        log_every_n_steps=5,
        gradient_clip_val=1.0, # Helps catch NaNs early
        num_sanity_val_steps=0,
        # val_check_interval=0.5,
        limit_train_batches=configs.limit_train_batches,
        limit_val_batches=configs.limit_val_batches,
        benchmark=True,
        strategy=DDPStrategy(find_unused_parameters=True),
    )

    # Find the checkpoint to resume from (set checkpoint_last_name in config to control this)
    last_checkpoint_path = f"{configs.output_dir}/checkpoints/{configs.checkpoint_last_name}.ckpt"
    resume_path = last_checkpoint_path if os.path.exists(last_checkpoint_path) else None

    # Log hyperparams only if it's a new run
    if not PREVIOUS_RUN_ID:
        mlf_logger.log_hyperparams(configs)

    if resume_path:
        print(f"\n[INFO] Resuming training automatically from: {resume_path}")
    else:
        print("\n[INFO] No previous checkpoint found. Starting fresh training.")

    print("Starting training at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    # Pass the ckpt_path into trainer.fit() wrapped in a robust error handler
    try:
        if resume_path:
            print(f"[INFO] Resuming training from checkpoint: {resume_path}")
            trainer.fit(model, train_loader, val_loader, ckpt_path=resume_path)
        else:
            trainer.fit(model, train_loader, val_loader)
    except Exception as e:
        print(f"\n[ERROR] Training crashed with error: {e}")
        # Force MLflow to mark the run as FAILED to prevent zombie runs
        if mlf_logger.run_id:
            mlf_logger.experiment.set_terminated(mlf_logger.run_id, status="FAILED")
        raise e
    except KeyboardInterrupt:
        print(f"\n[WARNING] Training manually interrupted by user.")
        # Force MLflow to mark the run as KILLED
        if mlf_logger.run_id:
            mlf_logger.experiment.set_terminated(mlf_logger.run_id, status="KILLED")
    finally:
        # Catch-all to ensure the run closes successfully if it naturally finishes
        if mlf_logger.run_id:
            run = mlf_logger.experiment.get_run(mlf_logger.run_id)
            if run.info.status == "RUNNING":
                mlf_logger.experiment.set_terminated(mlf_logger.run_id, status="FINISHED")




def test(checkpoint_path):
    config_file = "config.yml"
    configs = get_easy_dict_from_yaml_file(config_file)
    pl.seed_everything(configs.seed)
    data_path = configs.data_path
    pipeline_poses_dir = configs.pipeline_poses_dir
    city_splits_file = configs.city_splits_file
    # read city splits from city_splits.json
    with open(city_splits_file, "r") as f:
        city_splits = json.load(f)

    test_dataset = ChangeDetectionDataset(
        data_path=data_path,
        pipeline_poses_dir=pipeline_poses_dir,
        split_cities=city_splits.get('test'),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=configs.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=change_detection_collate_fn,
    )

    # !! Change weights loading path
    model = PLModel(configs, intraclasse=configs.intraclasse, load_weights_from=configs.load_weights_from)

    callbacks = [ ImagePredictionLogger(output_dir=configs.output_dir),
            DepthAndWarpDebugCallback(output_dir=configs.output_dir, log_freq_epochs=1)]
            
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=configs.devices,
        callbacks=callbacks,
    )
    print(f"Testing from checkpoint: {checkpoint_path}")
    trainer.test(model=model, dataloaders=test_loader, ckpt_path=checkpoint_path)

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
    

def prepare_data():
    config_file = "config.yml"
    configs = get_easy_dict_from_yaml_file(config_file)
    pl.seed_everything(configs.seed)
    print_config(configs)    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extraction_model = build_model(configs)   
    feature_backbone = FeatureBackbone(configs, feature_extraction_model) 
    feature_backbone = feature_backbone.to(device)
    feature_backbone.eval()


    print(f"[INFO] Preparing data with matching model: {configs.matching_model} and depth model: {configs.depth_model}...")
    correspondence_extractor = CorrespondenceExtractor(matching_model=configs.matching_model, use_magsac=configs.use_magsac)
    if configs.depth_model == "unidepth":
        depth_predictor = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14")
    elif configs.depth_model == "dap":
        depth_predictor = DAP_depth_estimation(configs)

    # preprocess_dataset(configs=configs, correspondence_extractor=correspondence_extractor, depth_predictor=depth_predictor, feature_backbone=feature_backbone, split="train", save_mask_depth_correspondences=False)  
    # preprocess_dataset(configs=configs, correspondence_extractor=correspondence_extractor, depth_predictor=depth_predictor, feature_backbone=feature_backbone, split="val", save_mask_depth_correspondences=True)     
    preprocess_dataset(configs=configs, correspondence_extractor=correspondence_extractor, depth_predictor=depth_predictor, feature_backbone=feature_backbone, split="test", save_mask_depth_correspondences=False)


def test_dfrm(pt_file_path, save_name=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    config_file = "config.yml"
    args = get_easy_dict_from_yaml_file(config_file)

    print("[INFO] Initializing DFRM module...")
    dfrm_module = FeatureRegisterationModule(args, intraclasse=False).to(device)

    if not os.path.exists(pt_file_path):
        raise FileNotFoundError(f"Could not find {pt_file_path}. Did you run preprocessing?")
        
    item = torch.load(pt_file_path, map_location=device)
    # Manually format the single item into a PyTorch "Batch" of size 1
    batch = {}
    for k, v in item.items():
        if torch.is_tensor(v):
            batch[k] = v.unsqueeze(0).to(device) # Add batch dimension [1, C, H, W]
        elif isinstance(v, (int, float)):
            batch[k] = torch.tensor([v], dtype=torch.float32).to(device)
        else:
            batch[k] = [v] # Keep strings, None types, and lists inside a list

    print("[INFO] Estimating Transformation Matrix (Rt)...")
    K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1 = estimate_Rt_using_points_panorama(
        batch["points1"],
        batch["points2"],
        batch["depth1"],
        batch["depth2"],
    )
    
    print(f"[DEBUG] Rt 1_to_2 Matrix:\n{Rt_1_to_2[0].cpu().numpy()}")

    dfrm_module.warp_and_save_images(batch, K_inv_1, K_inv_2, Rt_1_to_2, Rt_2_to_1, save_name=save_name)

    print(f"\n[SUCCESS] Check the '{args.output_dir}/debug_warped_images' folder!")
    

if __name__ == "__main__":

    # prepare_data()
    train()

    # config_file = "config.yml"
    # args = get_easy_dict_from_yaml_file(config_file)
    # for idx in range(25):
    #     pair = f"pair_{idx:05d}"
    #     save_name = f"{pair}_{args.depth_model}_{args.matching_model}"
    
    #     if args.depth_model == "dap" and args.matching_model == "romav2":
    #         file_name = f"/mnt/common/hdd/home/SImany/panoramax-innovation/training_artifacts_models/precomputed/test/{pair}.pt"
    #     else:
    #         file_name = f"/mnt/common/hdd/home/SImany/panoramax-innovation/training_artifacts_models/precomputed/test/{pair}_{args.depth_model}_{args.matching_model}.pt" 
    #     test_dfrm(file_name, save_name=save_name)
