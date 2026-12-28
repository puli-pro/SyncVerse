"""
SyncVerse - Main Training Script

This script orchestrates the entire training and validation pipeline, including
data loading, model training, checkpointing, logging, and evaluation.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import argparse
import yaml

# Import project modules
from syncverse.config import FlexiSyncNetConfig
from syncverse.flexisyncnet import FlexiSyncNet
from syncverse.data.dataset import SyncVerseDataset
from syncverse.data.config import DataPipelineConfig
from syncverse.training.config import TrainingConfig
from syncverse.training.utils import set_seeds, init_weights, save_checkpoint, load_checkpoint, AverageMeter

def get_loss_functions():
    """Returns a dictionary of loss functions."""
    sync_loss_fn = nn.BCELoss()
    mel_recon_loss_fn = nn.L1Loss() # L1 is robust for spectrograms
    return {"sync": sync_loss_fn, "mel": mel_recon_loss_fn}

def train_one_epoch(model, dataloader, optimizer, scaler, losses, config: TrainingConfig, epoch: int, writer: SummaryWriter):
    model.train()
    loss_meters = {name: AverageMeter() for name in losses}
    total_loss_meter = AverageMeter()
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.epochs} [Train]")
    
    for i, batch in enumerate(progress_bar):
        audio_waveform = batch['audio_waveform'].to(config.device)
        video_frames = batch['video_frames'].to(config.device)
        gt_mel_spec = batch['mel_spec'].to(config.device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=config.use_mixed_precision):
            # We only need sync scores and mel spectrograms for training
            outputs = model(audio_waveform, video_frames, run_generation=False)
            
            # Sync Loss: Target is a tensor of 1s for correctly synced video
            sync_target = torch.ones_like(outputs['sync_scores'])
            loss_sync = losses['sync'](outputs['sync_scores'], sync_target)
            
            # Mel Reconstruction Loss
            pred_mel = outputs['generated_mel_spectrogram']
            # Align lengths before computing loss
            min_len = min(pred_mel.shape[1], gt_mel_spec.shape[2])
            loss_mel = losses['mel'](
                pred_mel[:, :min_len, :],
                gt_mel_spec.transpose(1, 2)[:, :min_len, :]
            )

            # Weighted total loss (hyperparameter to tune)
            total_loss = config.loss_weights.sync * loss_sync + config.loss_weights.mel * loss_mel

        scaler.scale(total_loss).backward()
        if config.gradient_clip_val > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_val)
        scaler.step(optimizer)
        scaler.update()

        # Update and log losses
        loss_meters['sync'].update(loss_sync.item(), audio_waveform.size(0))
        loss_meters['mel'].update(loss_mel.item(), audio_waveform.size(0))
        total_loss_meter.update(total_loss.item(), audio_waveform.size(0))
        
        progress_bar.set_postfix({
            "Loss": f"{total_loss_meter.avg:.4f}",
            "Sync": f"{loss_meters['sync'].avg:.4f}",
            "Mel": f"{loss_meters['mel'].avg:.4f}"
        })

        if i % config.log_interval == 0:
            step = epoch * len(dataloader) + i
            writer.add_scalar("Train/Total_Loss_batch", total_loss.item(), step)
            writer.add_scalar("Train/Sync_Loss_batch", loss_sync.item(), step)
            writer.add_scalar("Train/Mel_Loss_batch", loss_mel.item(), step)

    return total_loss_meter.avg

def validate(model, dataloader, losses, config: TrainingConfig, epoch: int):
    model.eval()
    total_loss_meter = AverageMeter()
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.epochs} [Val]")
    
    with torch.no_grad():
        for batch in progress_bar:
            audio_waveform = batch['audio_waveform'].to(config.device)
            video_frames = batch['video_frames'].to(config.device)
            gt_mel_spec = batch['mel_spec'].to(config.device)

            with torch.cuda.amp.autocast(enabled=config.use_mixed_precision):
                outputs = model(audio_waveform, video_frames, run_generation=False)
                
                sync_target = torch.ones_like(outputs['sync_scores'])
                loss_sync = losses['sync'](outputs['sync_scores'], sync_target)
                
                pred_mel = outputs['generated_mel_spectrogram']
                min_len = min(pred_mel.shape[1], gt_mel_spec.shape[2])
                loss_mel = losses['mel'](
                    pred_mel[:, :min_len, :],
                    gt_mel_spec.transpose(1, 2)[:, :min_len, :]
                )
                total_loss = config.loss_weights.sync * loss_sync + config.loss_weights.mel * loss_mel

            total_loss_meter.update(total_loss.item(), audio_waveform.size(0))

    print(f"\nValidation Results - Epoch {epoch+1}: Total Loss: {total_loss_meter.avg:.4f}")
    return total_loss_meter.avg

def main(args):
    # Load config from YAML
    with open(args.config_path, 'r') as f:
        yaml_config = yaml.safe_load(f)
    train_cfg = TrainingConfig.from_dict(yaml_config) # Assumes a from_dict method

    set_seeds(train_cfg.seed)
    writer = SummaryWriter(log_dir=os.path.join(train_cfg.log_dir, train_cfg.run_name))
    device = torch.device(train_cfg.device)

    # DataLoaders
    data_pipeline_cfg = DataPipelineConfig() # Use default or load from another config
    train_dataset = SyncVerseDataset(root=train_cfg.data.data_root, split='train', config=data_pipeline_cfg)
    val_dataset = SyncVerseDataset(root=train_cfg.data.data_root, split='val', config=data_pipeline_cfg)
    
    train_loader = DataLoader(train_dataset, batch_size=train_cfg.data.batch_size, shuffle=True, 
                              num_workers=train_cfg.data.num_workers, collate_fn=train_dataset.collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg.data.batch_size, shuffle=False,
                            num_workers=train_cfg.data.num_workers, collate_fn=val_dataset.collate_fn, pin_memory=True)

    # Model, Optimizer, Scheduler, Losses
    model_cfg = FlexiSyncNetConfig() # Use default or load from config
    model = FlexiSyncNet(model_cfg).to(device)
    model.apply(init_weights)

    optimizer = optim.Adam(model.parameters(), lr=train_cfg.optimizer.learning_rate, 
                           weight_decay=train_cfg.optimizer.weight_decay)
    
    if train_cfg.optimizer.scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs, eta_min=train_cfg.optimizer.eta_min)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=train_cfg.optimizer.plateau_factor, patience=train_cfg.optimizer.plateau_patience)
    
    scaler = torch.cuda.amp.GradScaler(enabled=train_cfg.use_mixed_precision)
    losses = get_loss_functions()

    # Checkpoint Resuming
    start_epoch = 0
    best_val_loss = float('inf')
    if train_cfg.resume_from_checkpoint:
        start_epoch, best_val_loss = load_checkpoint(train_cfg.resume_from_checkpoint, model, optimizer, scheduler)

    # Main Training Loop
    epochs_since_improvement = 0
    for epoch in range(start_epoch, train_cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, losses, train_cfg, epoch, writer)
        val_loss = validate(model, val_loader, losses, train_cfg, epoch)

        writer.add_scalar("Val/Total_Loss", val_loss, epoch)
        writer.add_scalar("Train/Total_Loss_epoch", train_loss, epoch)
        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]['lr'], epoch)
        
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Checkpointing & Early Stopping
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
        
        save_checkpoint({
            'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
        }, is_best, train_cfg.checkpoint_dir)

        if epochs_since_improvement >= train_cfg.early_stopping_patience:
            print(f"Early stopping triggered after {train_cfg.early_stopping_patience} epochs.")
            break

    writer.close()
    print("--- Training finished successfully! ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train SyncVerse Model")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the training configuration YAML file.")
    args = parser.parse_args()
    main(args)
