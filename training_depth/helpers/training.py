import torch
import matplotlib.pyplot as plt
from helpers.depth_utils import INPUT_SIZE

def plot_metrics(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', marker='o', markersize=4)
    if val_losses and any(v is not None for v in val_losses):
        val_epochs = [i+1 for i, v in enumerate(val_losses) if v is not None]
        val_vals = [v for v in val_losses if v is not None]
        plt.plot(val_epochs, val_vals, label='Val Loss', color='red', marker='s', markersize=5)
        
    plt.title('Training and Validation Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (SILog + 0.1 * L1)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def _save_checkpoint(model, optimizer, epoch, val_loss, args, path, history_train_loss=None, history_val_loss=None):
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss":        val_loss,
        "encoder":              args.encoder,
        "max_depth":            args.max_depth,
        "input_size":           INPUT_SIZE,
        "history_train_loss":   history_train_loss,
        "history_val_loss":     history_val_loss,
    }, str(path))
    print(f"           ╰─ saved → {path.name}")
