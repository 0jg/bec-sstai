import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.stats import norm
import glob
from model import BECNet
from cmcrameri import cm
from matplotlib.colors import TwoSlopeNorm

# Style settings from plotting.ipynb
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath, amssymb, stix}",
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 13,
    'axes.labelsize': 15,
    'axes.titlesize': 15,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'figure.titlesize': 16,
    'axes.formatter.limits': [-5, 5],
})

color_mu = '#ff006e'
color_t = '#fb5607'

def plot_loss_curves(train_losses: list, val_losses: list, save_path: str = None, title: str = None):
    """
    Plot training and validation loss curves for bec-sstai.
    """
    plt.figure(figsize=(6, 4))
    plt.semilogy(train_losses, label='Train Loss')
    plt.semilogy(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    if title:
        plt.title(title)
    plt.legend()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.close('all')


def plot_error_histograms(actual: np.ndarray, predicted: np.ndarray, save_path: str = None, variable_names: tuple = ('Chemical Potential', 'Temperature')):
    """
    Plot error histograms for predicted vs. actual values for bec-sstai.
    """
    errors = predicted - actual
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for i, var in enumerate(variable_names):
        err = errors[:, i]
        mean, std = norm.fit(err)
        axs[i].hist(err, bins=30, color='k', alpha=0.6, density=True)
        x = np.linspace(err.min(), err.max(), 100)
        axs[i].plot(x, norm.pdf(x, mean, std), 'r--')
        axs[i].set_title(f'{var} Errors\nMean: {mean:.2f}, Std: {std:.2f}')
        axs[i].set_xlabel('Prediction Error')
        axs[i].set_ylabel('Density')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.close('all')


def plot_feature_maps_with_colorbar(feature_maps: torch.Tensor, layer_name: str, save_dir: str, batch_index: int = 0):
    """
    Visualize and save feature maps for a given layer for bec-sstai.
    """
    os.makedirs(save_dir, exist_ok=True)
    n_maps = feature_maps.size(1)
    grid_size = int(np.ceil(np.sqrt(n_maps)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 2, grid_size * 2))
    axes_flat = axes.flatten()
    for i in range(n_maps):
        ax = axes_flat[i]
        im = ax.imshow(feature_maps[batch_index, i].cpu().detach().numpy(), cmap='magma')
        ax.axis('off')
        plt.colorbar(im, ax=ax, orientation='horizontal', fraction=0.046, pad=0.05)
    for i in range(n_maps, len(axes_flat)):
        axes_flat[i].axis('off')
    plt.tight_layout()
    plt.suptitle(f"{layer_name} Feature Maps")
    plt.savefig(os.path.join(save_dir, f"{layer_name}_feature_maps.png"))
    plt.close('all')
    # Save feature maps as tensor
    torch.save(feature_maps.cpu().detach(), os.path.join(save_dir, f"{layer_name}_feature_maps.pt"))
    # Optionally, save as compressed npz for large arrays:
    # np.savez_compressed(os.path.join(save_dir, f"{layer_name}_feature_maps.npz"), feature_maps=feature_maps.cpu().detach().numpy())


def plot_feature_progression(feature_maps_dict: dict, feature_index: int = 7, center_size: int = 32, save_path: str = None):
    """
    Visualize the progression of a feature map through network stages for bec-sstai.
    feature_maps_dict: dict with keys ['input', 'conv1_pre_activation', 'conv1', 'pool1']
    """
    plt.ioff()
    import matplotlib.patches as patches
    fig = plt.figure(figsize=(6.5, 14))
    gs = plt.GridSpec(4, 3, width_ratios=[0.05, 1, 0.618], hspace=0.1, wspace=0.1)
    stages = [
        ('input', r'\rho', False),
        ('conv1_pre_activation', r'\zeta^1', True),
        ('conv1', r'\xi^1', False),
        ('pool1', r'\Xi^1', False)
    ]
    for idx, (stage_name, symbol, use_diverging) in enumerate(stages):
        feature_map = feature_maps_dict[stage_name]
        feature_map = np.array(feature_map)
        feature_map = np.squeeze(feature_map)
        if feature_map.ndim == 4:
            feature_map = feature_map[0]
        if feature_map.ndim == 3:
            if stage_name == 'input':
                feature_map = feature_map[0]
            else:
                feature_map = feature_map[feature_index]
        current_center_size = center_size // 2 if stage_name == 'pool1' else center_size
        h, w = feature_map.shape
        center_h = h // 2
        center_w = w // 2
        start_h = center_h - current_center_size // 2
        start_w = center_w - current_center_size // 2
        cropped = feature_map[start_h:start_h+current_center_size, start_w:start_w+current_center_size]
        label = chr(ord('a') + idx) + ')'
        ax_full = fig.add_subplot(gs[idx, 1])
        ax_full.text(0.05, 0.95, label, transform=ax_full.transAxes, fontsize=16, va='top', ha='left', color='white')
        if use_diverging:
            vmax = np.max(np.abs(feature_map))
            vmin = -vmax
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
            im_full = ax_full.imshow(feature_map, cmap=cm.berlin, norm=norm, interpolation='nearest')
        else:
            vmin, vmax = np.min(feature_map), np.max(feature_map)
            if vmin > 0:
                vmin = 0
            elif vmax < 0:
                vmax = 0
            im_full = ax_full.imshow(feature_map, cmap='magma', vmin=vmin, vmax=vmax, interpolation='nearest')
        ax_zoom = fig.add_subplot(gs[idx, 2])
        if use_diverging:
            im_zoom = ax_zoom.imshow(cropped, cmap=cm.berlin, norm=norm, interpolation='nearest')
        else:
            im_zoom = ax_zoom.imshow(cropped, cmap='magma', vmin=vmin, vmax=vmax, interpolation='nearest')
        ax_zoom.set_aspect('equal', adjustable='box')
        ax_zoom.set_xticks(np.arange(-0.5, current_center_size, 1))
        ax_zoom.set_yticks(np.arange(-0.5, current_center_size, 1))
        ax_zoom.grid(True, color='white', linewidth=0.5, alpha=0.3)
        start_h_adjusted = start_h - current_center_size//2 if stage_name == 'pool1' else start_h
        start_w_adjusted = start_w - current_center_size//2 if stage_name == 'pool1' else start_w
        box_size = current_center_size*2-1 if stage_name == 'pool1' else current_center_size-1
        full_bbox = ax_full.get_position()
        zoom_bbox = ax_zoom.get_position()
        box_right = ax_full.transData.transform([start_w_adjusted + box_size, 0])[0]
        box_right = fig.transFigure.inverted().transform([box_right, 0])[0]
        box_top = ax_full.transData.transform([0, start_h_adjusted])[1]
        box_top = fig.transFigure.inverted().transform([0, box_top])[1]
        box_bottom = ax_full.transData.transform([0, start_h_adjusted + box_size])[1]
        box_bottom = fig.transFigure.inverted().transform([0, box_bottom])[1]
        trap_coords = np.array([
            [box_right, box_top],
            [box_right, box_bottom],
            [zoom_bbox.x0, zoom_bbox.y0],
            [zoom_bbox.x0, zoom_bbox.y1]
        ])
        trapezoid = patches.Polygon(trap_coords, transform=fig.transFigure,
                                  facecolor='#000', alpha=0.5, edgecolor='none')
        fig.add_artist(trapezoid)
        rect = patches.Rectangle((start_w_adjusted-0.5, start_h_adjusted-0.5), 
                               box_size, box_size,
                               linewidth=1.5, edgecolor='#000', facecolor='none',
                               linestyle='-')
        ax_full.add_patch(rect)
        ax_cbar = fig.add_subplot(gs[idx, 0])
        cbar = plt.colorbar(im_full, cax=ax_cbar, orientation='vertical')
        cbar.set_label(f'${symbol}$ [$\mu$m$^{{-2}}$]', fontsize=14)
        cbar.ax.tick_params(labelsize=14)
        cbar.ax.yaxis.set_ticks_position('left')
        cbar.ax.yaxis.set_label_position('left')
        if vmin <= 0 <= vmax:
            current_ticks = list(cbar.get_ticks())
            if 0 not in current_ticks:
                current_ticks.append(0)
                current_ticks.sort()
                cbar.set_ticks(current_ticks)
        ax_full.axis('off')
        ax_zoom.tick_params(axis='both', which='both', length=0)
        ax_zoom.xaxis.set_ticklabels([])
        ax_zoom.yaxis.set_ticklabels([])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()

# --- Loss curves for multiple batch sizes ---
def plot_multi_batch_loss_curves(batch_sizes, train_losses_dict, val_losses_dict, save_path=None):
    colors = ['#7638fa', '#ff006a', '#ff7900', '#ffd600']
    fig, axes = plt.subplots(2, 1, dpi=600, figsize=(5, 6), sharex=True, sharey=False)
    fig.subplots_adjust(hspace=0)
    for i, batch_size in enumerate(batch_sizes):
        train_losses = train_losses_dict[batch_size]
        val_losses = val_losses_dict[batch_size]
        axes[0].semilogy(train_losses, label=f'Batch Size {batch_size}', color=colors[i])
        axes[0].set_ylabel('Training Loss')
        axes[0].legend(frameon=False)
        axes[1].semilogy(val_losses, label=f'Batch Size {batch_size}', color=colors[i])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Validation Loss')
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.close('all')

# --- Error histograms for multiple batch sizes ---
def plot_multi_batch_error_histograms(batch_sizes, actuals, predicteds, save_path=None):
    from scipy.stats import norm
    fig, axs = plt.subplots(len(batch_sizes), 2, figsize=(6, len(batch_sizes)*2.5), dpi=300, sharex='col', sharey='row')
    fig.subplots_adjust(hspace=0, wspace=0)
    global_min_error, global_max_error = float('inf'), float('-inf')
    global_max_density = 0
    # Precompute global min/max for axis
    for batch_size in batch_sizes:
        actual, predicted = actuals[batch_size], predicteds[batch_size]
        errors_mu = predicted[:,0] - actual[:,0]
        errors_T = predicted[:,1] - actual[:,1]
        global_min_error = min(global_min_error, np.min(errors_mu), np.min(errors_T))
        global_max_error = max(global_max_error, np.max(errors_mu), np.max(errors_T))
        hist_mu, _ = np.histogram(errors_mu, bins=30, density=True)
        hist_T, _ = np.histogram(errors_T, bins=30, density=True)
        global_max_density = max(global_max_density, np.max(hist_mu), np.max(hist_T))
    for i, batch_size in enumerate(batch_sizes):
        actual, predicted = actuals[batch_size], predicteds[batch_size]
        errors_mu = predicted[:,0] - actual[:,0]
        errors_T = predicted[:,1] - actual[:,1]
        error_range = np.linspace(global_min_error, global_max_error, 400)
        for j, errors in enumerate([errors_mu, errors_T]):
            mean_error, std_error = norm.fit(errors)
            pdf = norm.pdf(error_range, mean_error, std_error)
            axs[i, j].hist(errors, bins=30, color='k', alpha=0.3, density=True, label=f'Batch {batch_size}')
            axs[i, j].plot(error_range, pdf, linestyle='-', color=color_mu if j == 0 else color_t)
            axs[i, j].annotate(f'Mean: {mean_error:.2f}\nStd: {std_error:.2f}',
                               xy=(0.96, 0.95), xycoords='axes fraction', 
                               verticalalignment='top', horizontalalignment='right')
    for ax in axs.flatten():
        ax.set_xlim(global_min_error, global_max_error)
        ax.set_ylim(0, global_max_density)
    for ax in axs[:, 0]:
        ax.set_ylabel("Density")
    axs[-1, 0].set_xlabel("Absolute Error")
    axs[-1, 1].set_xlabel("Absolute Error")
    for ax, batch_size in zip(axs[:, 0], batch_sizes):
        ax.text(-0.35, 0.5, f'Batch Size {batch_size}', va='center', ha='center', 
                rotation=90, transform=ax.transAxes, 
                bbox=dict(boxstyle="round", facecolor='#000', pad=0.5, edgecolor='#000', alpha=0.1))
    fig.text(0.375, 0.91, r'Chemical Potential, $\mu$', ha='center', color=color_mu, 
             bbox=dict(boxstyle="round", facecolor=color_mu, pad=0.5, edgecolor=color_mu, alpha=0.1))
    fig.text(0.785, 0.91, r'Temperature, $T$', ha='center', color=color_t, 
             bbox=dict(boxstyle="round", facecolor=color_t, pad=0.5, edgecolor=color_t, alpha=0.1))
    plt.tight_layout(rect=[0, 0.03, 1, 0.9])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.close('all')

# --- Feature map grid with colorbars and LaTeX labels ---
def plot_feature_maps_with_colorbar(file_path, layer_name, batch_size, save_dir):
    feature_maps = torch.load(file_path)
    n_maps = feature_maps.size(1)
    if n_maps == 16:
        superscript = "1"
    elif n_maps == 32:
        superscript = "2"
    elif n_maps == 64:
        superscript = "3"
    else:
        superscript = ""
    n_cols = int(np.ceil(np.sqrt(n_maps / 1)))
    n_rows = int(np.ceil(n_maps / n_cols))
    wspace = -0.6 - (n_maps/600)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2), gridspec_kw={'hspace': 0.7, 'wspace': wspace})
    if n_maps == 1:
        axes = np.array([[axes]])
    elif len(axes.shape) == 1:
        axes = np.expand_dims(axes, axis=0 if n_rows == 1 else 1)
    axes_flat = axes.flatten()
    for i in range(n_maps):
        ax = axes_flat[i]
        im = ax.imshow(feature_maps[0, i].cpu().detach().numpy(), cmap='magma')
        ax.axis('off')
        subscript = f"{i+1}"
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', fraction=0.046, pad=0.05)
        cbar_label = rf'$\Xi_{{{subscript}}}^{{{superscript}}}(x,y)\, [\mu \mathrm{{m}}^{{-2}}]$'
        cbar.set_label(cbar_label, rotation=0, labelpad=2, fontsize=9)
    for i in range(n_maps, len(axes_flat)):
        axes_flat[i].set_visible(False)
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'feature_maps_{layer_name}_bs={batch_size}.pdf'), bbox_inches='tight')
    plt.close('all')

# --- Feature progression plot with zoom and colorbars ---
def plot_feature_progression(feature_maps_dict, feature_index=7, center_size=32, save_path=None):
    import matplotlib.patches as patches
    from matplotlib.colors import TwoSlopeNorm
    fig = plt.figure(figsize=(6.5, 14))
    gs = plt.GridSpec(4, 3, width_ratios=[0.05, 1, 0.618], hspace=0.1, wspace=0.1)
    stages = [
        ('input', r'\rho', False),
        ('conv1_pre_activation', r'\zeta^1', True),
        ('conv1', r'\xi^1', False),
        ('pool1', r'\Xi^1', False)
    ]
    for idx, (stage_name, symbol, use_diverging) in enumerate(stages):
        feature_map = np.array(feature_maps_dict[stage_name])
        feature_map = np.squeeze(feature_map)
        if feature_map.ndim == 4:
            feature_map = feature_map[0]
        if feature_map.ndim == 3:
            if stage_name == 'input':
                feature_map = feature_map[0]
            else:
                feature_map = feature_map[feature_index]
        current_center_size = center_size // 2 if stage_name == 'pool1' else center_size
        h, w = feature_map.shape
        center_h = h // 2
        center_w = w // 2
        start_h = center_h - current_center_size // 2
        start_w = center_w - current_center_size // 2
        cropped = feature_map[start_h:start_h+current_center_size, start_w:start_w+current_center_size]
        label = chr(ord('a') + idx) + ')'
        ax_full = fig.add_subplot(gs[idx, 1])
        ax_full.text(0.05, 0.95, label, transform=ax_full.transAxes, fontsize=16, va='top', ha='left', color='white')
        if use_diverging:
            vmax = np.max(np.abs(feature_map))
            vmin = -vmax
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
            im_full = ax_full.imshow(feature_map, cmap=cm.berlin, norm=norm, interpolation='nearest')
        else:
            vmin, vmax = np.min(feature_map), np.max(feature_map)
            if vmin > 0:
                vmin = 0
            elif vmax < 0:
                vmax = 0
            im_full = ax_full.imshow(feature_map, cmap='magma', vmin=vmin, vmax=vmax, interpolation='nearest')
        ax_zoom = fig.add_subplot(gs[idx, 2])
        if use_diverging:
            im_zoom = ax_zoom.imshow(cropped, cmap=cm.berlin, norm=norm, interpolation='nearest')
        else:
            im_zoom = ax_zoom.imshow(cropped, cmap='magma', vmin=vmin, vmax=vmax, interpolation='nearest')
        ax_zoom.set_aspect('equal', adjustable='box')
        ax_zoom.set_xticks(np.arange(-0.5, current_center_size, 1))
        ax_zoom.set_yticks(np.arange(-0.5, current_center_size, 1))
        ax_zoom.grid(True, color='white', linewidth=0.5, alpha=0.3)
        start_h_adjusted = start_h - current_center_size//2 if stage_name == 'pool1' else start_h
        start_w_adjusted = start_w - current_center_size//2 if stage_name == 'pool1' else start_w
        box_size = current_center_size*2-1 if stage_name == 'pool1' else current_center_size-1
        full_bbox = ax_full.get_position()
        zoom_bbox = ax_zoom.get_position()
        box_right = ax_full.transData.transform([start_w_adjusted + box_size, 0])[0]
        box_right = fig.transFigure.inverted().transform([box_right, 0])[0]
        box_top = ax_full.transData.transform([0, start_h_adjusted])[1]
        box_top = fig.transFigure.inverted().transform([0, box_top])[1]
        box_bottom = ax_full.transData.transform([0, start_h_adjusted + box_size])[1]
        box_bottom = fig.transFigure.inverted().transform([0, box_bottom])[1]
        trap_coords = np.array([
            [box_right, box_top],
            [box_right, box_bottom],
            [zoom_bbox.x0, zoom_bbox.y0],
            [zoom_bbox.x0, zoom_bbox.y1]
        ])
        trapezoid = patches.Polygon(trap_coords, transform=fig.transFigure,
                                  facecolor='#000', alpha=0.5, edgecolor='none')
        fig.add_artist(trapezoid)
        rect = patches.Rectangle((start_w_adjusted-0.5, start_h_adjusted-0.5), 
                               box_size, box_size,
                               linewidth=1.5, edgecolor='#000', facecolor='none',
                               linestyle='-')
        ax_full.add_patch(rect)
        ax_cbar = fig.add_subplot(gs[idx, 0])
        cbar = plt.colorbar(im_full, cax=ax_cbar, orientation='vertical')
        cbar.set_label(f'${symbol}$ [$\mu$m$^{{-2}}$]', fontsize=14)
        cbar.ax.tick_params(labelsize=14)
        cbar.ax.yaxis.set_ticks_position('left')
        cbar.ax.yaxis.set_label_position('left')
        if vmin <= 0 <= vmax:
            current_ticks = list(cbar.get_ticks())
            if 0 not in current_ticks:
                current_ticks.append(0)
                current_ticks.sort()
                cbar.set_ticks(current_ticks)
        ax_full.axis('off')
        ax_zoom.tick_params(axis='both', which='both', length=0)
        ax_zoom.xaxis.set_ticklabels([])
        ax_zoom.yaxis.set_ticklabels([])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close('all')

def save_individual_feature_maps(feature_maps: torch.Tensor, layer_name: str, batch_size: int, save_dir: str):
    """
    Save each individual feature map as a separate image file, with no annotations, axes, or colorbars.
    Folder structure: save_dir/layer_name/batch_size/feature_map_{i}.png
    Uses cm.berlin for diverging maps (names containing 'pre_activation'), magma otherwise.
    """
    n_maps = feature_maps.size(1)
    out_dir = os.path.join(save_dir, layer_name, str(batch_size))
    os.makedirs(out_dir, exist_ok=True)
    
    is_diverging = 'pre_activation' in layer_name
    
    for i in range(n_maps):
        plt.figure(figsize=(2, 2), dpi=300)
        map_data = feature_maps[0, i].cpu().detach().numpy()
        
        if is_diverging:
            vmax = np.max(np.abs(map_data))
            vmin = -vmax if vmax > 1e-9 else 0 # Avoid vmin=vmax=0, handle potential zero map
            # Ensure vmin and vmax are distinct if vmax is very small but non-zero
            if vmax > 1e-9 and abs(vmin - vmax) < 1e-9:
                 vmin = -vmax # Reset in case vmax was positive but map_data was all negative
            # Final check if they are still too close
            if abs(vmin - vmax) < 1e-9: 
                norm = None # Fallback to default norm if range is zero
                cmap_to_use = cm.berlin
            else:
                norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
                cmap_to_use = cm.berlin
            plt.imshow(map_data, cmap=cmap_to_use, norm=norm)
        else:
            # For non-diverging, use magma (can add vmin=0 if appropriate for ReLU outputs)
            plt.imshow(map_data, cmap='magma') 
            
        plt.axis('off')
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(os.path.join(out_dir, f'feature_map_{i+1}.png'), bbox_inches='tight', pad_inches=0)
        plt.close('all') 