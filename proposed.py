import numpy as np
import matplotlib.pyplot as plt
import skimage
from skimage.metrics import structural_similarity as ssim
from skimage.measure import shannon_entropy
from skimage.transform import resize, rescale
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter, sobel, generic_filter
import time
import warnings 
from skimage.exposure import rescale_intensity
from numba import jit
from skimage.restoration import denoise_nl_means

warnings.filterwarnings("ignore")

def create_phantom(size):
    img = np.zeros((size, size))
    start, end = size // 4, 3 * size // 4
    img[start:end, start:end] = 0.8
    img = gaussian_filter(img, sigma=3)
    img = img + 0.2 * np.random.rand(size, size)
    # Normalize to [0, 1]
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    return img

def add_rayleigh_speckle(img, sigma):
    speckle = sigma * np.random.randn(*img.shape)
    noisy = img * np.exp(speckle)
    noisy = (noisy - np.min(noisy)) / (np.max(noisy) - np.min(noisy))
    return noisy

@jit(nopython=True)
def pearson_distance(patch1, patch2):
    p1 = patch1.flatten()
    p2 = patch2.flatten()
    m1, m2 = np.mean(p1), np.mean(p2)

    if m1 == 0 or m2 == 0:
        return np.sum((p1 - p2) ** 2)
    
    p1_norm = (p1 - m1) / m1
    p2_norm = (p2 - m2) / m2

    return np.sum((p1_norm - p2_norm) ** 2)

def compute_Q_metric(img):
    Gx = sobel(img, axis=1)
    Gy = sobel(img, axis=0)
    edge_strength = np.sqrt(Gx**2 + Gy**2)
    edge_score = np.mean(edge_strength)

    local_std = generic_filter(img, np.std, size=5)
    contrast_score = np.mean(local_std)

    img_log = np.log(img + 1e-6)
    img_log_norm = rescale_intensity(img_log, out_range=(0, 255)).astype(np.uint8)
    entropy_score = shannon_entropy(img_log_norm)
    
    q = 0.4 * edge_score + 0.3 * contrast_score + 0.3 * (entropy_score / 8)

    return q

@jit(nopython=True)
def OBNLM_filter(img, h, k, d):
    rows, cols = img.shape
    denoised = np.zeros_like(img)
    weight_sum = np.zeros_like(img)
    
    patch_size = 2 * d + 1
    search_size = 2 * k + 1
    block_size = patch_size
    
    for i in range(0, rows - patch_size + 1, block_size):
        for j in range(0, cols - patch_size + 1, block_size):
            
            i_end = min(i + block_size - 1, rows - patch_size)
            j_end = min(j + block_size - 1, cols - patch_size)
            
            for bi in range(i, i_end + 1):
                for bj in range(j, j_end + 1):
                    
                    ref_patch = img[bi:bi+patch_size, bj:bj+patch_size]
                    
                    si_min = max(0, bi - k)
                    si_max = min(rows - patch_size, bi + k)
                    sj_min = max(0, bj - k)
                    sj_max = min(cols - patch_size, bj + k)
                    
                    weights = np.zeros((si_max - si_min + 1,
                                        sj_max - sj_min + 1))
                    
                    idx = 0
                    for si in range(si_min, si_max + 1):
                        jdx = 0
                        for sj in range(sj_min, sj_max + 1):

                            search_patch = img[si:si + patch_size,
                                               sj:sj + patch_size]

                            dist = pearson_distance(ref_patch, search_patch)
                            weights[idx, jdx] = np.exp(-dist / (h ** 2))

                            jdx += 1
                        idx += 1
                    
                    total_w = np.sum(weights)
                    if total_w > 0:
                        weights = weights / total_w
                    
                    idx = 0
                    for si in range(si_min, si_max + 1):
                        jdx = 0
                        for sj in range(sj_min, sj_max + 1):
                            ci = si + d
                            cj = sj + d

                            w = weights[idx, jdx]
                            denoised[ci, cj] += w * img[ci, cj]
                            weight_sum[ci, cj] += w

                            jdx += 1
                        idx += 1

    for i in range(rows):
        for j in range(cols):
            if weight_sum[i, j] > 0:
                denoised[i, j] /= weight_sum[i, j]
            else:
                denoised[i, j] = img[i, j]
    
    return denoised

def Multiscale_OBNLM(img, params, n_scales, alpha_blend):
    pyramid = [img]
    pyramid[0] = img.copy()
    for _ in range(1, n_scales):
        prev = pyramid[-1]
        down = rescale(prev, 0.5, anti_aliasing=True, channel_axis=None)
        pyramid.append(down)

    denoised_pyramid = [None] * n_scales

    for level in range(n_scales - 1, -1, -1):
        current_img = pyramid[level]
        scale_factor = 2**level

        k_scaled = max(2, int(params['k'] // scale_factor))

        if level == n_scales - 1:
            denoised_pyramid[level] = OBNLM_filter(current_img, params['h'], k_scaled, params['d'])
        else:
            target_shape = pyramid[level].shape
            upsampled = resize(denoised_pyramid[level+1], target_shape, order=1)
            
            residual = pyramid[level] - upsampled
            denoised_residual = OBNLM_filter(residual, params['h'] * 0.8, k_scaled, params['d'])
            
            denoised_pyramid[level] = upsampled + alpha_blend * denoised_residual

    final = denoised_pyramid[0]
    return np.clip(final, 0, 1)

def Multiscale_NLM_basic(img, n_scales):
    pyramid = [img]
    pyramid[0] = img.copy()

    for level in range(1, n_scales):
        prev = pyramid[-1]
        down = rescale(prev, 0.5, anti_aliasing=True, channel_axis=None)
        pyramid.append(down)
    
    denoised_pyramid = [None] * n_scales
    
    for level in range(n_scales - 1, -1, -1):
        if level == n_scales - 1:
            denoised_pyramid[level] = denoise_nl_means(
                pyramid[level], 
                fast_mode=True,
                h=0.35,
                sigma=0.4,
            )
        else:
            upsampled = resize(
                denoised_pyramid[level+1], 
                pyramid[level].shape, 
                order=1,
                mode='reflect'
            )
            
            residual = pyramid[level] - upsampled
            
            denoised_residual = denoise_nl_means(
                residual, 
                fast_mode=True,
                h=0.35,
                sigma=0.4,
            )
            
            denoised_pyramid[level] = upsampled + 0.7 * denoised_residual
    
    denoised = np.clip(denoised_pyramid[0], 0, 1)
    return denoised

def decode_params(binary_pos):

    h_idx = bin2int(binary_pos[0:3])
    h_vals = [10, 15, 20, 25, 30]
    h = h_vals[min(h_idx, len(h_vals)-1)]
    
    k_idx = bin2int(binary_pos[3:6])
    k_vals = [3, 4, 5, 6, 7, 8]
    k = k_vals[min(k_idx, len(k_vals)-1)]
    
    d_idx = bin2int(binary_pos[6:8])
    d_vals = [2, 3, 4, 5]
    d = d_vals[min(d_idx, len(d_vals)-1)]
    
    return {'h': h, 'k': k, 'd': d}

def bin2int(arr):
        return int("".join(str(int(x)) for x in arr), 2)

def bgwo_optimize(img, options):
    """Binary Grey Wolf Optimizer."""
    n_wolves = options['n_wolves']
    max_iter = options['max_iter']
    n_bits = 8
    
    # Initialize wolves
    positions = np.random.rand(n_wolves, n_bits) > 0.5
    fitness = np.zeros(n_wolves)
    
    def get_fitness(pos):
        p = decode_params(pos)
        h, w = img.shape
        crop = img[:64, :64] if h > 64 else img
        denoised_crop = Multiscale_OBNLM(crop, p, options['n_scales'], options['alpha_blend'])
        return compute_Q_metric(denoised_crop)

    for i in range(n_wolves):
        fitness[i] = get_fitness(positions[i])
        
    idx = np.argsort(fitness)[::-1]
    alpha_pos = positions[idx[0]].copy()
    alpha_score = fitness[idx[0]]
    beta_pos = positions[idx[1]].copy()
    delta_pos = positions[idx[2]].copy()
    
    history = []
    
    print("  BGWO Optimization started...")
    for it in range(max_iter):
        a = 2 - it * (2 / max_iter)
        
        for i in range(n_wolves):
            for j in range(n_bits):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha
                
                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta
                
                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta
                
                X_new = (X1 + X2 + X3) / 3.0
                sigmoid = 1 / (1 + np.exp(-10 * (X_new - 0.5)))
                
                if np.random.rand() < sigmoid:
                    positions[i, j] = 1 if np.random.rand() > 0.5 else 0
            
            fitness[i] = get_fitness(positions[i])
            
        idx = np.argsort(fitness)[::-1]
        current_best = fitness[idx[0]]
        
        if current_best > alpha_score:
            alpha_score = current_best
            alpha_pos = positions[idx[0]].copy()
            
        beta_pos = positions[idx[1]].copy()
        delta_pos = positions[idx[2]].copy()
        
        history.append(alpha_score)
        if (it+1) % 5 == 0:
            print(f"    Iter {it+1}/{max_iter}: Best Q={alpha_score:.4f}")

    return decode_params(alpha_pos), history

def run_method(img, method_type, clean_img=None, options=None):
    """Wrapper to run specific methods."""
    np.random.seed(42)
    start_time = time.time()
    
    if method_type == 'BGWO-Multiscale':
        best_params, hist = bgwo_optimize(img, options)
        denoised = Multiscale_OBNLM(img, best_params, options['n_scales'], options['alpha_blend'])
        
    elif method_type == 'Fixed OBNLM':
        denoised = OBNLM_filter(img, h=20, k=5, d=3)
        
    elif method_type == 'Median':
        denoised = median_filter(img, size=5)
        
    elif method_type == 'Gaussian':
        denoised = gaussian_filter(img, sigma=2)

    elif method_type == 'Multiscale NLM Basic':
        denoised = Multiscale_NLM_basic(img, n_scales=3)
        
    runtime = time.time() - start_time
    
    q_metric = compute_Q_metric(denoised)
    mse = np.mean((denoised - clean_img)**2) if clean_img is not None else 0
    
    return denoised, mse, q_metric, runtime

if __name__ == "__main__":
    print("=== BGWO-Multiscale OBNLM Comparison ===")
    
    img_size = 256
    clean_img = create_phantom(img_size)
    sigma = 0.4
    noisy_img = add_rayleigh_speckle(clean_img, sigma)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(clean_img, cmap='gray')
    plt.title("Clean Image")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(noisy_img, cmap='gray')
    plt.title(f"Noisy Image (Sigma={sigma})")
    plt.axis('off')
    plt.show()
    
    print(f"Testing on image size {img_size}x{img_size} with Sigma={sigma}")
    
    results = {}
    
    print("1. Running Proposed...")
    opts = {'n_wolves': 10, 'max_iter': 30, 'n_scales': 3, 'alpha_blend': 0.7}
    d_prop, mse_prop, q_prop, t_prop = run_method(noisy_img, 'BGWO-Multiscale', clean_img, opts)
    results['Proposed'] = (d_prop, mse_prop, q_prop, t_prop)

    print("2. Running Longer...")
    opts = {'n_wolves': 10, 'max_iter': 45, 'n_scales': 1, 'alpha_blend': 0.7}
    d_prop, mse_prop, q_prop, t_prop = run_method(noisy_img, 'BGWO-Multiscale', clean_img, opts)
    results['BBA-OBNLM'] = (d_prop, mse_prop, q_prop, t_prop)
    
    print("3. Running Fixed OBNLM...")
    d_fixed, mse_fixed, q_fixed, t_fixed = run_method(noisy_img, 'Fixed OBNLM', clean_img)
    results['Fixed'] = (d_fixed, mse_fixed, q_fixed, t_fixed)

    print("4. Running Multiscale NLM...")
    d_nlm, mse_nlm, q_nlm, t_nlm = run_method(noisy_img, 'Multiscale NLM Basic', clean_img)
    results['Multiscale NLM'] = (d_nlm, mse_nlm, q_nlm, t_nlm)

    print("5. Running Gaussian Filter...")
    d_gauss, mse_gauss, q_gauss, t_gauss = run_method(noisy_img, 'Gaussian', clean_img)
    results['Gaussian'] = (d_gauss, mse_gauss, q_gauss, t_gauss)
    
    print("6. Running Median Filter...")
    d_med, mse_med, q_med, t_med = run_method(noisy_img, 'Median', clean_img)
    results['Median'] = (d_med, mse_med, q_med, t_med)

    print("\n=== RESULTS ===")
    print(f"{'Method':<20} | {'MSE':<10} | {'Q-Metric':<10} | {'Time (s)':<10}")
    print("-" * 60)
    for name, data in results.items():
        print(f"{name:<20} | {data[1]:.4f}     | {data[2]:.4f}     | {data[3]:.2f}")

    fig, axes = plt.subplots(1, 7, figsize=(18, 10))
    
    axes[0].imshow(noisy_img, cmap='gray')
    axes[0].set_title(f"Noisy (MSE={np.mean((noisy_img-clean_img)**2):.4f})")
    
    axes[1].imshow(results['Proposed'][0], cmap='gray')
    axes[1].set_title(f"Proposed\nMSE={results['Proposed'][1]:.4f}")

    axes[2].imshow(results['BBA-OBNLM'][0], cmap='gray')
    axes[2].set_title(f"BBA-OBNLM\nMSE={results['BBA-OBNLM'][1]:.4f}")
    
    axes[3].imshow(results['Fixed'][0], cmap='gray')
    axes[3].set_title(f"Fixed OBNLM\nMSE={results['Fixed'][1]:.4f}")

    axes[4].imshow(results['Multiscale NLM'][0], cmap='gray')
    axes[4].set_title(f"Multiscale NLM\nMSE={results['Multiscale NLM'][1]:.4f}")

    axes[5].imshow(results['Gaussian'][0], cmap='gray')
    axes[5].set_title(f"Gaussian\nMSE={results['Gaussian'][1]:.4f}")
    
    axes[6].imshow(results['Median'][0], cmap='gray')
    axes[6].set_title(f"Median\nMSE={results['Median'][1]:.4f}")
    
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.show()

    names = list(results.keys())
    mse_vals = [results[name][1] for name in names]
    q_vals = [results[name][2] for name in names]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    bars1 = ax1.bar(names, mse_vals, color=['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728', '#9467bd', '#8c564b'])
    ax1.set_title('Mean Squared Error (Lower is Better)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('MSE Value')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}', ha='center', va='bottom', fontweight='bold')

    bars2 = ax2.bar(names, q_vals, color=['#2ca02c', '#1f77b4', '#ff7f0e', '#d62728', '#9467bd', '#8c564b'])
    ax2.set_title('Q-Metric (Higher is Better)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Q-Metric Value')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.show()

    
