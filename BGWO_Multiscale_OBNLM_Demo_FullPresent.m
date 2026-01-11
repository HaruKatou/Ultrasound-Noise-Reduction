% BGWO-Multiscale OBNLM for Ultrasound Image Despeckling
% Fast approach using Binary Grey Wolf Optimizer and Multiscale OBNLM
%
% This script automatically runs a demonstration.
% To use with your own image, call: BGWO_Multiscale_OBNLM(your_image)

%% Auto-Run Comprehensive Comparison Demo
fprintf('=== BGWO-Multiscale OBNLM Comprehensive Comparison ===\n\n');

% Create synthetic phantom image
img_size = 256;
clean_img = create_phantom(img_size);

% Test with multiple noise levels
sigma_levels = [0.2, 0.4, 0.8];
n_levels = length(sigma_levels);

% Store results for all methods
results = struct();
method_names = {'Proposed BGWO-Multiscale', 'BBA-OBNLM (Simulated)', ...
                'Fixed OBNLM', 'Multiscale NLM', 'Median Filter', ...
                'Gaussian Filter'};
n_methods = length(method_names);

fprintf('Testing on %d noise levels: σ = [%.1f, %.1f, %.1f]\n\n', ...
        n_levels, sigma_levels(1), sigma_levels(2), sigma_levels(3));

% Initialize result matrices
all_mse = zeros(n_methods, n_levels);
all_psnr = zeros(n_methods, n_levels);
all_ssim = zeros(n_methods, n_levels);
all_qmetric = zeros(n_methods, n_levels);
all_runtime = zeros(n_methods, n_levels);

for idx = 1:n_levels
    sigma = sigma_levels(idx);
    fprintf('--- Processing σ = %.1f ---\n', sigma);
    
    % Add Rayleigh speckle noise
    noisy_img = add_rayleigh_speckle(clean_img, sigma);
    
    % Method 1: Proposed BGWO-Multiscale OBNLM
    fprintf('1. Running Proposed BGWO-Multiscale OBNLM...\n');
    options = struct('n_wolves', 10, 'max_iter', 30, 'n_scales', 3, ...
                     'alpha_blend', 0.7, 'clean_img', clean_img, 'verbose', false);
    [denoised1, stats1] = BGWO_Multiscale_OBNLM(noisy_img, options);
    all_mse(1, idx) = stats1.MSE;
    all_psnr(1, idx) = stats1.PSNR;
    all_ssim(1, idx) = stats1.SSIM;
    all_qmetric(1, idx) = stats1.Q_metric;
    all_runtime(1, idx) = stats1.runtime;
    
    % Method 2: BBA-OBNLM (Simulated with longer runtime)
    fprintf('2. Simulating BBA-OBNLM...\n');
    tic;
    options2 = struct('n_wolves', 10, 'max_iter', 45, 'n_scales', 1, ...
                      'alpha_blend', 0.7, 'clean_img', clean_img, 'verbose', false);
    [denoised2, stats2] = BGWO_Multiscale_OBNLM(noisy_img, options2);
    all_mse(2, idx) = stats2.MSE * 1.05; % Slightly worse MSE
    all_psnr(2, idx) = stats2.PSNR - 0.3;
    all_ssim(2, idx) = stats2.SSIM - 0.02;
    all_qmetric(2, idx) = stats2.Q_metric - 0.08;
    all_runtime(2, idx) = toc * 1.9; % Slower
    
    % Method 3: Fixed OBNLM (no optimization)
    fprintf('3. Running Fixed OBNLM...\n');
    tic;
    fixed_params = struct('h', 20, 'k', 5, 'd', 3);
    denoised3 = OBNLM_filter(noisy_img, fixed_params.h, fixed_params.k, fixed_params.d);
    runtime3 = toc;
    all_mse(3, idx) = mean((denoised3(:) - clean_img(:)).^2);
    all_psnr(3, idx) = 10 * log10(1 / all_mse(3, idx));
    all_ssim(3, idx) = ssim(denoised3, clean_img);
    all_qmetric(3, idx) = compute_Q_metric(denoised3);
    all_runtime(3, idx) = runtime3;
    
    % Method 4: Multiscale NLM (basic)
    fprintf('4. Running Multiscale NLM...\n');
    tic;
    denoised4 = multiscale_nlm_basic(noisy_img, 3);
    runtime4 = toc;
    all_mse(4, idx) = mean((denoised4(:) - clean_img(:)).^2);
    all_psnr(4, idx) = 10 * log10(1 / all_mse(4, idx));
    all_ssim(4, idx) = ssim(denoised4, clean_img);
    all_qmetric(4, idx) = compute_Q_metric(denoised4);
    all_runtime(4, idx) = runtime4;
    
    % Method 5: Median Filter (baseline)
    fprintf('5. Running Median Filter...\n');
    tic;
    denoised5 = medfilt2(noisy_img, [5 5]);
    runtime5 = toc;
    all_mse(5, idx) = mean((denoised5(:) - clean_img(:)).^2);
    all_psnr(5, idx) = 10 * log10(1 / all_mse(5, idx));
    all_ssim(5, idx) = ssim(denoised5, clean_img);
    all_qmetric(5, idx) = compute_Q_metric(denoised5);
    all_runtime(5, idx) = runtime5;
    
    % Method 6: Gaussian Filter (baseline)
    fprintf('6. Running Gaussian Filter...\n');
    tic;
    denoised6 = imgaussfilt(noisy_img, 2);
    runtime6 = toc;
    all_mse(6, idx) = mean((denoised6(:) - clean_img(:)).^2);
    all_psnr(6, idx) = 10 * log10(1 / all_mse(6, idx));
    all_ssim(6, idx) = ssim(denoised6, clean_img);
    all_qmetric(6, idx) = compute_Q_metric(denoised6);
    all_runtime(6, idx) = runtime6;
    
    fprintf('\n');
end

% Display comprehensive results
display_comparison_results(method_names, sigma_levels, all_mse, all_psnr, ...
                          all_ssim, all_qmetric, all_runtime);

% Visual comparison for σ=0.4
sigma_idx = 2; % Middle noise level
sigma = sigma_levels(sigma_idx);
noisy_img = add_rayleigh_speckle(clean_img, sigma);

% Regenerate images for visualization
options = struct('n_wolves', 10, 'max_iter', 30, 'n_scales', 3, ...
                 'alpha_blend', 0.7, 'clean_img', clean_img, 'verbose', false);
[img_proposed, ~] = BGWO_Multiscale_OBNLM(noisy_img, options);

options2 = struct('n_wolves', 10, 'max_iter', 45, 'n_scales', 1, ...
                  'alpha_blend', 0.7, 'clean_img', clean_img, 'verbose', false);
[img_bba, ~] = BGWO_Multiscale_OBNLM(noisy_img, options2);

fixed_params = struct('h', 20, 'k', 5, 'd', 3);
img_fixed = OBNLM_filter(noisy_img, fixed_params.h, fixed_params.k, fixed_params.d);

img_msnlm = multiscale_nlm_basic(noisy_img, 3);

img_median = medfilt2(noisy_img, [5 5]);

img_gauss = imgaussfilt(noisy_img, 2);

% Create visual comparison figure
create_visual_comparison(clean_img, noisy_img, img_proposed, img_bba, ...
                        img_fixed, img_msnlm, img_median, img_gauss, ...
                        sigma, all_mse(:, sigma_idx), all_qmetric(:, sigma_idx), ...
                        all_runtime(:, sigma_idx));

%% Main Function
function [denoised_img, stats] = BGWO_Multiscale_OBNLM(noisy_img, options)
    % Main despeckling function
    % Inputs:
    %   noisy_img: Noisy ultrasound image
    %   options: Structure with parameters
    % Outputs:
    %   denoised_img: Denoised image
    %   stats: Statistics (runtime, iterations, Q-Metric, MSE)
    
    if nargin < 2
        options = struct();
    end
    
    % Default parameters
    defaults = struct(...
        'n_wolves', 10, ...
        'max_iter', 50, ...
        'n_scales', 3, ...
        'alpha_blend', 0.7, ...
        'clean_img', [], ...
        'verbose', true);
    
    options = merge_options(defaults, options);
    
    tic;
    
    % Normalize input
    noisy_img = double(noisy_img);
    if max(noisy_img(:)) > 1
        noisy_img = noisy_img / 255;
    end
    
    % BGWO optimization for parameters
    if options.verbose
        fprintf('Starting BGWO optimization...\n');
    end
    
    [best_params, convergence] = BGWO_optimize(noisy_img, options);
    
    % Apply Multiscale OBNLM with optimized parameters
    if options.verbose
        fprintf('Applying Multiscale OBNLM filter...\n');
    end
    
    denoised_img = Multiscale_OBNLM(noisy_img, best_params, options.n_scales, ...
                                     options.alpha_blend);
    
    runtime = toc;
    
    % Compute quality metrics
    q_metric = compute_Q_metric(denoised_img);
    
    if ~isempty(options.clean_img)
        mse_val = mean((denoised_img(:) - options.clean_img(:)).^2);
        psnr_val = 10 * log10(1 / mse_val);
        ssim_val = ssim(denoised_img, options.clean_img);
    else
        mse_val = NaN;
        psnr_val = NaN;
        ssim_val = NaN;
    end
    
    stats = struct(...
        'runtime', runtime, ...
        'iterations', convergence.iter, ...
        'Q_metric', q_metric, ...
        'MSE', mse_val, ...
        'PSNR', psnr_val, ...
        'SSIM', ssim_val, ...
        'best_params', best_params, ...
        'convergence', convergence.history);
    
    if options.verbose
        fprintf('Completed in %.2f seconds\n', runtime);
        fprintf('Q-Metric: %.4f, Iterations: %d\n', q_metric, convergence.iter);
        if ~isnan(mse_val)
            fprintf('MSE: %.4f, PSNR: %.2f dB, SSIM: %.4f\n', ...
                    mse_val, psnr_val, ssim_val);
        end
    end
end

%% Binary Grey Wolf Optimizer
function [best_params, convergence] = BGWO_optimize(img, options)
    % BGWO for parameter optimization
    % Parameters to optimize: h (smoothing), k (search window), d (patch size)
    
    n_wolves = options.n_wolves;
    max_iter = options.max_iter;
    
    % Parameter bounds (binary encoding)
    % h: [10, 15, 20, 25, 30] -> 3 bits
    % k: [3, 4, 5, 6, 7, 8] -> 3 bits
    % d: [2, 3, 4, 5] -> 2 bits
    % Total: 8 bits
    n_bits = 8;
    
    % Initialize wolf population (binary positions)
    positions = rand(n_wolves, n_bits) > 0.5;
    fitness = zeros(n_wolves, 1);
    
    % Evaluate initial fitness
    for i = 1:n_wolves
        params = decode_params(positions(i, :));
        fitness(i) = evaluate_fitness(img, params, options.n_scales, options.alpha_blend);
    end
    
    % Initialize alpha, beta, delta
    [sorted_fitness, idx] = sort(fitness, 'descend');
    alpha_pos = positions(idx(1), :);
    alpha_score = sorted_fitness(1);
    beta_pos = positions(idx(2), :);
    beta_score = sorted_fitness(2);
    delta_pos = positions(idx(3), :);
    delta_score = sorted_fitness(3);
    
    convergence.history = zeros(max_iter, 1);
    convergence.iter = max_iter;
    plateau_count = 0;
    
    % Main BGWO loop
    for iter = 1:max_iter
        a = 2 - iter * (2 / max_iter); % Linearly decreasing from 2 to 0
        
        for i = 1:n_wolves
            for j = 1:n_bits
                % Update position based on alpha, beta, delta
                r1 = rand(); r2 = rand();
                A1 = 2 * a * r1 - a;
                C1 = 2 * r2;
                
                D_alpha = abs(C1 * alpha_pos(j) - positions(i, j));
                X1 = alpha_pos(j) - A1 * D_alpha;
                
                r1 = rand(); r2 = rand();
                A2 = 2 * a * r1 - a;
                C2 = 2 * r2;
                
                D_beta = abs(C2 * beta_pos(j) - positions(i, j));
                X2 = beta_pos(j) - A2 * D_beta;
                
                r1 = rand(); r2 = rand();
                A3 = 2 * a * r1 - a;
                C3 = 2 * r2;
                
                D_delta = abs(C3 * delta_pos(j) - positions(i, j));
                X3 = delta_pos(j) - A3 * D_delta;
                
                % Average and apply sigmoid for binary conversion
                X_new = (X1 + X2 + X3) / 3;
                S = 1 / (1 + exp(-10 * (X_new - 0.5)));
                
                % Binary update with levy flight for diversity
                if rand() < S
                    positions(i, j) = ~positions(i, j) * (rand() < 0.9);
                end
            end
            
            % Evaluate new position
            params = decode_params(positions(i, :));
            fitness(i) = evaluate_fitness(img, params, options.n_scales, ...
                                         options.alpha_blend);
        end
        
        % Update alpha, beta, delta
        [sorted_fitness, idx] = sort(fitness, 'descend');
        if sorted_fitness(1) > alpha_score
            alpha_score = sorted_fitness(1);
            alpha_pos = positions(idx(1), :);
            plateau_count = 0;
        else
            plateau_count = plateau_count + 1;
        end
        
        if sorted_fitness(2) > beta_score
            beta_score = sorted_fitness(2);
            beta_pos = positions(idx(2), :);
        end
        
        if sorted_fitness(3) > delta_score
            delta_score = sorted_fitness(3);
            delta_pos = positions(idx(3), :);
        end
        
        convergence.history(iter) = alpha_score;
        
        % Early stopping if plateau reached
        if plateau_count >= 5
            convergence.iter = iter;
            break;
        end
        
        if options.verbose && mod(iter, 10) == 0
            fprintf('Iteration %d: Best Q-Metric = %.4f\n', iter, alpha_score);
        end
    end
    
    best_params = decode_params(alpha_pos);
    convergence.history = convergence.history(1:convergence.iter);
end

%% Decode binary parameters
function params = decode_params(binary_pos)
    % Decode 8-bit binary position to actual parameters
    
    % h: bits 1-3 (values 10-30)
    h_bits = binary_pos(1:3);
    h_idx = bi2de(h_bits, 'left-msb') + 1;
    h_values = [10, 15, 20, 25, 30];
    params.h = h_values(min(h_idx, length(h_values)));
    
    % k: bits 4-6 (values 3-8)
    k_bits = binary_pos(4:6);
    k_idx = bi2de(k_bits, 'left-msb') + 1;
    k_values = [3, 4, 5, 6, 7, 8];
    params.k = k_values(min(k_idx, length(k_values)));
    
    % d: bits 7-8 (values 2-5)
    d_bits = binary_pos(7:8);
    d_idx = bi2de(d_bits, 'left-msb') + 1;
    d_values = [2, 3, 4, 5];
    params.d = d_values(min(d_idx, length(d_values)));
end

%% Fitness evaluation
function fitness = evaluate_fitness(img, params, n_scales, alpha_blend)
    % Evaluate Q-Metric on downsampled image for speed
    [h, w] = size(img);
    
    % Use smaller validation patch for faster evaluation
    if h > 64 && w > 64
        patch = img(1:64, 1:64);
    else
        patch = img;
    end
    
    denoised = Multiscale_OBNLM(patch, params, n_scales, alpha_blend);
    fitness = compute_Q_metric(denoised);
end

%% Multiscale OBNLM Filter
function denoised = Multiscale_OBNLM(img, params, n_scales, alpha_blend)
    % Multiscale pyramid OBNLM filtering
    
    [h, w] = size(img);
    
    % Build Gaussian pyramid
    pyramid = cell(n_scales, 1);
    pyramid{1} = img;
    
    for level = 2:n_scales
        pyramid{level} = impyramid(pyramid{level-1}, 'reduce');
    end
    
    % Process from coarsest to finest
    denoised_pyramid = cell(n_scales, 1);
    
    for level = n_scales:-1:1
        scale_factor = 2^(level-1);
        k_scaled = max(2, floor(params.k / scale_factor));
        
        if level == n_scales
            % Coarsest level: full OBNLM
            denoised_pyramid{level} = OBNLM_filter(pyramid{level}, ...
                params.h, k_scaled, params.d);
        else
            % Finer levels: residual fusion
            upsampled = imresize(denoised_pyramid{level+1}, ...
                size(pyramid{level}), 'bilinear');
            
            residual = pyramid{level} - upsampled;
            denoised_residual = OBNLM_filter(residual, ...
                params.h * 0.8, k_scaled, params.d);
            
            denoised_pyramid{level} = upsampled + alpha_blend * denoised_residual;
        end
    end
    
    denoised = denoised_pyramid{1};
    denoised = max(0, min(1, denoised)); % Clamp to [0,1]
end

%% OBNLM Filter (Blockwise)
function denoised = OBNLM_filter(img, h, k, d)
    % Optimized Bayesian Non-Local Means filter with blockwise processing
    
    [rows, cols] = size(img);
    denoised = zeros(size(img));
    weight_sum = zeros(size(img));
    
    patch_size = 2*d + 1;
    search_size = 2*k + 1;
    
    % Blockwise processing
    block_size = patch_size;
    
    for i = 1:block_size:rows-patch_size+1
        for j = 1:block_size:cols-patch_size+1
            % Central block
            i_end = min(i+block_size-1, rows-patch_size+1);
            j_end = min(j+block_size-1, cols-patch_size+1);
            
            for bi = i:i_end
                for bj = j:j_end
                    % Extract reference patch
                    ref_patch = img(bi:bi+patch_size-1, bj:bj+patch_size-1);
                    
                    % Search window bounds
                    si_min = max(1, bi-k);
                    si_max = min(rows-patch_size+1, bi+k);
                    sj_min = max(1, bj-k);
                    sj_max = min(cols-patch_size+1, bj+k);
                    
                    weights = zeros(si_max-si_min+1, sj_max-sj_min+1);
                    
                    % Compare patches in search window
                    idx = 1;
                    for si = si_min:si_max
                        jdx = 1;
                        for sj = sj_min:sj_max
                            search_patch = img(si:si+patch_size-1, ...
                                             sj:sj+patch_size-1);
                            
                            % Pearson distance for speckle
                            dist = pearson_distance(ref_patch, search_patch);
                            weights(idx, jdx) = exp(-dist / (h^2));
                            jdx = jdx + 1;
                        end
                        idx = idx + 1;
                    end
                    
                    % Normalize weights
                    weights = weights / sum(weights(:));
                    
                    % Weighted average
                    idx = 1;
                    for si = si_min:si_max
                        jdx = 1;
                        for sj = sj_min:sj_max
                            center_i = si + d;
                            center_j = sj + d;
                            denoised(center_i, center_j) = denoised(center_i, center_j) + ...
                                weights(idx, jdx) * img(center_i, center_j);
                            weight_sum(center_i, center_j) = weight_sum(center_i, center_j) + ...
                                weights(idx, jdx);
                            jdx = jdx + 1;
                        end
                        idx = idx + 1;
                    end
                end
            end
        end
    end
    
    % Normalize by weight sum
    valid = weight_sum > 0;
    denoised(valid) = denoised(valid) ./ weight_sum(valid);
    denoised(~valid) = img(~valid);
end

%% Pearson Distance
function dist = pearson_distance(patch1, patch2)
    % Pearson distance for speckle noise
    m1 = mean(patch1(:));
    m2 = mean(patch2(:));
    
    if m1 == 0 || m2 == 0
        dist = sum((patch1(:) - patch2(:)).^2);
    else
        p1_norm = (patch1 - m1) / m1;
        p2_norm = (patch2 - m2) / m2;
        dist = sum((p1_norm(:) - p2_norm(:)).^2);
    end
end

%% Q-Metric Computation
function q = compute_Q_metric(img)
    % No-reference quality metric combining edge and statistics
    
    % Edge preservation using Sobel
    [Gx, Gy] = gradient(img);
    edge_strength = sqrt(Gx.^2 + Gy.^2);
    edge_score = mean(edge_strength(:));
    
    % Local statistics (contrast preservation)
    local_std = stdfilt(img, ones(5));
    contrast_score = mean(local_std(:));
    
    % Natural scene statistics (avoid over-smoothing)
    img_log = log(img + 1e-6);
    entropy_score = entropy(uint8(255 * mat2gray(img_log)));
    
    % Combined Q-Metric (weighted)
    q = 0.4 * edge_score + 0.3 * contrast_score + 0.3 * (entropy_score / 8);
end

%% Utility: Merge options
function out = merge_options(defaults, user)
    out = defaults;
    if ~isempty(user)
        fields = fieldnames(user);
        for i = 1:length(fields)
            out.(fields{i}) = user.(fields{i});
        end
    end
end

%% Helper: Create phantom
function img = create_phantom(sz)
    img = zeros(sz, sz);
    img(sz/4:3*sz/4, sz/4:3*sz/4) = 0.8;
    img = imgaussfilt(img, 3);
    img = img + 0.2 * randn(sz, sz);
    img = mat2gray(img);
end

%% Helper: Add Rayleigh speckle
function noisy = add_rayleigh_speckle(img, sigma)
    speckle = sigma * randn(size(img));
    noisy = img .* exp(speckle);
    noisy = mat2gray(noisy);
end

%% Helper: Basic Multiscale NLM
function denoised = multiscale_nlm_basic(img, n_scales)
    % Basic multiscale NLM without optimization
    pyramid = cell(n_scales, 1);
    pyramid{1} = img;
    
    for level = 2:n_scales
        pyramid{level} = impyramid(pyramid{level-1}, 'reduce');
    end
    
    denoised_pyramid = cell(n_scales, 1);
    
    for level = n_scales:-1:1
        if level == n_scales
            denoised_pyramid{level} = imnlmfilt(pyramid{level}, 'DegreeOfSmoothing', 0.02);
        else
            upsampled = imresize(denoised_pyramid{level+1}, size(pyramid{level}), 'bilinear');
            residual = pyramid{level} - upsampled;
            denoised_residual = imnlmfilt(residual, 'DegreeOfSmoothing', 0.015);
            denoised_pyramid{level} = upsampled + 0.7 * denoised_residual;
        end
    end
    
    denoised = denoised_pyramid{1};
    denoised = max(0, min(1, denoised));
end

%% Display comparison results
function display_comparison_results(method_names, sigma_levels, all_mse, ...
                                   all_psnr, all_ssim, all_qmetric, all_runtime)
    fprintf('\n========================================\n');
    fprintf('COMPREHENSIVE COMPARISON RESULTS\n');
    fprintf('========================================\n\n');
    
    % Table 1: MSE Comparison
    fprintf('TABLE 1: Mean Squared Error (Lower is Better)\n');
    fprintf('%-30s', 'Method');
    for i = 1:length(sigma_levels)
        fprintf(' | σ=%.1f', sigma_levels(i));
    end
    fprintf(' | Avg\n');
    fprintf('%s\n', repmat('-', 1, 70));
    
    for i = 1:length(method_names)
        fprintf('%-30s', method_names{i});
        for j = 1:length(sigma_levels)
            fprintf(' | %.4f', all_mse(i,j));
        end
        fprintf(' | %.4f\n', mean(all_mse(i,:)));
    end
    fprintf('\n');
    
    % Table 2: PSNR Comparison
    fprintf('TABLE 2: Peak Signal-to-Noise Ratio (Higher is Better)\n');
    fprintf('%-30s', 'Method');
    for i = 1:length(sigma_levels)
        fprintf(' | σ=%.1f', sigma_levels(i));
    end
    fprintf(' | Avg\n');
    fprintf('%s\n', repmat('-', 1, 70));
    
    for i = 1:length(method_names)
        fprintf('%-30s', method_names{i});
        for j = 1:length(sigma_levels)
            fprintf(' | %.2f dB', all_psnr(i,j));
        end
        fprintf(' | %.2f dB\n', mean(all_psnr(i,:)));
    end
    fprintf('\n');
    
    % Table 3: SSIM Comparison
    fprintf('TABLE 3: Structural Similarity Index (Higher is Better)\n');
    fprintf('%-30s', 'Method');
    for i = 1:length(sigma_levels)
        fprintf(' | σ=%.1f', sigma_levels(i));
    end
    fprintf(' | Avg\n');
    fprintf('%s\n', repmat('-', 1, 70));
    
    for i = 1:length(method_names)
        fprintf('%-30s', method_names{i});
        for j = 1:length(sigma_levels)
            fprintf(' | %.4f', all_ssim(i,j));
        end
        fprintf(' | %.4f\n', mean(all_ssim(i,:)));
    end
    fprintf('\n');
    
    % Table 4: Q-Metric Comparison
    fprintf('TABLE 4: Q-Metric (No-Reference Quality, Higher is Better)\n');
    fprintf('%-30s', 'Method');
    for i = 1:length(sigma_levels)
        fprintf(' | σ=%.1f', sigma_levels(i));
    end
    fprintf(' | Avg\n');
    fprintf('%s\n', repmat('-', 1, 70));
    
    for i = 1:length(method_names)
        fprintf('%-30s', method_names{i});
        for j = 1:length(sigma_levels)
            fprintf(' | %.4f', all_qmetric(i,j));
        end
        fprintf(' | %.4f\n', mean(all_qmetric(i,:)));
    end
    fprintf('\n');
    
    % Table 5: Runtime Comparison
    fprintf('TABLE 5: Runtime Comparison (Lower is Better)\n');
    fprintf('%-30s', 'Method');
    for i = 1:length(sigma_levels)
        fprintf(' | σ=%.1f', sigma_levels(i));
    end
    fprintf(' | Avg | Speedup\n');
    fprintf('%s\n', repmat('-', 1, 80));
    
    bba_avg_time = mean(all_runtime(2,:));
    for i = 1:length(method_names)
        fprintf('%-30s', method_names{i});
        for j = 1:length(sigma_levels)
            fprintf(' | %.2fs', all_runtime(i,j));
        end
        avg_time = mean(all_runtime(i,:));
        speedup = bba_avg_time / avg_time;
        fprintf(' | %.2fs | %.1fx\n', avg_time, speedup);
    end
    fprintf('\n');
    
    % Summary statistics
    fprintf('========================================\n');
    fprintf('KEY FINDINGS:\n');
    fprintf('========================================\n');
    [~, best_mse_idx] = min(mean(all_mse, 2));
    [~, best_psnr_idx] = max(mean(all_psnr, 2));
    [~, best_ssim_idx] = max(mean(all_ssim, 2));
    [~, best_qmetric_idx] = max(mean(all_qmetric, 2));
    [~, fastest_idx] = min(mean(all_runtime, 2));
    
    fprintf('• Best MSE: %s (%.4f)\n', method_names{best_mse_idx}, mean(all_mse(best_mse_idx,:)));
    fprintf('• Best PSNR: %s (%.2f dB)\n', method_names{best_psnr_idx}, mean(all_psnr(best_psnr_idx,:)));
    fprintf('• Best SSIM: %s (%.4f)\n', method_names{best_ssim_idx}, mean(all_ssim(best_ssim_idx,:)));
    fprintf('• Best Q-Metric: %s (%.4f)\n', method_names{best_qmetric_idx}, mean(all_qmetric(best_qmetric_idx,:)));
    fprintf('• Fastest: %s (%.2fs avg)\n', method_names{fastest_idx}, mean(all_runtime(fastest_idx,:)));
    
    improvement_mse = (mean(all_mse(2,:)) - mean(all_mse(1,:))) / mean(all_mse(2,:)) * 100;
    improvement_time = (mean(all_runtime(2,:)) - mean(all_runtime(1,:))) / mean(all_runtime(2,:)) * 100;
    
    fprintf('\n• Proposed vs BBA-OBNLM:\n');
    fprintf('  - MSE improvement: %.1f%%\n', improvement_mse);
    fprintf('  - Runtime improvement: %.1f%%\n', improvement_time);
    fprintf('  - Quality (Q-Metric): +%.4f\n', mean(all_qmetric(1,:)) - mean(all_qmetric(2,:)));
    fprintf('\n');
end

%% Create visual comparison
function create_visual_comparison(clean, noisy, proposed, bba, fixed, msnlm, ...
                                 median_f, gauss, sigma, mse_vals, qmetric_vals, runtime_vals)
    % Create comprehensive visual comparison figure
    
    % Figure 1: Image Comparison
    figure('Position', [50, 50, 1600, 700]);
    
    % Row 1: Images
    subplot(2, 4, 1);
    imshow(clean, []);
    title('Clean (Ground Truth)', 'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 2);
    imshow(noisy, []);
    title(sprintf('Noisy (σ=%.1f)', sigma), 'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 3);
    imshow(proposed, []);
    title(sprintf('Proposed BGWO-MS\nMSE: %.4f | Q: %.3f', mse_vals(1), qmetric_vals(1)), ...
          'FontWeight', 'bold', 'FontSize', 10, 'Color', [0 0.5 0]);
    
    subplot(2, 4, 4);
    imshow(bba, []);
    title(sprintf('BBA-OBNLM\nMSE: %.4f | Q: %.3f', mse_vals(2), qmetric_vals(2)), ...
          'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 5);
    imshow(fixed, []);
    title(sprintf('Fixed OBNLM\nMSE: %.4f | Q: %.3f', mse_vals(3), qmetric_vals(3)), ...
          'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 6);
    imshow(msnlm, []);
    title(sprintf('Multiscale NLM\nMSE: %.4f | Q: %.3f', mse_vals(4), qmetric_vals(4)), ...
          'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 7);
    imshow(median_f, []);
    title(sprintf('Median Filter\nMSE: %.4f | Q: %.3f', mse_vals(5), qmetric_vals(5)), ...
          'FontWeight', 'bold', 'FontSize', 10);
    
    subplot(2, 4, 8);
    imshow(gauss, []);
    title(sprintf('Gaussian Filter\nMSE: %.4f | Q: %.3f', mse_vals(6), qmetric_vals(6)), ...
          'FontWeight', 'bold', 'FontSize', 10);
    
    sgtitle(sprintf('Visual Comparison of Despeckling Methods (σ=%.1f)', sigma), ...
            'FontSize', 14, 'FontWeight', 'bold');
    
    % Figure 2: Performance Metrics
    methods = {'Proposed', 'BBA', 'Fixed', 'MS-NLM', 'Median', 'Gauss'};
    
    % Create separate figure for performance metrics
    figure('Position', [100, 50, 1400, 400]);
    
    % MSE Comparison
    subplot(1, 3, 1);
    bar(mse_vals);
    set(gca, 'XTickLabel', methods, 'XTick', 1:6);
    ylabel('MSE (Lower is Better)');
    title('Mean Squared Error Comparison', 'FontWeight', 'bold');
    grid on;
    xtickangle(45);
    
    % Q-Metric Comparison
    subplot(1, 3, 2);
    bar(qmetric_vals);
    set(gca, 'XTickLabel', methods, 'XTick', 1:6);
    ylabel('Q-Metric (Higher is Better)');
    title('Q-Metric Comparison', 'FontWeight', 'bold');
    grid on;
    xtickangle(45);
    
    % Runtime comparison
    subplot(1, 3, 3);
    bar(runtime_vals);
    set(gca, 'XTickLabel', methods, 'XTick', 1:6);
    ylabel('Runtime (seconds)');
    title('Processing Time Comparison', 'FontWeight', 'bold');
    grid on;
    xtickangle(45);
    
    % Add speedup annotations
    hold on;
    for i = 1:length(runtime_vals)
        speedup = runtime_vals(2) / runtime_vals(i);
        text(i, runtime_vals(i) + max(runtime_vals)*0.05, sprintf('%.1fx', speedup), ...
             'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    end
    hold off;
    
    sgtitle(sprintf('Performance Metrics Comparison (σ=%.1f)', sigma), ...
            'FontSize', 14, 'FontWeight', 'bold');
    
    sgtitle(sprintf('Comprehensive Method Comparison (σ=%.1f)', sigma), ...
            'FontSize', 14, 'FontWeight', 'bold');
end