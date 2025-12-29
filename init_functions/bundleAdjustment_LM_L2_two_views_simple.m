function [Rw_opt, Tw_opt] = bundleAdjustment_LM_L2_two_views_simple(Rw_init, Tw_init, Uw, tracks_curr_img, K, p_view, nTracks, maxIt)
% BUNDLEADJUSTMENT_LM_L2_TWO_VIEWS_SIMPLE 
% 简化版BA：仅优化新相机的位姿 (R, t)，固定3D点。
%
% 输入:
%   Rw_init, Tw_init: 初始相机位姿 (Camera -> World)
%   Uw: 世界坐标系下的3D点 (3xN)
%   tracks_curr_img: 当前图像的轨迹结构体 (包含 point2D_ids, point3D_ids)
%   K: 内参矩阵
%   p_view: 当前图像的2D特征点矩阵 (2xN)，注意这里不是cell array
%   nTracks, maxIt: 辅助参数

    % 检查输入兼容性 (防止用户忘记修改 reconstruction.m)
    if iscell(p_view)
        error('错误: 请修改 reconstruction.m 第152行，将传入的参数 "p" 改为 "p{i}"。Simple BA 需要当前特定图像的特征点矩阵。');
    end

    Rw = Rw_init;
    Tw = Tw_init;
    
    lambda = 1e-3;
    lambdaMin = 1e-10;
    lambdaMax = 1e10;
    
    % 计算初始误差
    c = compute_cost_simple(Rw, Tw, Uw, tracks_curr_img, K, p_view);
    
    % Levenberg-Marquardt 迭代
    for iter = 1:maxIt
        % 计算残差和雅可比
        [r, J] = compute_residuals_and_jacobian(Rw, Tw, Uw, tracks_curr_img, K, p_view);
        
        % 更新参数
        [Rw_new, Tw_new, c_new, lambda, success] = updateParameters(Rw, Tw, Uw, tracks_curr_img, K, p_view, r, J, lambda, lambdaMax, lambdaMin, c);
        
        if success
            Rw = Rw_new;
            Tw = Tw_new;
            c = c_new;
            
            if norm(r) < 1e-6, break; end % 收敛
        else
            if lambda > lambdaMax, break; end % 无法进一步优化
        end
    end
    
    Rw_opt = Rw;
    Tw_opt = Tw;
end

function c = compute_cost_simple(Rw, Tw, Uw, tracks, K, p_view)
    [r, ~] = compute_residuals_and_jacobian(Rw, Tw, Uw, tracks, K, p_view, false);
    c = r' * r;
    c = sqrt(c / length(tracks.point2D_ids)); % RMSE
end

function [r, J] = compute_residuals_and_jacobian(Rw, Tw, Uw, tracks, K, p_view, computeJ)
    if nargin < 7, computeJ = true; end

    % 获取对应关系
    ids_3d = tracks.point3D_ids;
    ids_2d = tracks.point2D_ids;
    
    pts3D = Uw(:, ids_3d);        % 3xM
    pts2D_obs = p_view(:, ids_2d); % 2xM
    
    num_points = size(pts3D, 2);
    
    % 1. 投影: World -> Camera
    % Xc = R' * (Xw - t)
    X_cam = Rw' * (pts3D - Tw);
    
    % 2. 投影: Camera -> Image
    % u = fx * X/Z + cx
    fx = K(1,1); fy = K(2,2);
    cx = K(1,3); cy = K(2,3);
    
    Z = X_cam(3, :);
    u_pred = fx * (X_cam(1, :) ./ Z) + cx;
    v_pred = fy * (X_cam(2, :) ./ Z) + cy;
    
    % 3. 残差
    r_u = pts2D_obs(1, :) - u_pred;
    r_v = pts2D_obs(2, :) - v_pred;
    r = [r_u(:), r_v(:)]'; 
    r = r(:); % 2M x 1 列向量
    
    J = [];
    if computeJ
        J = zeros(2 * num_points, 6);
        
        for k = 1:num_points
            X = X_cam(1, k);
            Y = X_cam(2, k);
            ZZ = X_cam(3, k);
            
            % d_proj / d_Xcam
            % [ fx/Z,   0, -fx*X/Z^2 ]
            % [    0, fy/Z, -fy*Y/Z^2 ]
            J_proj = [fx/ZZ, 0, -fx*X/(ZZ^2);
                      0, fy/ZZ, -fy*Y/(ZZ^2)];
            
            % d_Xcam / d_params
            % 参数更新规则: 
            % R_new = R * exp(w_hat)
            % t_new = t + delta_t
            % Xc_new = exp(w_hat)' * R' * (Xw - t - delta_t)
            % 线性化: Xc_new approx (I - w_hat) * (Xc - R' * delta_t)
            %              approx Xc - w_hat * Xc - R' * delta_t
            %              = Xc + [Xc]x * w - R' * delta_t
            
            % 旋转导数: [Xc]x (反对称矩阵)
            Xc_skew = [0, -ZZ, Y;
                       ZZ, 0, -X;
                       -Y, X, 0];
            
            % 平移导数: -R'
            J_trans_intrinsic = -Rw';
            
            % 链式法则
            J_rot_k = J_proj * Xc_skew;
            J_trans_k = J_proj * J_trans_intrinsic;
            
            % 填入雅可比矩阵
            row_idx = (k-1)*2 + 1;
            J(row_idx:row_idx+1, 1:3) = J_rot_k;   % 旋转
            J(row_idx:row_idx+1, 4:6) = J_trans_k; % 平移
        end
    end
end

function [Rw_new, Tw_new, c_new, lambda, success] = updateParameters(Rw, Tw, Uw, tracks, K, p_view, r, J, lambda, lambdaMax, lambdaMin, c_prev)
    success = false;
    while lambda < lambdaMax
        % 构建正规方程 (J'J + lambda*I) * delta = J'r
        H = J' * J;
        g = J' * r;
        
        M = H + lambda * eye(6);
        delta = M \ g;
        
        % 提取增量
        d_w = delta(1:3);
        d_t = delta(4:6);
        
        % 更新状态
        w_hat = [0, -d_w(3), d_w(2);
                 d_w(3), 0, -d_w(1);
                 -d_w(2), d_w(1), 0];
                 
        Rw_new = Rw * expm(w_hat);
        Tw_new = Tw + d_t;
        
        % 检查新误差
        c_new = compute_cost_simple(Rw_new, Tw_new, Uw, tracks, K, p_view);
        
        if c_new < c_prev
            success = true;
            lambda = max(lambdaMin, lambda / 10);
            return;
        else
            lambda = lambda * 10;
        end
    end
    
    % 失败
    Rw_new = Rw;
    Tw_new = Tw;
    c_new = c_prev;
end