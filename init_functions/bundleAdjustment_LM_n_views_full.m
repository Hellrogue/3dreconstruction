function [Rwi_c, Twi_c, Uw] = bundleAdjustment_LM_n_views_full(Rwi_c, Twi_c, Uw, tracks_cur, K, p, nTracks, maxIt)
    nCam = length(Rwi_c);
    lambda = 1e-3;
    
    c = compute_cost_global(Rwi_c, Twi_c, Uw, tracks_cur, K, p);
    
    for iter = 1:maxIt
        [r, J] = compute_residuals_jacobian_global(Rwi_c, Twi_c, Uw, tracks_cur, K, p, nTracks);
        
        % Levenberg-Marquardt Update
        % 参数顺序: [pts3D (3*M), rot_cam1 (3), trans_cam1 (3), ..., rot_camN, trans_camN]
        nParams = 3 * nTracks + 6 * nCam;
        
        % 使用稀疏对角阵
        diag_JtJ = sum(J.^2, 1)';
        % 避免对角线为0
        diag_JtJ(diag_JtJ == 0) = 1e-6;
        
        while true
            % M = J'J + lambda * diag(J'J) (或者 lambda*I)
            % 这里为了效率和简便，通常使用 lambda * I 对于 sparse solver 也很快
            % 但标准的 LM 使用 diag(J'J)
            
            % 求解 (J'J + lambda*I) delta = J'r
            % 使用 MATLAB 的左除处理稀疏矩阵
            lhs = J'*J + sparse(1:nParams, 1:nParams, lambda, nParams, nParams);
            rhs = J' * r;
            delta = lhs \ rhs;
            
            % 更新参数
            [R_new, T_new, U_new] = apply_update(Rwi_c, Twi_c, Uw, delta, nTracks);
            
            c_new = compute_cost_global(R_new, T_new, U_new, tracks_cur, K, p);
            
            if c_new < c
                Rwi_c = R_new;
                Twi_c = T_new;
                Uw = U_new;
                c = c_new;
                lambda = lambda / 10;
                break;
            else
                lambda = lambda * 10;
                if lambda > 1e15, break; end
            end
        end
        if lambda > 1e15, break; end
    end
end

function [R_new, T_new, U_new] = apply_update(R, T, U, delta, nTracks)
    % 更新 3D 点
    delta_pts = reshape(delta(1:3*nTracks), 3, nTracks);
    U_new = U + delta_pts;
    
    R_new = R;
    T_new = T;
    offset = 3 * nTracks;
    
    for i = 1:length(R)
        d_w = delta(offset + (i-1)*6 + 1 : offset + (i-1)*6 + 3);
        d_t = delta(offset + (i-1)*6 + 4 : offset + (i-1)*6 + 6);
        
        w_hat = [0 -d_w(3) d_w(2); d_w(3) 0 -d_w(1); -d_w(2) d_w(1) 0];
        R_new{i} = R{i} * expm(w_hat);
        T_new{i} = T{i} + d_t;
    end
end

function c = compute_cost_global(R, T, U, tracks, K, p)
    [r, ~] = compute_residuals_jacobian_global(R, T, U, tracks, K, p, 0, false);
    c = r' * r;
    c = sqrt(c / (length(r)/2));
end

function [r, J] = compute_residuals_jacobian_global(R, T, U, tracks, K, p, nTracks, calcJ)
    if nargin < 8, calcJ = true; end
    nCam = length(R);
    r_list = [];
    
    % 构建稀疏矩阵的三元组 (row, col, value)
    if calcJ
        % 预分配估计大小
        est_obs = 0;
        for i=1:nCam, est_obs = est_obs + length(tracks{i}.point2D_ids); end
        u = zeros(est_obs * 18, 1);
        v = zeros(est_obs * 18, 1);
        w = zeros(est_obs * 18, 1);
        idx_cnt = 1;
    end
    
    row_start = 1;
    
    fx = K(1,1); fy = K(2,2);
    cx = K(1,3); cy = K(2,3);
    
    for i = 1:nCam
        % 数据准备
        p_ids = tracks{i}.point3D_ids; % 1xK
        uv_ids = tracks{i}.point2D_ids;
        obs = p{i}(:, uv_ids); % 2xK
        
        pts3D = U(:, p_ids); % 3xK
        
        Rw = R{i}; Tw = T{i};
        
        % 投影
        Xc = Rw' * (pts3D - Tw);
        ZZ = Xc(3, :);
        u_pred = fx * (Xc(1, :)./ZZ) + cx;
        v_pred = fy * (Xc(2, :)./ZZ) + cy;
        
        res_u = obs(1, :) - u_pred;
        res_v = obs(2, :) - v_pred;
        
        r_curr = reshape([res_u; res_v], [], 1);
        r_list = [r_list; r_curr];
        
        if calcJ
            for k = 1:length(p_ids)
                pid = p_ids(k);
                X = Xc(1,k); Y = Xc(2,k); Z = ZZ(k);
                
                % Projection Jacobian
                J_proj = [fx/Z, 0, -fx*X/Z^2; 0, fy/Z, -fy*Y/Z^2];
                
                % 1. d_res / d_point3D (index: (pid-1)*3 + 1:3)
                % d_Xc / d_Xw = R'
                J_pt = -J_proj * Rw'; % 残差是 obs - pred，所以有负号
                
                % 2. d_res / d_camera (index: 3*nTracks + (i-1)*6 + 1:6)
                % Rot: [Xc]x, Trans: -R'
                Xc_skew = [0 -Z Y; Z 0 -X; -Y X 0];
                J_rot = -J_proj * Xc_skew;
                J_trans = -J_proj * (-Rw');
                
                % Fill sparse
                rows = [row_start, row_start+1];
                
                % Point cols
                cols_pt = (pid-1)*3 + (1:3);
                % Cam cols
                cols_cam = 3*nTracks + (i-1)*6 + (1:6);
                
                % Pt Block
                for rr=1:2, for cc=1:3
                    u(idx_cnt) = rows(rr); v(idx_cnt) = cols_pt(cc); w(idx_cnt) = J_pt(rr,cc); idx_cnt=idx_cnt+1;
                end, end
                
                % Cam Block
                J_cam_blk = [J_rot, J_trans];
                for rr=1:2, for cc=1:6
                    u(idx_cnt) = rows(rr); v(idx_cnt) = cols_cam(cc); w(idx_cnt) = J_cam_blk(rr,cc); idx_cnt=idx_cnt+1;
                end, end
                
                row_start = row_start + 2;
            end
        else
            row_start = row_start + 2 * length(p_ids);
        end
    end
    
    r = r_list;
    if calcJ
        u = u(1:idx_cnt-1); v = v(1:idx_cnt-1); w = w(1:idx_cnt-1);
        nTotalParams = 3*nTracks + 6*nCam;
        J = sparse(u, v, w, length(r), nTotalParams);
    else
        J = [];
    end
end