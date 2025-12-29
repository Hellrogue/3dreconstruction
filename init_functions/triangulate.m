function Uw = triangulate(m1, m2, Rw1, Tw1, Rw2, Tw2)
    % m1, m2: 归一化坐标 (3xN)
    N = size(m1, 2);
    Uw = zeros(3, N);
    
    % 投影矩阵 P = R' * [I | -t]
    P1 = Rw1' * [eye(3), -Tw1];
    P2 = Rw2' * [eye(3), -Tw2];

    for i = 1:N
        u1 = m1(1,i); v1 = m1(2,i);
        u2 = m2(1,i); v2 = m2(2,i);
        
        % DLT算法: x x PX = 0
        A = [u1*P1(3,:) - P1(1,:);
             v1*P1(3,:) - P1(2,:);
             u2*P2(3,:) - P2(1,:);
             v2*P2(3,:) - P2(2,:)];
             
        [~,~,V] = svd(A);
        X = V(:,end);
        Uw(:,i) = X(1:3) / X(4);
    end
end