clear;
close all;
clc;
addpath(genpath('.'));
%% 开始计时
tic;% 记录当前时刻，用于计算3D重建的持续时间
%% 加载图像名称 
load('im_names.mat'); % 加载图像名称'im_names'用于3D重建
                      % 以便我们可以使用"imread()"函数读取它们
%% 加载轨迹数据
load('tracks.mat');% 加载轨迹路径、每幅图像中的兴趣点(p)
                   % 以及用于初始化(Rw1,Tw1)和(Rw2,Tw2)的矩阵R21和T21
%% 线性标定矩阵
K = [1445  0     850;
     0     1445  640;
     0     0     1];
%% 定义第一对图像并绘制匹配点
id_im1 = 1;% 首先只处理两幅图像1和2
id_im2 = 2;

im1 = double(imread(fullfile('./images/',im_names{id_im1})))/255;
im2 = double(imread(fullfile('./images/',im_names{id_im2})))/255;

%p1 = p{id_im1};% 图像1中的兴趣点
%p2 = p{id_im2};% 图像2中的兴趣点

%[Li1, Loc2] = ismember(tracks{id_im1}.point3D_ids, tracks{id_im2}.point3D_ids);
%matches = [tracks{id_im1}.point2D_ids(Li1)'; tracks{id_im2}.point2D_ids(Loc2(Li1))'];

%figure(2),
%plotmatches(im1,im2,p1,p2,matches,'interactive',0);
%title('im1和im2之间的匹配点');
%drawnow;

%% 初始化
Rw1 = eye(3);% 初始化两个相机1和2的旋转/平移矩阵
Tw1 = zeros(3,1);

Rw2 = Rw1*(R21');
Tw2 = -Rw2*T21 + Tw1;
%{
    使用ismember()函数查找前两幅图像之间的对应关系，
    通过查找两幅图像之间相同的3D点id来实现，这使我们能够
    从所有2D兴趣点中选择那些对应的点(p1和p2)。
%}

[Li1, Loc2] = ismember(tracks{id_im1}.point3D_ids, tracks{id_im2}.point3D_ids);
matches = [tracks{id_im1}.point2D_ids(Li1)'; tracks{id_im2}.point2D_ids(Loc2(Li1))'];

inv_K=inv(K);
p1 = p{1}(:,matches(1,:));
p1_hom = [p1; ones(1,size(p1,2))];
m1_hom = inv_K*p1_hom;
p2 = p{2}(:,matches(2,:));
p2_hom = [p2; ones(1,size(p2,2))];
m2_hom = inv_K*p2_hom;

% 对由相机1和2看到的3D点进行三角测量（根据课程内容，红色和黑色点）
Uw = triangulate(m1_hom, m2_hom, Rw1, Tw1, Rw2, Tw2);% 第一批重建的3D点
disp(size(Uw))
Rwi_c = {Rw1, Rw2};
Twi_c = {Tw1, Tw2};
% 记录p1或p2中每个兴趣点的颜色（颜色相同）
Rwi_BA_colors=zeros(size(p1,2),3);
for pt = 1:size(p1,2)
    Rwi_BA_colors(pt,1) =im2(floor(p1(2,pt)),floor(p1(1,pt)),1);
    Rwi_BA_colors(pt,2) =im2(floor(p1(2,pt)),floor(p1(1,pt)),2);
    Rwi_BA_colors(pt,3) =im2(floor(p1(2,pt)),floor(p1(1,pt)),3);
end
val_init=size(p1,2)+1;
%% 可视化3D场景
im_names_c = {fullfile('./images/',im_names{id_im1}),fullfile('./images/',im_names{id_im2})};
figure(3), show3D(Rwi_c, Twi_c, K, Uw,Rwi_BA_colors, im_names_c); title('BA前的3D视图');
drawnow;

saveas(gcf, '3D_view_before_BA_initial.png');
fprintf('已保存初始3D视图: 3D_view_before_BA_initial.png\n');

%% 光束法平差

% 定义当前使用的轨迹并定义新的point3D_ids
tracks_cur = {tracks{id_im1}, tracks{id_im2}};
nTracks = sum(Li1);
tracks_cur{1}.oldpoint3D_ids = tracks_cur{1}.point3D_ids(Li1);
tracks_cur{1}.point2D_ids = tracks_cur{1}.point2D_ids(Li1);
tracks_cur{1}.point3D_ids = 1:nTracks;

tracks_cur{2}.oldpoint3D_ids = tracks_cur{2}.point3D_ids(Loc2(Li1));
tracks_cur{2}.point2D_ids = tracks_cur{2}.point2D_ids(Loc2(Li1));
tracks_cur{2}.point3D_ids = 1:nTracks;

%% 可视化光束法平差前的重投影误差
%{
figure(4)
subplot(121);
p1_vis = p{1}(:,tracks_cur{1}.point2D_ids);
plotReprojectionError(im1,p1_vis,Uw,Rwi_c{1},Twi_c{1},K);
title('BA前im1中的重投影误差');

subplot(122);
p2_vis = p{2}(:,tracks_cur{2}.point2D_ids);
plotReprojectionError(im2,p2_vis,Uw,Rwi_c{2},Twi_c{2},K);
title('BA前im2中的重投影误差');
drawnow;
%}
% 运行BA
maxIt = 100;
[Rwi_BA_c, Twi_BA_c, Uw_BA] = bundleAdjustment_LM_L2_two_views_full(Rwi_c, Twi_c, Uw, tracks_cur, K, p, nTracks, maxIt);

%{
% 可视化光束法平差后的重投影误差
figure(5)
subplot(121);
imshow(im1);
hold on;
p1_vis = p{1}(:,tracks_cur{1}.point2D_ids);
plotReprojectionError(im1,p1_vis,Uw_BA,Rwi_BA_c{1},Twi_BA_c{1},K);
title('BA后im1中的重投影误差');

subplot(122);
imshow(im2);
hold on;
p2_vis = p{2}(:,tracks_cur{2}.point2D_ids);
plotReprojectionError(im2,p2_vis,Uw_BA,Rwi_BA_c{2},Twi_BA_c{2},K);
title('BA后im2中的重投影误差');
drawnow;
%}

%% 增量重建：添加剩余的图像
N_imgs=30;%size(im_names,1);
for i=3:N_imgs
    disp(['添加图像 ' num2str(i)]);
    im_names_c{i}=fullfile('./images/',im_names{i});
    im_i = double(imread(fullfile('./images/',im_names{i})))/255;
    %{
        使用ismember()函数查找当前图像与已重建的所有3D点之间的对应关系。
    %}
    [Li1, Loc2] = ismember(tracks_cur{i-1}.oldpoint3D_ids,tracks{i}.point3D_ids);
    pts_3d_communs = tracks{i}.point3D_ids(Loc2(Li1));
    nTracks=sum(Li1);  
    tracks_cur{i} = tracks{i};  
    tracks_cur{i}.point2D_ids = tracks{i}.point2D_ids(Loc2(Li1));
    tracks_cur{i}.point3D_ids=1:nTracks;
    
    % 提取三幅图像之间共有的3D点（根据课程内容，红色点）
    Uw= Uw_BA(:,tracks_cur{i-1}.point3D_ids(Li1));
    % 运行简单BA
    %{
       通过最小化第三台相机相对于已重建3D点的重投影误差来估计Rw3, tw3
       （在此阶段，3D点是固定的）。因此，这里应用的是简化的光束法平差算法，
       因为只优化Rw3和tw3。参数Rw3和tw3用Rw2和tw2的值初始化。
    %}
    [Rwi_newCam, Twi_newCam] = bundleAdjustment_LM_L2_two_views_simple(Rwi_BA_c{i-1}, Twi_BA_c{i-1}, Uw, tracks_cur{i}, K, p{i}, nTracks, maxIt);
    Rwi_BA_c{i}=Rwi_newCam;
    Twi_BA_c{i}=Twi_newCam; 

    pts_3d_construit=pts_3d_communs;
    tracks_cur{i}.point3D_ids = tracks_cur{i-1}.point3D_ids(Li1);

    % 通过添加当前图像对可进行三角测量的3D点进行三角测量（根据课程内容，蓝色和绿色轨迹或点）
    m=10;
    n = mod(i,m);
    for j=1:i-1
        
        [Li1, ~] = ismember(tracks{j}.point3D_ids, pts_3d_communs);
        pts_bleus_verts3D = tracks{j}.point3D_ids(~Li1);
        pts_bleus_verts2D = tracks{j}.point2D_ids(~Li1);

        [Li1, Loc2] = ismember(pts_bleus_verts3D, tracks{i}.point3D_ids);
        if sum(Li1) == 0
            continue
        end
        pts_3d_construit = [pts_3d_construit;pts_bleus_verts3D(Li1)];

       
        er=size(Uw_BA,2)+1:(size(Uw_BA,2)+size(pts_bleus_verts3D(Li1),1));

        tracks_cur{i}.point3D_ids = [tracks_cur{i}.point3D_ids,er];
        tracks_cur{i}.point2D_ids = [tracks_cur{i}.point2D_ids;tracks{i}.point2D_ids(Loc2(Li1))];

        tracks_cur{j}.oldpoint3D_ids = [tracks_cur{j}.oldpoint3D_ids;pts_bleus_verts3D(Li1)];
        tracks_cur{j}.point2D_ids = [tracks_cur{j}.point2D_ids;pts_bleus_verts2D(Li1)]; 
        tracks_cur{j}.point3D_ids = [tracks_cur{j}.point3D_ids,er];
        
        matches = [pts_bleus_verts2D(Li1)'; tracks{i}.point2D_ids(Loc2(Li1))']; 

        p1 = p{j}(:,matches(1,:));
        p1_hom = [p1; ones(1,size(p1,2))];
        m1_hom = inv_K *p1_hom;
        p2 = p{i}(:,matches(2,:));
        p2_hom = [p2; ones(1,size(p2,2))];
        m2_hom = inv_K *p2_hom;
        Uw_BA = [Uw_BA,triangulate(m1_hom, m2_hom, Rwi_BA_c{j}, Twi_BA_c{j},Rwi_newCam, Twi_newCam)];

        % 记录颜色
        Rwi_BA_colors=[Rwi_BA_colors;zeros(size(p2,2),3)];
        pt=1;
        for o = val_init:val_init+size(p2,2)-1
            Rwi_BA_colors(o,1) =im_i(floor(p2(2,pt)),floor(p2(1,pt)),1);
            Rwi_BA_colors(o,2) =im_i(floor(p2(2,pt)),floor(p2(1,pt)),2);
            Rwi_BA_colors(o,3) =im_i(floor(p2(2,pt)),floor(p2(1,pt)),3);
            pt=pt+1;
        end
        val_init=val_init+size(p2,2);

    end
    tracks_cur{i}.oldpoint3D_ids = pts_3d_construit;

    % 精炼
    if n == 0
        figure,% 每10幅图像，显示在第i幅图像中构建的3D点的重投影误差，在精炼步骤之前和之后
        subplot(121)
        pi_vis = p{i}(:,tracks_cur{i}.point2D_ids);
        plotReprojectionError(im_i,pi_vis,Uw_BA(:,tracks_cur{i}.point3D_ids),Rwi_BA_c{i},Twi_BA_c{i},K);
        titre = ['图像' num2str(i) '中BA前的重投影误差'];
        title(titre);

    end

    disp('精炼')% 对所有添加的图像进行精炼
    [Rwi_BA_c, Twi_BA_c, Uw_BA] = bundleAdjustment_LM_n_views_full(Rwi_BA_c, Twi_BA_c, Uw_BA, tracks_cur, K, p, size(Uw_BA,2), maxIt);

    if n == 0
        subplot(122);
        pi_vis = p{i}(:,tracks_cur{i}.point2D_ids);
        plotReprojectionError(im_i,pi_vis,Uw_BA(:,tracks_cur{i}.point3D_ids),Rwi_BA_c{i},Twi_BA_c{i},K);
        titre = ['图像' num2str(i) '中BA后的重投影误差'];
        title(titre); 
        filename = ['reprojection_error_image_' num2str(i) '.png'];
        saveas(gcf, filename); 
        fprintf('已保存图片: %s\n', filename);
    end 
 
end

%% 可视化
%{
% 确定3D点的重心
N=size(Uw_BA,2);
x=sum(Uw_BA(1,:))/N;
y=sum(Uw_BA(2,:))/N;
z=sum(Uw_BA(3,:))/N;

Uw_BA = Uw_BA-[x;y;z];
%}
%% 可视化精炼后的3D场景
figure, show3D(Rwi_BA_c, Twi_BA_c, K, Uw_BA,Rwi_BA_colors, im_names_c); title('BA后的3D视图');
drawnow;

% 保存为 .fig 格式以便后续在 MATLAB 中旋转查看
savefig(gcf, '3D_reconstruction.fig');
fprintf('已保存最终 3D 视图。\n');

%我们添加了这部分，因为3D点集中在两个密集区域，这影响了所有点的重心。我们
%添加了Kmeans分类来解决这个问题
%numClusters = 2;
%[idx, centroids] = kmeans(Uw_BA', numClusters);
% 计算更密集区域的重心
%denseCentroid = mean(centroids, 1);
%centroid = mean(Uw_BA,2);
%Uw_BA = Uw_BA-denseCentroid';
%figure, show3D(Rwi_BA_c, Twi_BA_c, K, Uw_BA,Rwi_BA_colors, im_names_c); title('BA后的3D视图');
%drawnow;
%保存....

% 停止计时
elapsedTime = toc;
disp(['运行时间: ' num2str(elapsedTime/60 ) ' 分钟']);