clear;
close all;
clc;

%% 1. 设置路径与加载图像
% 图像文件夹路径
imageDir = './images/';
if ~exist(imageDir, 'dir')
    error('错误: 找不到 "images" 文件夹，请在当前目录下创建该文件夹并放入图片。');
end

% 获取所有 png 图像
filePattern = fullfile(imageDir, '*.png');
files = dir(filePattern);
if isempty(files)
    filePattern = fullfile(imageDir, '*.jpg'); % 尝试 jpg
    files = dir(filePattern);
end
if isempty(files)
    error('错误: 在 images 文件夹中未找到图片。');
end

% 获取文件名
raw_names = {files.name};
% [sorted_names, ~] = sort(raw_names); % ---【修改点】注释掉排序 ---

% 强制 im_names 为 N x 1 列向量 (直接使用原始顺序)
im_names = raw_names(:); 

% 保存 im_names.mat
save('im_names.mat', 'im_names');
fprintf('已保存 im_names.mat，格式为 %dx%d Cell。\n', size(im_names,1), size(im_names,2));

%% 2. 特征检测 (SURF)
K = [1445  0     850;
     0     1445  640;
     0     0     1];
% 注意：cameraParameters 接收的 IntrinsicMatrix 是 K 的转置
cameraParams = cameraParameters('IntrinsicMatrix', K', ...
                                'RadialDistortion', [0 0 0], ...
                                'TangentialDistortion', [0 0]);

numImages = length(im_names);

% 强制 p 为 N x 1 列向量
p = cell(numImages, 1);           

features_data = cell(numImages, 1); 
valid_points_data = cell(numImages, 1); 

fprintf('正在提取特征...\n');
for i = 1:numImages
    imPath = fullfile(imageDir, im_names{i});
    I = imread(imPath);
    if size(I, 3) == 3
        I_gray = rgb2gray(I);
    else
        I_gray = I;
    end
    
    % 检测特征点
    points = detectSURFFeatures(I_gray, 'MetricThreshold', 500);
    [feats, valid_pts] = extractFeatures(I_gray, points);
    
    % ---【核心修正】---
    % detectSURFFeatures 默认返回 single 类型，必须强转为 double
    p{i} = double(valid_pts.Location'); 
    
    features_data{i} = feats;
    valid_points_data{i} = valid_pts;
    
    fprintf('图像 %d/%d: 检测到 %d 个特征点\n', i, numImages, size(p{i}, 2));
end

%% 3. 特征匹配与轨迹构建 (Tracks)
fprintf('正在匹配特征并构建轨迹...\n');

% point_track_map{i} 存储第 i 张图的每个特征点对应的全局 3D 点 ID
point_track_map = cell(numImages, 1);
for i = 1:numImages
    point_track_map{i} = zeros(size(p{i}, 2), 1);
end

next_track_id = 1; 

% 顺序匹配 (1-2, 2-3, ...)
for i = 1:numImages-1
    feats1 = features_data{i};
    feats2 = features_data{i+1};
    
    % 匹配特征
    indexPairs = matchFeatures(feats1, feats2, 'Unique', true, 'MaxRatio', 0.7);
    
    for k = 1:size(indexPairs, 1)
        idx1 = indexPairs(k, 1); 
        idx2 = indexPairs(k, 2); 
        
        tid = point_track_map{i}(idx1);
        if tid == 0
            tid = next_track_id;
            next_track_id = next_track_id + 1;
            point_track_map{i}(idx1) = tid;
        end
        % 将轨迹ID传播到下一张图
        point_track_map{i+1}(idx2) = tid;
    end
    fprintf('图像 %d - %d 匹配数: %d\n', i, i+1, size(indexPairs, 1));
end

% 强制 tracks 为 N x 1 列向量
tracks = cell(numImages, 1);

for i = 1:numImages
    % 找到该图像中所有参与轨迹的特征点索引
    valid_indices = find(point_track_map{i} > 0);
    
    % 构建结构体
    t_struct = struct();
    
    % point2D_ids: 列向量
    t_struct.point2D_ids = double(valid_indices(:)); 
    
    % image_id: 按顺序的自然数 (1, 2, 3...)，使用 double 以确保安全
    t_struct.image_id = double(i); 
    
    % point3D_ids: 列向量，对应全局ID
    global_ids = point_track_map{i}(valid_indices);
    t_struct.point3D_ids = double(global_ids(:));
    
    tracks{i} = t_struct;
end

%% 4. 计算初始位姿 R21, T21 (基于图1和图2)
fprintf('正在计算初始位姿 R21, T21...\n');

idxPairs = matchFeatures(features_data{1}, features_data{2}, 'Unique', true);
matchedPoints1 = valid_points_data{1}(idxPairs(:, 1));
matchedPoints2 = valid_points_data{2}(idxPairs(:, 2));

if size(matchedPoints1, 1) < 8
    error('图1和图2匹配点过少 (<8)，无法初始化。请调整 detectSURFFeatures 的阈值。');
end

% ---【注意】建议此处根据之前的讨论加入 MaxDistance 参数以避免警告，但此处遵循指令保持原样仅修改排序 ---
[E, inliers] = estimateEssentialMatrix(matchedPoints1, matchedPoints2, cameraParams, 'MaxDistance', 1, 'MaxNumTrials', 1000);
inlierPoints1 = matchedPoints1(inliers);
inlierPoints2 = matchedPoints2(inliers);

[orient, loc] = relativeCameraPose(E, cameraParams, inlierPoints1, inlierPoints2);

% 转换为你的主程序需要的格式
R21 = orient;
T21 = loc';

%% 5. 保存 tracks.mat
% 再次做最后的维度检查
if size(p, 2) > 1, p = p'; end
if size(tracks, 2) > 1, tracks = tracks'; end

save('tracks.mat', 'tracks', 'p', 'R21', 'T21');
fprintf('已保存 tracks.mat。\n');

% 打印最终维度供检查
disp('----------------------------------');
disp('最终数据维度检查 (应均为 N x 1):');
fprintf('im_names: %d x %d\n', size(im_names,1), size(im_names,2));
fprintf('p:        %d x %d (内部数据类型已修正为 double)\n', size(p,1), size(p,2));
fprintf('tracks:   %d x %d\n', size(tracks,1), size(tracks,2));
fprintf('tracks{1}.image_id: %d\n', tracks{1}.image_id);
disp('----------------------------------');