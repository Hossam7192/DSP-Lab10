%% Lab 10 - Low-Light Image Enhancement with a Pretrained SID Model
% Based on the "Learning to See in the Dark" (SID) demo from the course.
% Goal: use the pretrained low-light enhancement network WITHOUT
% downloading the SID dataset or doing any training.
%
% Steps:
%  1) Download pretrained model (small .zip) if needed
%  2) Load the trained network
%  3) Read my own image and simulate a dark + noisy version
%  4) Run the network
%  5) MY CHANGE: post-process the network output with imadjust + imsharpen
%  6) Show and save the results
%
% Requires: Image Processing Toolbox, Deep Learning Toolbox

clear; clc; close all;

%% 1) Download pretrained network (only once)
dataDir = fullfile(tempdir, "Sony2025");   % or use pwd for current folder
if ~exist(dataDir, "dir")
    mkdir(dataDir);
end

modelFile = fullfile(dataDir, "trainedLowLightCameraPipelineNet.mat");
if ~isfile(modelFile)
    fprintf("Downloading pretrained low-light model...\n");
    modelURL = "https://ssd.mathworks.com/supportfiles/" + ...
               "vision/data/trainedLowLightCameraPipelineDlnetwork.zip";
    zipFile = fullfile(dataDir, "trainedLowLightCameraPipelineDlnetwork.zip");
    websave(zipFile, modelURL);
    unzip(zipFile, dataDir);
    fprintf("Download complete. Model saved in:\n%s\n", dataDir);
end

%% 2) Load pretrained network
% The MAT file contains a variable called 'netTrained'.
load(modelFile, "netTrained");

%% 3) Read my input image
I = imread("Example_03.png");   % or "my.jpg"

% Make sure the image is 3-channel RGB (handles grayscale or RGBA files)
if size(I, 3) == 1
    I = cat(3, I, I, I);
elseif size(I, 3) == 4
    I = I(:, :, 1:3);
end

I = im2single(imresize(I, [512 512]));   % Resize to 512x512 and convert to single

%% 4) Simulate a very dark, noisy low-light image
darkFactor = 0.05;                                   % Make image very dark
I_dark = I * darkFactor;                             % Reduce brightness
I_dark_noisy = imnoise(I_dark, "gaussian", 0, 0.0005); % Add noise

%% 5) Build a simple 4-channel "fake RAW" input
% In the real SID example the RAW Bayer data is split into 4 channels
% (R, G1, G2, B). Here we keep it simple: grayscale copied into 4 channels.
I_gray  = rgb2gray(I_dark_noisy);       % H x W
rawFake = repmat(I_gray, 1, 1, 4);      % H x W x 4

%% 6) Wrap into dlarray with format "SSCB"
% S = spatial dims (rows, cols), C = channels, B = batch size
input = dlarray(rawFake, "SSCB");
if canUseGPU
    input = gpuArray(input);
end

%% 7) Run the pretrained network
out = predict(netTrained, input);       % Output: H x W x 3 x 1 (RGB)

%% 8) Convert back to a normal MATLAB image
out = gather(extractdata(out));         % Remove dlarray and GPU
out = squeeze(out);                     % Remove batch dimension
out = im2uint8(out);                    % Convert to uint8 [0,255]

%% 9) MY CHANGE: improve the network output with imadjust + imsharpen
% The raw network output can look slightly flat (low contrast) and soft.
%  - imadjust stretches each colour channel so 1% of pixels saturate at
%    the dark and bright ends -> better contrast.
%  - imsharpen (unsharp masking) restores edge detail that is lost when
%    the network removes noise.
out_improved = imadjust(out, stretchlim(out, [0.01 0.99]), []);
out_improved = imsharpen(out_improved, "Radius", 1, "Amount", 0.4);

%% 10) Show original, low-light, enhanced and improved images
figure("Name", "Lab 10 - Low-Light Enhancement", "Position", [100 100 1400 400]);

subplot(1,4,1); imshow(I);            title("Original RGB");
subplot(1,4,2); imshow(I_dark_noisy); title("Simulated low light + noise");
subplot(1,4,3); imshow(out);          title("Network output (enhanced)");
subplot(1,4,4); imshow(out_improved); title("My change: imadjust + imsharpen");

%% 11) Save results for the GitHub repo
if ~exist("results", "dir")
    mkdir("results");
end
imwrite(im2uint8(I),            fullfile("results", "1_input.png"));
imwrite(im2uint8(I_dark_noisy), fullfile("results", "2_dark_noisy.png"));
imwrite(out,                    fullfile("results", "3_enhanced_network.png"));
imwrite(out_improved,           fullfile("results", "4_enhanced_improved.png"));
exportgraphics(gcf,             fullfile("results", "comparison.png"));

fprintf("Saved all result images in the 'results' folder.\n");