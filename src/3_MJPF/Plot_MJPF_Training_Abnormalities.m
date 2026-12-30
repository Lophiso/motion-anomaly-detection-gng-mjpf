%% Plot representative normal training trajectory

if ~exist('pipelineCfg','var')
    clear
    close all
    clc
end

%% Project paths

if exist('pipelineCfg','var') && isfield(pipelineCfg,'paths')
    p = pipelineCfg.paths;
else
    addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))), '-begin');
    p = projectPaths();
end

if exist('pipelineCfg','var') && isfield(pipelineCfg,'showFigures') && ~pipelineCfg.showFigures
    figVisibility = 'off';
else
    figVisibility = 'on';
end

%% Select training trajectory

trajectoryNum = 10;

%% Load aggregated MJPF training results

S = load(fullfile(p.mjpfOut,'abn_train_all_follower.mat'),'trainAll');
trainAll = S.trainAll;

%% Load UMKF training data

U = load(fullfile(p.umkfOut,'dataFollower.mat'),'data');
data = U.data;

%% Select MJPF result for the trajectory

trainAbn = trainAll.perTrajectory{trajectoryNum};

%% Extract anomaly measurements

% Exclude the MJPF initialization sample
trainMean = trainAbn.mean_error(2:end);
trainCLA  = trainAbn.CLA(2:end);
trainCLB  = trainAbn.CLB(2:end);

% Read the stored KLDA result
if isfield(trainAbn,'sommaKLD_simmetrica')

    trainKLD = trainAbn.sommaKLD_simmetrica(2:end);

elseif isfield(trainAbn,'KLDA')

    trainKLD = trainAbn.KLDA(2:end);

else

    error('KLDA field was not found in the selected training result.');

end

%% Calculate thresholds from normal training data

thresholdMean = mean(trainAll.mean_error) + ...
                3*std(trainAll.mean_error);

thresholdCLA  = mean(trainAll.CLA) + ...
                3*std(trainAll.CLA);

thresholdCLB  = mean(trainAll.CLB) + ...
                3*std(trainAll.CLB);

thresholdKLD  = mean(trainAll.KLDA) + ...
                3*std(trainAll.KLDA);

%% UMKF innovation for the selected training trajectory

abnUMKF = data.MMCell{1,trajectoryNum}(:,3:4);
abnUMKF_meaned = mean(abs(abnUMKF),2);

%% Display thresholds

fprintf('\nMJPF thresholds calculated from ALL normal training trajectories:\n');
fprintf('Mean Error threshold = %.4f\n',thresholdMean);
fprintf('CLA threshold        = %.4f\n',thresholdCLA);
fprintf('CLB threshold        = %.4f\n',thresholdCLB);
fprintf('KLDA threshold       = %.4f\n\n',thresholdKLD);

%% Plot

fig = figure('Visible',figVisibility,'Color','w','Position',[100 50 1500 900]);

%% 1. UMKF

subplot(5,1,1)

plot(abnUMKF_meaned(2:end),'-b','LineWidth',1)

ylim([0.5 1.5])

title(['Averaged Error (UMKF - Normal Training Trajectory ' ...
       num2str(trajectoryNum) ')'])

ylabel('Error')

grid on
box on

%% 2. MJPF Mean Error

subplot(5,1,2)

plot(trainMean,'-r','LineWidth',1)

hold on

yline(thresholdMean,'--m','Threshold', ...
      'LineWidth',1.2, ...
      'LabelHorizontalAlignment','right');

ylim([0 1])

title('Averaged Error (MJPF)')

legend(['Normal training trajectory ' num2str(trajectoryNum)], ...
       'Threshold from all training data', ...
       'Location','best')

grid on
box on

%% 3. CLA

subplot(5,1,3)

plot(trainCLA,'-r','LineWidth',1)

hold on

yline(thresholdCLA,'--m','Threshold', ...
      'LineWidth',1.2, ...
      'LabelHorizontalAlignment','right');

ylim([0 5])

title('CLA (MJPF)')

legend(['Normal training trajectory ' num2str(trajectoryNum)], ...
       'Threshold from all training data', ...
       'Location','best')

grid on
box on

%% 4. CLB

subplot(5,1,4)

plot(trainCLB,'-r','LineWidth',1)

hold on

yline(thresholdCLB,'--m','Threshold', ...
      'LineWidth',1.2, ...
      'LabelHorizontalAlignment','right');

ylim([0 3])

title('CLB (MJPF)')

legend(['Normal training trajectory ' num2str(trajectoryNum)], ...
       'Threshold from all training data', ...
       'Location','best')

grid on
box on

%% 5. KLDA

subplot(5,1,5)

plot(trainKLD,'-b','LineWidth',1)

hold on

yline(thresholdKLD,'--m','Threshold', ...
      'LineWidth',1.2, ...
      'LabelHorizontalAlignment','right');

ylim([0 40])

title('KLDA (MJPF)')

legend(['Normal training trajectory ' num2str(trajectoryNum)], ...
       'Threshold from all training data', ...
       'Location','best')

xlabel('Time instant')

grid on
box on

%% Figure formatting

ax = findall(gcf,'Type','axes');

for i = 1:length(ax)

    ax(i).Color = 'w';
    ax(i).XColor = 'k';
    ax(i).YColor = 'k';

end

if ~exist(p.figOut,'dir')
    mkdir(p.figOut);
end

exportgraphics(fig, ...
    fullfile(p.figOut,'16_MJPF_Training_Threshold_Comparison_Traj10.png'), ...
    'Resolution',300);

if strcmp(figVisibility,'off')
    close(fig);
end
