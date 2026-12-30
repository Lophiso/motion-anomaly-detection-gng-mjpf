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


%% Select testing trajectory

trajectoryNum = 10;


%% Load UMKF testing data

load(fullfile(p.umkfOut,'dataFollowerTest.mat'),'data');


%% Load MJPF testing result

testFile = ['abn_test_follower_traj' num2str(trajectoryNum) '.mat'];

testResult = load( ...
    fullfile(p.mjpfOut,testFile), ...
    'estimationAbn');

testAbn = testResult.estimationAbn;


%% Load normal-training MJPF results

trainResult = load( ...
    fullfile(p.mjpfOut,'abn_train_all_follower.mat'), ...
    'trainAll');

trainAll = trainResult.trainAll;


%% Testing anomaly measurements

% Exclude the MJPF initialization sample
testMean = testAbn.mean_error(2:end);
testCLA  = testAbn.CLA(2:end);
testCLB  = testAbn.CLB(2:end);
testKLD  = testAbn.sommaKLD_simmetrica(2:end);


%% Normal-training anomaly distributions

trainMean = trainAll.mean_error;
trainCLA  = trainAll.CLA;
trainCLB  = trainAll.CLB;
trainKLD  = trainAll.KLDA;


%% Calculate abnormality thresholds

% Threshold = mean(training) + 3*standard deviation(training)
k = 3;

thresholdMean = mean(trainMean) + k*std(trainMean);
thresholdCLA  = mean(trainCLA)  + k*std(trainCLA);
thresholdCLB  = mean(trainCLB)  + k*std(trainCLB);
thresholdKLD  = mean(trainKLD)  + k*std(trainKLD);


%% Display threshold values

fprintf('\nMJPF thresholds calculated from ALL normal training trajectories:\n');
fprintf('Mean Error threshold = %.4f\n', thresholdMean);
fprintf('CLA threshold        = %.4f\n', thresholdCLA);
fprintf('CLB threshold        = %.4f\n', thresholdCLB);
fprintf('KLDA threshold       = %.4f\n\n', thresholdKLD);


%% UMKF testing anomaly

abnUMKF = data.MMCell{1,trajectoryNum}(:,3:4);

abnUMKF_meaned = mean(abs(abnUMKF),2);


%% Plot comparison

figure


%% 1. UMKF testing error

subplot(5,1,1)

plot(abnUMKF_meaned(2:end),'-b')

ylim([0.5 1.5])

title(['Averaged error (UMKF - Testing trajectory ' ...
       num2str(trajectoryNum) ')'])

grid on


%% 2. MJPF Mean Error

subplot(5,1,2)

plot(testMean,'-r')

hold on

yline(thresholdMean,'--m','Threshold')

ylim([0 1])

title('Averaged error (MJPF)')

legend( ...
    ['Testing trajectory ' num2str(trajectoryNum)], ...
    'Threshold from all training data')

grid on

hold off


%% 3. CLA

subplot(5,1,3)

plot(testCLA,'-r')

hold on

yline(thresholdCLA,'--m','Threshold')

ylim([0 5])

title('CLA (MJPF)')

legend( ...
    ['Testing trajectory ' num2str(trajectoryNum)], ...
    'Threshold from all training data')

grid on

hold off


%% 4. CLB

subplot(5,1,4)

plot(testCLB,'-r')

hold on

yline(thresholdCLB,'--m','Threshold')

ylim([0 3])

title('CLB (MJPF)')

legend( ...
    ['Testing trajectory ' num2str(trajectoryNum)], ...
    'Threshold from all training data')

grid on

hold off


%% 5. KLDA

subplot(5,1,5)

plot(testKLD,'-b')

hold on

yline(thresholdKLD,'--m','Threshold')

ylim([0 40])

title('KLDA (MJPF)')

legend( ...
    ['Testing trajectory ' num2str(trajectoryNum)], ...
    'Threshold from all training data')

grid on

hold off
